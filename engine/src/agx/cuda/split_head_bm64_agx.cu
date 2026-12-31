// src/agx/cuda/split_head_bm64_agx.cu - Genuine Zero-DRAM Split-Head & Single-GPU BM=64 cp.async.cg
// Top-64 + In-CTA Penalty Bitmap + XGrammar-2 Bitmask + GPU Top-64 Sampler Sidecar
// (Q6_K, Q5_K, and Q8_0; single-pass T=1..64; sm_80+; 0 B ptxas reg-spills).
//
// Self-contained -rdc=false AGX sidecar TU implementing zero-DRAM BM=64 Top-64
// (opt-in via `STRATA_SPLIT_HEAD_BM64_TOPK64=1` / `STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1`, default 0):
//   - Unified INT8 TC (`mma.m16n8k16` / `mma.m16n8k32`) accumulation order across T=1..64:
//       * `t16` (T=1..16): SMEM `s_topk[16][64]`, 2 CTAs/SM @ 100 KiB carveout
//       * `wide` (T=17..64): single-pass over output.weight (reads weights ONCE per K-chunk across
//         all ceil(T/16) token groups), exact T*320 B dynamic SMEM (`2 CTAs/SM` through T=40),
//         L2-resident `sub_cand` Top-64 merge -> eliminates 2x/3x/4x multi-pass cliff at M=32/36/64.
//   - Zero SMEM bank conflicts: Q6_K `sw[2][64][240]` (60 banks -> -4*g+tig bijection) + aligned
//     LDS.32/__funnelshift_r + `s_xq` 272 B row stride (68 banks -> +4*g+tig bijection).
//   - Plain `cp.async.cg.shared.global` (L1-bypassing, no `.L2::cache_hint`) on output.weight
//     streaming loads (keeps `xq`, penalty tables, and XGrammar-2 bitmasks L1/L2-cached).
//   - Warp-uniform `uint2` XGrammar-2 bitmask loads (alignment+bounds guarded) + all-zero tile fast-skip.
//   - Batcher register-only bitonic merge trees in `submerge` & `merge_final` + zero-NaN `all_masked`.
//   - GPU `sampled_tail_warp` Top-64 sampler matching `sampler.cu:478-545` bit-for-bit.

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/entropy_draft_budget.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;

constexpr int kTopk64SubParts = 8;      // 8 CTAs per 4096-row span -> 512 rows = 8 x BM=64 tiles/CTA
constexpr int kTopk64TilesPerSub = 8;   // 8 * 64 = 512 rows per sub-block
constexpr int kTopk64SubSpan = 512;
constexpr int kXqRowStride = 272;       // 256 B + 16 B pad (68 banks -> +4*g+tig = 0 bank conflicts)
constexpr int kQ6kSwStride = 240;       // 224 B + 16 B pad (60 banks -> -4*g+tig = 0 bank conflicts)
constexpr int kWideMaxDynSmem = 24576;  // T=64 needs 64 * 320 = 20,480 B dynamic SMEM

struct alignas(4) Bm64Q81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(Bm64Q81Block) == 36, "Bm64Q81Block must be 36 B");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ float bm64_ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t bm64_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

// Fast 2B-aligned 32-bit SMEM load for Q6_K inside `sw[2][64][240]`:
// single aligned LDS.32 when 4B-aligned, else 2 aligned LDS.32 + __funnelshift_r (strictly in [0, 239]).
__device__ __forceinline__ uint32_t bm64_ld32_b2_q6k(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 3u) == 0u) return *reinterpret_cast<const uint32_t*>(p);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a - 2u);
    return __funnelshift_r(p4[0], p4[1], 16);
}

// Strictly plain cp.async.cg without .L2::cache_hint (avoids illegal instruction on sm_86/sm_89).
__device__ __forceinline__ void bm64_cp_async_cg_16_z(unsigned smem, uintptr_t src, int z) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem), "l"(src), "r"(z) : "memory");
}

__device__ __forceinline__ void bm64_cp_async_cg_16_z(unsigned smem, const void* src, int z) {
    bm64_cp_async_cg_16_z(smem, reinterpret_cast<uintptr_t>(src), z);
}

// Coherent peer-RX global loads (ZERO `.nc` / `LDG.E.CONSTANT` on peer-written BAR1 buffers)
// and streaming BAR1-P2P 128-bit store (`STG.E.EF.128`).
__device__ __forceinline__ uint4 bm64_ld_cv_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int2 bm64_ld_cv_i2(const void* ptr) {
    int2 v;
    asm volatile("ld.global.cv.v2.s32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t bm64_ld_cv_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void bm64_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void bm64_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void bm64_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void bm64_decode_k4_scale_min(const uint8_t* scales, int b, float& s_out, float& m_out) {
    uint32_t s, m;
    if (b < 4) {
        s = scales[b] & 63u;
        m = scales[b + 4] & 63u;
    } else {
        s = (scales[b + 4] & 0x0Fu) | ((scales[b - 4] >> 6) << 4);
        m = (scales[b + 4] >> 4) | ((scales[b] >> 6) << 4);
    }
    s_out = static_cast<float>(s);
    m_out = static_cast<float>(m);
}

template <int BN>
__device__ __forceinline__ void bm64_load_q81_chunk(const Bm64Q81Block* __restrict__ xq,
                                                    int8_t* s_xq, __half* s_dx,
                                                    int tok_start, int grp_t, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        uint4* d4 = reinterpret_cast<uint4*>(s_xq + tk * kXqRowStride + b * 32);
        if (tk < grp_t) {
            const Bm64Q81Block& blk =
                xq[static_cast<size_t>(tok_start + tk) * static_cast<size_t>(nb32) + static_cast<size_t>(k_blk0 + b)];
            s_dx[idx] = __low2half(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
            d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
        } else {
            s_dx[idx] = __ushort_as_half(0u);
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int BN>
__device__ __forceinline__ void bm64_load_q81_chunk_xs(const Bm64Q81Block* __restrict__ xq,
                                                       int8_t* s_xq, float* s_dx, float* s_xs,
                                                       int tok_start, int grp_t, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        uint4* d4 = reinterpret_cast<uint4*>(s_xq + tk * kXqRowStride + b * 32);
        if (tk < grp_t) {
            const Bm64Q81Block& blk =
                xq[static_cast<size_t>(tok_start + tk) * static_cast<size_t>(nb32) + static_cast<size_t>(k_blk0 + b)];
            const float dx = __low2float(blk.ds);
            s_dx[idx] = dx;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
            const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
            int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
            qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
            qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
            qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
            qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
            qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
            qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
            qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
            s_xs[idx] = dx * static_cast<float>(qsum);
            d4[0] = make_uint4(x0, x1, x2, x3);
            d4[1] = make_uint4(x4, x5, x6, x7);
        } else {
            s_dx[idx] = 0.0f;
            s_xs[idx] = 0.0f;
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void bm64_eval_q6k_nrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int n_lo, int n_hi, int g, int tig, float (&acc)[4]) {
    const float d0_all = v0 ? bm64_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? bm64_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int n = n_lo; n < n_hi; ++n) {
#pragma unroll 1
        for (int half16 = 0; half16 < 2; ++half16) {
            const int l0 = half16 * 16;
            const uint32_t qh0   = v0 ? bm64_ld32_b2_q6k(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t qh1   = v1 ? bm64_ld32_b2_q6k(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_a = v0 ? bm64_ld32_b2_q6k(blk0 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? bm64_ld32_b2_q6k(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
            const uint32_t ql1_a = v1 ? bm64_ld32_b2_q6k(blk1 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? bm64_ld32_b2_q6k(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int b = 4 * n + qid;
                const int sub = 2 * b + half16;
                const float dw0 = v0 ? (d0_all * static_cast<float>(sc0_p[sub])) : 0.0f;
                const float dw1 = v1 ? (d1_all * static_cast<float>(sc1_p[sub])) : 0.0f;
                const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + l0 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                bm64_mma_m16n8k16(d, a0, a1, b0);
                const float dx0 = __half2float(s_dx[t0 * 8 + b]);
                const float dx1 = __half2float(s_dx[t1 * 8 + b]);
                acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
                acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
                acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
                acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
            }
        }
    }
}

// 2-group register-accumulated Q6_K evaluator for T=17..32:
// dequantizes each Q6_K weight block ONCE across both token groups (halving LDS.32 / funnelshift /
// __vsub4 / scale unpack) while keeping exact 0.0-ULP accumulation order per token in acc0 & acc1.
__device__ __forceinline__ void bm64_eval_q6k_nrange_2grp(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq0, const __half* s_dx0,
    const int8_t* s_xq1, const __half* s_dx1,
    int tok_base, bool run_grp1, int g, int tig,
    float (&acc0)[4], float (&acc1)[4]) {
    const float d0_all = v0 ? bm64_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? bm64_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int n = 0; n < 2; ++n) {
#pragma unroll 1
        for (int half16 = 0; half16 < 2; ++half16) {
            const int l0 = half16 * 16;
            const uint32_t qh0   = v0 ? bm64_ld32_b2_q6k(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t qh1   = v1 ? bm64_ld32_b2_q6k(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_a = v0 ? bm64_ld32_b2_q6k(blk0 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? bm64_ld32_b2_q6k(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
            const uint32_t ql1_a = v1 ? bm64_ld32_b2_q6k(blk1 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? bm64_ld32_b2_q6k(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int b = 4 * n + qid;
                const int sub = 2 * b + half16;
                const float dw0 = v0 ? (d0_all * static_cast<float>(sc0_p[sub])) : 0.0f;
                const float dw1 = v1 ? (d1_all * static_cast<float>(sc1_p[sub])) : 0.0f;
                const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const int x_off = tg * kXqRowStride + b * 32 + l0 + tig * 4;
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_xq0 + x_off);
                int32_t d[4] = {0, 0, 0, 0};
                bm64_mma_m16n8k16(d, a0, a1, b0_0);
                const float dx0_0 = __half2float(s_dx0[t0 * 8 + b]);
                const float dx1_0 = __half2float(s_dx0[t1 * 8 + b]);
                acc0[0] = fmaf(dw0 * dx0_0, static_cast<float>(d[0]), acc0[0]);
                acc0[1] = fmaf(dw0 * dx1_0, static_cast<float>(d[1]), acc0[1]);
                acc0[2] = fmaf(dw1 * dx0_0, static_cast<float>(d[2]), acc0[2]);
                acc0[3] = fmaf(dw1 * dx1_0, static_cast<float>(d[3]), acc0[3]);
                if (run_grp1) {
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_xq1 + x_off);
                    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
                    bm64_mma_m16n8k16(d, a0, a1, b0_1);
                    const float dx0_1 = __half2float(s_dx1[t0 * 8 + b]);
                    const float dx1_1 = __half2float(s_dx1[t1 * 8 + b]);
                    acc1[0] = fmaf(dw0 * dx0_1, static_cast<float>(d[0]), acc1[0]);
                    acc1[1] = fmaf(dw0 * dx1_1, static_cast<float>(d[1]), acc1[1]);
                    acc1[2] = fmaf(dw1 * dx0_1, static_cast<float>(d[2]), acc1[2]);
                    acc1[3] = fmaf(dw1 * dx1_1, static_cast<float>(d[3]), acc1[3]);
                }
            }
        }
    }
}

__device__ __forceinline__ void bm64_eval_q5k_jrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const float* s_dx, const float* s_xs,
    int tok_base, int j_lo, int j_hi, int g, int tig, float (&acc)[4]) {
    const __half2 dm0 = v0 ? *reinterpret_cast<const __half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
    const __half2 dm1 = v1 ? *reinterpret_cast<const __half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
    const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
    const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
    const uint8_t* sc0_p = blk0 + 4;
    const uint8_t* sc1_p = blk1 + 4;
    const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
    const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4) : 0u;
    const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
    const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4) : 0u;
    const uint8_t* qs0_p = blk0 + 48;
    const uint8_t* qs1_p = blk1 + 48;
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll 1
    for (int j = j_lo; j < j_hi; ++j) {
        const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4) : 0u;
        const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4) : 0u;
        const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4) : 0u;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int b = 2 * j + hi;
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) bm64_decode_k4_scale_min(sc0_p, b, s0, mn0);
            if (v1) bm64_decode_k4_scale_min(sc1_p, b, s1, mn1);
            const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
            const float ds1 = d1_all * s1, ms1 = m1_all * mn1;
            const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
            const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
            const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
            const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
            const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            bm64_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            acc[0] = fmaf(ds0 * s_dx[t0 * 8 + b], static_cast<float>(d[0]), fmaf(-ms0, s_xs[t0 * 8 + b], acc[0]));
            acc[1] = fmaf(ds0 * s_dx[t1 * 8 + b], static_cast<float>(d[1]), fmaf(-ms0, s_xs[t1 * 8 + b], acc[1]));
            acc[2] = fmaf(ds1 * s_dx[t0 * 8 + b], static_cast<float>(d[2]), fmaf(-ms1, s_xs[t0 * 8 + b], acc[2]));
            acc[3] = fmaf(ds1 * s_dx[t1 * 8 + b], static_cast<float>(d[3]), fmaf(-ms1, s_xs[t1 * 8 + b], acc[3]));
        }
    }
}

__device__ __forceinline__ void bm64_eval_q8_0_brange(
    const uint8_t* row0, const uint8_t* row1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int b_lo, int b_hi, int g, int tig, float (&acc)[4]) {
    const int tg = tok_base + g;
    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;
#pragma unroll 1
    for (int b = b_lo; b < b_hi; ++b) {
        const uint8_t* blk0 = row0 + b * 34;
        const uint8_t* blk1 = row1 + b * 34;
        const float dw0 = v0 ? bm64_ld_fp16_b2(blk0) : 0.0f;
        const float dw1 = v1 ? bm64_ld_fp16_b2(blk1) : 0.0f;
        const uint32_t a0 = v0 ? bm64_ld32_b2(blk0 + 2 + tig * 4) : 0u;
        const uint32_t a2 = v0 ? bm64_ld32_b2(blk0 + 18 + tig * 4) : 0u;
        const uint32_t a1 = v1 ? bm64_ld32_b2(blk1 + 2 + tig * 4) : 0u;
        const uint32_t a3 = v1 ? bm64_ld32_b2(blk1 + 18 + tig * 4) : 0u;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + tig * 4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + tg * kXqRowStride + b * 32 + 16 + tig * 4);
        int32_t d[4] = {0, 0, 0, 0};
        bm64_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        const float dx0 = __half2float(s_dx[t0 * 8 + b]);
        const float dx1 = __half2float(s_dx[t1 * 8 + b]);
        acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
        acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
        acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
        acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
    }
}

// Exact strict total order matching sampler.cu: higher FP32 logit wins; ties broken by smaller global vocab id.
__device__ __forceinline__ bool topk64_better(float av, int ai, float bv, int bi) {
    return (av > bv) || ((av == bv) && (ai < bi));
}

__device__ __forceinline__ void topk64_cas(float& v, int& id, int xor_mask, bool keep_better) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, xor_mask);
    const int oi = __shfl_xor_sync(0xFFFFFFFFu, id, xor_mask);
    const bool take = keep_better ? topk64_better(ov, oi, v, id) : topk64_better(v, id, ov, oi);
    if (take) { v = ov; id = oi; }
}

template <bool Desc>
__device__ __forceinline__ void warp_bitonic_merge64(float& v0, int& i0, float& v1, int& i1, int lane) {
    const bool swap32 = Desc ? topk64_better(v1, i1, v0, i0) : topk64_better(v0, i0, v1, i1);
    if (swap32) {
        const float tv = v0; v0 = v1; v1 = tv;
        const int ti = i0; i0 = i1; i1 = ti;
    }
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const bool keep_better = Desc ? ((lane & j) == 0) : ((lane & j) != 0);
        topk64_cas(v0, i0, j, keep_better);
        topk64_cas(v1, i1, j, keep_better);
    }
}

template <bool Desc>
__device__ __forceinline__ void warp_bitonic_sort64(float& v0, int& i0, float& v1, int& i1, int lane) {
#pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool dir_desc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            const bool keep_better = (dir_desc == ((lane & j) == 0));
            topk64_cas(v0, i0, j, keep_better);
            topk64_cas(v1, i1, j, keep_better);
        }
    }
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const bool lo_in_pair = ((lane & j) == 0);
        topk64_cas(v0, i0, j, lo_in_pair);
        topk64_cas(v1, i1, j, !lo_in_pair);
    }
    warp_bitonic_merge64<Desc>(v0, i0, v1, i1, lane);
}

// Exact transcription of sampler.cu:philox_uniform and gumbel_exp (device math, zero host drift).
__device__ __forceinline__ void bm64_philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                      uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
}

__device__ __forceinline__ float bm64_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = static_cast<uint32_t>(counter), c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = static_cast<uint32_t>(seed), c3 = static_cast<uint32_t>(seed >> 32);
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        bm64_philox4x32_round(c0, c1, c2, c3, static_cast<uint32_t>(i), 0u);
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ double bm64_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(token) * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

// Merge two descending sorted 64-element lists held across one warp (lane l holds elem l and l+32):
// reverses B to ascending in 2 XOR-31 warp shuffles, takes pairwise max, and runs 1 Batcher bitonic merge64.
// Exact 0.0-ULP by Batcher's Bitonic Split Theorem; 0 SMEM, 0 dependent DRAM loops.
__device__ __forceinline__ void warp_merge_two_sorted_topk64(
    float& av0, int& ai0, float& av1, int& ai1,
    float bv0, int bi0, float bv1, int bi1, int lane) {
    const float brv0 = __shfl_xor_sync(0xFFFFFFFFu, bv1, 31);
    const int   bri0 = __shfl_xor_sync(0xFFFFFFFFu, bi1, 31);
    const float brv1 = __shfl_xor_sync(0xFFFFFFFFu, bv0, 31);
    const int   bri1 = __shfl_xor_sync(0xFFFFFFFFu, bi0, 31);
    if (topk64_better(brv0, bri0, av0, ai0)) { av0 = brv0; ai0 = bri0; }
    if (topk64_better(brv1, bri1, av1, ai1)) { av1 = brv1; ai1 = bri1; }
    warp_bitonic_merge64<true>(av0, ai0, av1, ai1, lane);
}

// Exact transcription of sampler.cu:apply_penalties:
// repeat multiplies non-positive logits and divides positive ones; presence is boolean (count > 0).
// Explicit IEEE rounding guards match sampler.cu (compiled without --use_fast_math, default --fmad=true):
//   - repeat_penalty == 1.0f exact no-op fast path
//   - __fmul_rn / __fdiv_rn prevent FMA contraction across repeat & subtraction
//   - fmaf((float)count, freq, present) + __fsub_rn matches sampler.cu:89 bit-for-bit.
__device__ __forceinline__ float topk64_apply_penalties(
    float logit, int count, float penalty_repeat, float penalty_freq, float penalty_present) {
    if (count <= 0) return logit;
    if (penalty_repeat != 1.0f) {
        logit = (logit <= 0.0f) ? __fmul_rn(logit, penalty_repeat) : __fdiv_rn(logit, penalty_repeat);
    }
    const float pen_delta = fmaf(static_cast<float>(count), penalty_freq, penalty_present);
    return __fsub_rn(logit, pen_delta);
}

__device__ __forceinline__ void topk64_resolve_grammar_row(
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int ridx, const uint32_t*& gm_row, uint32_t& gm_words) {
    gm_row = nullptr;
    gm_words = 0u;
    if (__builtin_expect(grammar_table != nullptr, 0)) {
        if (ridx >= 0 && ridx < kTopk64MaxMaskRows &&
            (((grammar_table->active_mask >> ridx) & 1ull) != 0ull)) {
            gm_row = grammar_table->row_bitmask[ridx];
            gm_words = grammar_table->mask_words;
        }
    }
}

__device__ __forceinline__ void topk64_load_pen_bitmap_dyn(
    const Topk64PenaltyTable* __restrict__ pen_table,
    int pen_row_offset, int T, int sub_start_global,
    int tid, int warp, int lane,
    uint32_t* s_pen_bits, uint32_t (&s_pen_hit)[2]) {
    if (tid == 0) { s_pen_hit[0] = 0u; s_pen_hit[1] = 0u; }
    if (pen_table == nullptr) {
        __syncthreads();
        return;
    }
    const uint64_t amask = pen_table->active_mask;
    if (amask != 0ull) {
        const int total_w = T * 16;
        for (int i = tid; i < total_w; i += 256) {
            s_pen_bits[i] = 0u;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = warp; t < T; t += 8) {
            const int ridx = pen_row_offset + t;
            if (ridx < 0 || ridx >= kTopk64MaxPenRows || (((amask >> ridx) & 1ull) == 0ull)) continue;
            const Topk64PenaltyRow& pr = pen_table->rows[ridx];
            const int n = min(pr.n_entries, kTopk64MaxPenEntries);
            uint32_t hit = 0u;
#pragma unroll 1
            for (int e = lane; e < n; e += 32) {
                const int tok = pr.tok_id[e];
                if (tok >= sub_start_global && (tok - sub_start_global) < kTopk64SubSpan) {
                    const int loc = tok - sub_start_global;
                    atomicOr(&s_pen_bits[t * 16 + (loc >> 5)], 1u << (loc & 31));
                    hit = 1u;
                }
            }
            if (__any_sync(0xFFFFFFFFu, hit != 0u) && lane == 0) {
                atomicOr(&s_pen_hit[t >> 5], 1u << (t & 31));
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void warp_update_topk64(
    int2* __restrict__ s_topk_row,
    const float* __restrict__ s_tile_y_row,
    uint32_t& nf_acc,
    int m0, int half_rows, int vocab_offset, int sentinel_id,
    bool first_tile, int lane,
    const Topk64PenaltyRow* __restrict__ pen_row,
    const uint32_t* __restrict__ s_pen_bits_row,
    int mt,
    const uint32_t* __restrict__ gm_row,
    uint32_t gm_words) {
    const int r0 = m0 + lane;
    const int r1 = r0 + 32;
    const bool ok0 = r0 < half_rows;
    const bool ok1 = r1 < half_rows;
    float v0 = ok0 ? s_tile_y_row[lane] : __int_as_float(0xff800000);
    float v1 = ok1 ? s_tile_y_row[lane + 32] : __int_as_float(0xff800000);

    // 1. Exact IEEE-754 non-finite detection on RAW logits BEFORE grammar bitmask / penalties.
    const uint32_t raw_u0 = __float_as_uint(v0);
    const uint32_t raw_u1 = __float_as_uint(v1);
    const int bad = (ok0 && ((raw_u0 & 0x7f800000u) == 0x7f800000u)) ||
                    (ok1 && ((raw_u1 & 0x7f800000u) == 0x7f800000u));
    if (__any_sync(0xFFFFFFFFu, bad)) nf_acc = 1u;

    // 2. In-CTA post-</think> XGrammar-2 packed uint32_t vocab bitmask (NULL when <think> / unconstrained).
    //    When ((vocab_offset + m0) & 31) == 0, lane 0 loads the 64-bit tile mask once (8B uint2 when 8B-aligned
    //    and in-bounds, else two guarded 4B __ldg loads) and broadcasts via __shfl_sync -> 0.125 B/token.
    //    All-zero 64-token tiles fast-skip penalty scan and bitonic sort/merge (>95% of tiles in strict JSON).
    bool allow0 = ok0;
    bool allow1 = ok1;
    if (__builtin_expect(gm_row != nullptr, 0)) {
        const uint32_t gbase = static_cast<uint32_t>(vocab_offset + m0);
        if (__builtin_expect((gbase & 31u) == 0u, 1)) {
            const uint32_t w0 = gbase >> 5;
            uint32_t mask0 = 0u;
            uint32_t mask1 = 0u;
            if (lane == 0) {
                const bool vec64_ok = ((w0 & 1u) == 0u) &&
                                      ((reinterpret_cast<uintptr_t>(gm_row) & 7u) == 0u) &&
                                      ((w0 + 1u) < gm_words);
                if (vec64_ok) {
                    const uint2 mw = __ldg(reinterpret_cast<const uint2*>(gm_row + w0));
                    mask0 = mw.x;
                    mask1 = mw.y;
                } else {
                    mask0 = (w0 < gm_words) ? __ldg(gm_row + w0) : 0u;
                    mask1 = ((w0 + 1u) < gm_words) ? __ldg(gm_row + w0 + 1u) : 0u;
                }
            }
            mask0 = __shfl_sync(0xFFFFFFFFu, mask0, 0);
            mask1 = __shfl_sync(0xFFFFFFFFu, mask1, 0);
            if ((mask0 | mask1) == 0u) {
                if (first_tile) {
                    s_topk_row[lane] = make_int2(sentinel_id, 0xff800000);
                    s_topk_row[lane + 32] = make_int2(sentinel_id, 0xff800000);
                }
                return;
            }
            allow0 = allow0 && (((mask0 >> lane) & 1u) != 0u);
            allow1 = allow1 && (((mask1 >> lane) & 1u) != 0u);
        } else {
            const uint32_t g0 = static_cast<uint32_t>(vocab_offset + r0);
            const uint32_t g1 = static_cast<uint32_t>(vocab_offset + r1);
            const uint32_t w0 = g0 >> 5;
            const uint32_t w1 = g1 >> 5;
            allow0 = allow0 && (w0 < gm_words) && (((__ldg(gm_row + w0) >> (g0 & 31u)) & 1u) != 0u);
            allow1 = allow1 && (w1 < gm_words) && (((__ldg(gm_row + w1) >> (g1 & 31u)) & 1u) != 0u);
            if (!__any_sync(0xFFFFFFFFu, allow0 || allow1)) {
                if (first_tile) {
                    s_topk_row[lane] = make_int2(sentinel_id, 0xff800000);
                    s_topk_row[lane + 32] = make_int2(sentinel_id, 0xff800000);
                }
                return;
            }
        }
        if (!allow0) v0 = __int_as_float(0xff800000);
        if (!allow1) v1 = __int_as_float(0xff800000);
    }

    // 3. Per-verify-row exact penalties via 512-bit SMEM membership bitmap (allowed tokens only).
    if (__builtin_expect(pen_row != nullptr, 0)) {
        const uint32_t w0 = s_pen_bits_row[mt * 2];
        const uint32_t w1 = s_pen_bits_row[mt * 2 + 1];
        if ((w0 | w1) != 0u) {
            const int n_pen = min(pen_row->n_entries, kTopk64MaxPenEntries);
            if (allow0 && ((w0 >> lane) & 1u)) {
                const int gid0 = vocab_offset + r0;
                int cnt = 0;
#pragma unroll 1
                for (int e = 0; e < n_pen; ++e) {
                    if (pen_row->tok_id[e] == gid0) { cnt = static_cast<int>(pen_row->count[e]); break; }
                }
                v0 = topk64_apply_penalties(v0, cnt, pen_row->penalty_repeat,
                                            pen_row->penalty_freq, pen_row->penalty_present);
            }
            if (allow1 && ((w1 >> lane) & 1u)) {
                const int gid1 = vocab_offset + r1;
                int cnt = 0;
#pragma unroll 1
                for (int e = 0; e < n_pen; ++e) {
                    if (pen_row->tok_id[e] == gid1) { cnt = static_cast<int>(pen_row->count[e]); break; }
                }
                v1 = topk64_apply_penalties(v1, cnt, pen_row->penalty_repeat,
                                            pen_row->penalty_freq, pen_row->penalty_present);
            }
        }
    }

    // 4. Drop masked-out, NaN, and -Inf tokens to (sentinel_id, -INFINITY) before Warp Bitonic Top-64.
    const uint32_t u0 = __float_as_uint(v0);
    const uint32_t u1 = __float_as_uint(v1);
    const bool drop0 = !allow0 || ((u0 & 0x7fffffffu) > 0x7f800000u) || (u0 == 0xff800000u);
    const bool drop1 = !allow1 || ((u1 & 0x7fffffffu) > 0x7f800000u) || (u1 == 0xff800000u);
    int i0 = drop0 ? sentinel_id : (vocab_offset + r0);
    int i1 = drop1 ? sentinel_id : (vocab_offset + r1);
    if (drop0) v0 = __int_as_float(0xff800000);
    if (drop1) v1 = __int_as_float(0xff800000);

    if (first_tile) {
        warp_bitonic_sort64<true>(v0, i0, v1, i1, lane);
        s_topk_row[lane] = make_int2(i0, __float_as_int(v0));
        s_topk_row[lane + 32] = make_int2(i1, __float_as_int(v1));
        return;
    }

    const int2 tail = s_topk_row[63];
    const float tv = __int_as_float(tail.y);
    const int ti = tail.x;
    const bool beat = topk64_better(v0, i0, tv, ti) || topk64_better(v1, i1, tv, ti);
    if (!__any_sync(0xFFFFFFFFu, beat)) return;

    warp_bitonic_sort64<false>(v0, i0, v1, i1, lane);

    const int2 e0 = s_topk_row[lane];
    const int2 e1 = s_topk_row[lane + 32];
    float a0 = __int_as_float(e0.y);
    int ai0 = e0.x;
    float a1 = __int_as_float(e1.y);
    int ai1 = e1.x;
    if (topk64_better(v0, i0, a0, ai0)) { a0 = v0; ai0 = i0; }
    if (topk64_better(v1, i1, a1, ai1)) { a1 = v1; ai1 = i1; }

    warp_bitonic_merge64<true>(a0, ai0, a1, ai1, lane);
    s_topk_row[lane] = make_int2(ai0, __float_as_int(a0));
    s_topk_row[lane + 32] = make_int2(ai1, __float_as_int(a1));
}

// Standard 10-round Philox4x32_10 keyed strictly on (seed, counter, global_tok_id >> 2, domain_salt),
// 4-lane amortized via warp shuffle -> TP1==TP2==TP3==TP4 & B=1==B=36 bit-exact.
__device__ __forceinline__ void bm64_philox4x32_10_std(
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1) {
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        const uint32_t lo0 = 0xD2511F53u * c0;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        const uint32_t lo1 = 0xCD9E8D57u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

__device__ __forceinline__ uint32_t bm64_flash_philox_u32_warp(
    uint64_t seed, uint64_t counter, uint32_t domain_salt,
    uint32_t global_tok_id, bool aligned4, int lane) {
    if (__builtin_expect(aligned4, 1)) {
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        if ((lane & 3) == 0) {
            w0 = static_cast<uint32_t>(counter);
            w1 = static_cast<uint32_t>(counter >> 32);
            w2 = global_tok_id >> 2;
            w3 = domain_salt;
            bm64_philox4x32_10_std(w0, w1, w2, w3,
                                   static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
        }
        const int leader = lane & ~3;
        const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, w0, leader);
        const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, w1, leader);
        const uint32_t r2 = __shfl_sync(0xFFFFFFFFu, w2, leader);
        const uint32_t r3 = __shfl_sync(0xFFFFFFFFu, w3, leader);
        const int sub = lane & 3;
        return (sub == 0) ? r0 : ((sub == 1) ? r1 : ((sub == 2) ? r2 : r3));
    }
    uint32_t w0 = static_cast<uint32_t>(counter);
    uint32_t w1 = static_cast<uint32_t>(counter >> 32);
    uint32_t w2 = global_tok_id >> 2;
    uint32_t w3 = domain_salt;
    bm64_philox4x32_10_std(w0, w1, w2, w3,
                           static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    const uint32_t sub = global_tok_id & 3u;
    return (sub == 0u) ? w0 : ((sub == 1u) ? w1 : ((sub == 2u) ? w2 : w3));
}

// Zero-FP64, zero-NaN/Inf two-sided FP32 Gumbel transform: strictly finite in [-3.130, +22.874]
// for every uint32_t r in [0, 2^32 - 1] using IEEE logf/log1pf.
__device__ __forceinline__ float bm64_flash_gumbel_from_u32(uint32_t r) {
    const bool hi_tail = (r < 0x80000000u);
    const uint32_t r_sym = hi_tail ? r : ~r;
    const float t = __fmaf_rn(__uint2float_rn(r_sym), 2.3283064365386963e-10f, 1.1641532182693481e-10f);
    const float e = hi_tail ? -log1pf(-t) : -logf(t);
    return -logf(e);
}

// In-register 64-token FlashSampling / Greedy warp epilogue:
// raw nf -> XGrammar-2 bitmask -> exact penalties -> optional coordinate-pure Philox Gumbel-Max ->
// canonical -0.0f -> +0.0f -> 5-shuffle warp argmax folded into (best_val, best_id).
__device__ __forceinline__ void warp_update_flash16(
    float& best_val, int& best_id, uint32_t& nf_acc,
    const float* __restrict__ s_tile_y_row,
    int m0, int half_rows, int vocab_offset, int sentinel_id, int lane,
    const Topk64PenaltyRow* __restrict__ pen_row,
    const uint32_t* __restrict__ s_pen_bits_row, int mt,
    const uint32_t* __restrict__ gm_row, uint32_t gm_words,
    const Topk64FlashRowParams* __restrict__ flash_rp) {
    const int r0 = m0 + lane;
    const int r1 = r0 + 32;
    const bool ok0 = r0 < half_rows;
    const bool ok1 = r1 < half_rows;
    float v0 = ok0 ? s_tile_y_row[lane] : __int_as_float(0xff800000);
    float v1 = ok1 ? s_tile_y_row[lane + 32] : __int_as_float(0xff800000);

    // 1. Exact IEEE-754 non-finite detection on RAW logits BEFORE grammar bitmask / penalties / Gumbel.
    const uint32_t raw_u0 = __float_as_uint(v0);
    const uint32_t raw_u1 = __float_as_uint(v1);
    const int bad = (ok0 && ((raw_u0 & 0x7f800000u) == 0x7f800000u)) ||
                    (ok1 && ((raw_u1 & 0x7f800000u) == 0x7f800000u));
    if (__any_sync(0xFFFFFFFFu, bad)) nf_acc = 1u;

    // 2. XGrammar-2 bitmask + all-zero tile fast-skip.
    bool allow0 = ok0;
    bool allow1 = ok1;
    if (__builtin_expect(gm_row != nullptr, 0)) {
        const uint32_t gbase = static_cast<uint32_t>(vocab_offset + m0);
        if (__builtin_expect((gbase & 31u) == 0u, 1)) {
            const uint32_t w0 = gbase >> 5;
            uint32_t mask0 = 0u, mask1 = 0u;
            if (lane == 0) {
                const bool vec64_ok = ((w0 & 1u) == 0u) &&
                                      ((reinterpret_cast<uintptr_t>(gm_row) & 7u) == 0u) &&
                                      ((w0 + 1u) < gm_words);
                if (vec64_ok) {
                    const uint2 mw = __ldg(reinterpret_cast<const uint2*>(gm_row + w0));
                    mask0 = mw.x; mask1 = mw.y;
                } else {
                    mask0 = (w0 < gm_words) ? __ldg(gm_row + w0) : 0u;
                    mask1 = ((w0 + 1u) < gm_words) ? __ldg(gm_row + w0 + 1u) : 0u;
                }
            }
            mask0 = __shfl_sync(0xFFFFFFFFu, mask0, 0);
            mask1 = __shfl_sync(0xFFFFFFFFu, mask1, 0);
            if ((mask0 | mask1) == 0u) return;
            allow0 = allow0 && (((mask0 >> lane) & 1u) != 0u);
            allow1 = allow1 && (((mask1 >> lane) & 1u) != 0u);
        } else {
            const uint32_t g0 = static_cast<uint32_t>(vocab_offset + r0);
            const uint32_t g1 = static_cast<uint32_t>(vocab_offset + r1);
            const uint32_t w0 = g0 >> 5;
            const uint32_t w1 = g1 >> 5;
            allow0 = allow0 && (w0 < gm_words) && (((__ldg(gm_row + w0) >> (g0 & 31u)) & 1u) != 0u);
            allow1 = allow1 && (w1 < gm_words) && (((__ldg(gm_row + w1) >> (g1 & 31u)) & 1u) != 0u);
            if (!__any_sync(0xFFFFFFFFu, allow0 || allow1)) return;
        }
        if (!allow0) v0 = __int_as_float(0xff800000);
        if (!allow1) v1 = __int_as_float(0xff800000);
    }

    // 3. Per-verify-row exact penalties via 512-bit SMEM membership bitmap.
    if (__builtin_expect(pen_row != nullptr, 0)) {
        const uint32_t w0 = s_pen_bits_row[mt * 2];
        const uint32_t w1 = s_pen_bits_row[mt * 2 + 1];
        if ((w0 | w1) != 0u) {
            const int n_pen = min(pen_row->n_entries, kTopk64MaxPenEntries);
            if (allow0 && ((w0 >> lane) & 1u)) {
                const int gid0 = vocab_offset + r0;
                int cnt = 0;
#pragma unroll 1
                for (int e = 0; e < n_pen; ++e) {
                    if (pen_row->tok_id[e] == gid0) { cnt = static_cast<int>(pen_row->count[e]); break; }
                }
                v0 = topk64_apply_penalties(v0, cnt, pen_row->penalty_repeat,
                                            pen_row->penalty_freq, pen_row->penalty_present);
            }
            if (allow1 && ((w1 >> lane) & 1u)) {
                const int gid1 = vocab_offset + r1;
                int cnt = 0;
#pragma unroll 1
                for (int e = 0; e < n_pen; ++e) {
                    if (pen_row->tok_id[e] == gid1) { cnt = static_cast<int>(pen_row->count[e]); break; }
                }
                v1 = topk64_apply_penalties(v1, cnt, pen_row->penalty_repeat,
                                            pen_row->penalty_freq, pen_row->penalty_present);
            }
        }
    }

    // 4. Filter NaN / -Inf / masked-out BEFORE optional Gumbel-Max scoring.
    const uint32_t u0 = __float_as_uint(v0);
    const uint32_t u1 = __float_as_uint(v1);
    const bool drop0 = !allow0 || ((u0 & 0x7fffffffu) > 0x7f800000u) || (u0 == 0xff800000u);
    const bool drop1 = !allow1 || ((u1 & 0x7fffffffu) > 0x7f800000u) || (u1 == 0xff800000u);
    const int i0 = drop0 ? sentinel_id : (vocab_offset + r0);
    const int i1 = drop1 ? sentinel_id : (vocab_offset + r1);
    if (drop0) v0 = __int_as_float(0xff800000);
    if (drop1) v1 = __int_as_float(0xff800000);

    // 5. Optional coordinate-pure zero-FP64 two-sided FP32 Gumbel-Max (mode == 1).
    if (__builtin_expect(flash_rp != nullptr && flash_rp->mode == 1u, 0)) {
        const bool aligned4 = (((vocab_offset + m0) & 3) == 0);
        const uint32_t pr0 = bm64_flash_philox_u32_warp(
            flash_rp->seed, flash_rp->counter, flash_rp->domain_salt,
            static_cast<uint32_t>(vocab_offset + r0), aligned4, lane);
        const uint32_t pr1 = bm64_flash_philox_u32_warp(
            flash_rp->seed, flash_rp->counter, flash_rp->domain_salt,
            static_cast<uint32_t>(vocab_offset + r1), aligned4, lane);
        const float inv_t = flash_rp->inv_temp;
        if (!drop0) v0 = __fmaf_rn(v0, inv_t, bm64_flash_gumbel_from_u32(pr0));
        if (!drop1) v1 = __fmaf_rn(v1, inv_t, bm64_flash_gumbel_from_u32(pr1));
    }

    // 6. Canonicalize -0.0f -> +0.0f and run 5-shuffle warp argmax.
    if (v0 == 0.0f) v0 = 0.0f;
    if (v1 == 0.0f) v1 = 0.0f;
    float lv = v0;
    int li = i0;
    if (topk64_better(v1, i1, lv, li)) { lv = v1; li = i1; }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
        if (topk64_better(ov, oi, lv, li)) { lv = ov; li = oi; }
    }
    if (lane == 0 && topk64_better(lv, li, best_val, best_id)) {
        best_val = lv;
        best_id = li;
    }
}

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(256)
split_head_zero_u32_kernel(uint32_t* __restrict__ dst, int n) {
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) dst[i] = 0u;
}

// Single-CTA async GPU packer for device-resident verify penalty histories `[T, hist_len]` ->
// `Topk64PenaltyTable` (zero host sync, CUDA-Graph-capture safe, 0 B ptxas reg-spills).
__global__ void __launch_bounds__(256)
split_head_bm64_pack_penalties_kernel(
    const int32_t* __restrict__ d_hist, int hist_len, int T,
    int penalty_last_n, float penalty_repeat, float penalty_freq, float penalty_present,
    int full_n_vocab, Topk64PenaltyTable* __restrict__ d_pen_table, uint32_t* __restrict__ d_overflow_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t  s_tok[8][kTopk64MaxPenEntries];
    __shared__ uint16_t s_cnt[8][kTopk64MaxPenEntries];
    __shared__ uint32_t s_amask_lo;
    __shared__ uint32_t s_amask_hi;
    __shared__ uint32_t s_overflow;

    if (tid == 0) {
        s_amask_lo = 0u;
        s_amask_hi = 0u;
        s_overflow = 0u;
    }
    __syncthreads();

    const bool noop = (d_hist == nullptr) || (hist_len <= 0) || (T <= 0) || (penalty_last_n <= 0) ||
                      (penalty_repeat == 1.0f && penalty_freq == 0.0f && penalty_present == 0.0f);
    if (!noop) {
        const bool bad_params = !(penalty_repeat > 0.0f) || isnan(penalty_repeat) || isinf(penalty_repeat) ||
                                isnan(penalty_freq) || isinf(penalty_freq) ||
                                isnan(penalty_present) || isinf(penalty_present);
        if (bad_params) {
            if (tid == 0) s_overflow = 1u;
        } else {
            const int hlen = penalty_last_n < hist_len ? penalty_last_n : hist_len;
            const int rows = T < kTopk64MaxPenRows ? T : kTopk64MaxPenRows;
#pragma unroll 1
            for (int t = warp; t < rows; t += 8) {
                const int32_t* hrow = d_hist + static_cast<size_t>(t) * static_cast<size_t>(hist_len) + (hist_len - hlen);
                int n = 0;
                int ovf = 0;
#pragma unroll 1
                for (int i = 0; i < hlen; ++i) {
                    const int32_t v = hrow[i];
                    if (v < 0 || (full_n_vocab > 0 && v >= full_n_vocab)) continue;
                    int found = -1;
#pragma unroll 1
                    for (int base = 0; base < n; base += 32) {
                        const int idx = base + lane;
                        const bool eq = (idx < n) && (s_tok[warp][idx] == v);
                        const unsigned m = __ballot_sync(0xFFFFFFFFu, eq);
                        if (m != 0u) {
                            found = base + (__ffs(static_cast<int>(m)) - 1);
                            break;
                        }
                    }
                    if (found >= 0) {
                        if (lane == 0) {
                            if (s_cnt[warp][found] == 0xFFFFu) ovf = 1;
                            else s_cnt[warp][found] = static_cast<uint16_t>(s_cnt[warp][found] + 1u);
                        }
                        ovf = __shfl_sync(0xFFFFFFFFu, ovf, 0);
                        if (ovf != 0) break;
                    } else if (n < kTopk64MaxPenEntries) {
                        if (lane == 0) {
                            s_tok[warp][n] = v;
                            s_cnt[warp][n] = 1u;
                        }
                        ++n;
                        __syncwarp();
                    } else {
                        ovf = 1;
                        break;
                    }
                }
                Topk64PenaltyRow& dst = d_pen_table->rows[t];
                if (ovf != 0) {
                    if (lane == 0) {
                        dst.n_entries = 0;
                        atomicOr(&s_overflow, 1u);
                    }
                } else {
                    __syncwarp();
#pragma unroll 1
                    for (int e = lane; e < n; e += 32) {
                        dst.tok_id[e] = s_tok[warp][e];
                        dst.count[e] = s_cnt[warp][e];
                    }
                    if (lane == 0) {
                        dst.penalty_repeat = penalty_repeat;
                        dst.penalty_freq = penalty_freq;
                        dst.penalty_present = penalty_present;
                        dst.n_entries = n;
                        if (n > 0) {
                            if (t < 32) atomicOr(&s_amask_lo, 1u << t);
                            else        atomicOr(&s_amask_hi, 1u << (t - 32));
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const uint64_t amask = static_cast<uint64_t>(s_amask_lo) | (static_cast<uint64_t>(s_amask_hi) << 32);
        d_pen_table->active_mask = (s_overflow == 0u) ? amask : 0ull;
        d_pen_table->_pad0 = 0ull;
        if (d_overflow_out != nullptr) *d_overflow_out = s_overflow;
    }
#else
    (void) d_hist; (void) hist_len; (void) T; (void) penalty_last_n; (void) penalty_repeat;
    (void) penalty_freq; (void) penalty_present; (void) full_n_vocab; (void) d_pen_table; (void) d_overflow_out;
#endif
}

// =================================================================================================
// Q6_K BM=64 Zero-DRAM Top-64 Kernels (Unified 0-ULP Accumulation Order across T=1..64)
//   - `t16` (T=1..16): 43.5 KiB static SMEM (2 CTAs/SM), zero-bank-conflict `sw[2][64][240]`
//   - `wide` (T=17..64): single-pass over output.weight, exact `T*320 B` dynamic SMEM (2 CTAs/SM
//     through T=40), L2-resident `sub_cand` Top-64 -> 0 B ptxas reg-spills on sm_86 & sm_89.
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
split_head_q6k_bm64_topk64_t16_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(half_rows) * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[2][BM][kQ6kSwStride];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            __half dx[BN * 8];
        } x;
        float tile_y[BN][BM];
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN * 16];
    __shared__ uint32_t s_pen_hit[2];
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const int n_passes = (T + 7) >> 3;
    uint32_t nf_bits = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const size_t coff = static_cast<size_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + static_cast<size_t>(row_ok ? row : 0) * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + static_cast<size_t>(w_seg) * 16u;
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        const int off0_base = static_cast<int>((w_lo + static_cast<size_t>(v0 ? r0 : 0) * rbytes) & 15u);
        const int off1_base = static_cast<int>((w_lo + static_cast<size_t>(v1 ? r1 : 0) * rbytes) & 15u);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            bm64_load_q81_chunk<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const size_t coff = static_cast<size_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + static_cast<size_t>(row) * rbytes + coff;
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + static_cast<size_t>(w_seg) * 16u;
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < half_rows) && (tok_base < T)) {
                const int c2 = chunk << 1;
                bm64_eval_q6k_nrange(
                    &sw[cur][lr0][(off0_base + c2) & 15],
                    &sw[cur][lr1][(off1_base + c2) & 15],
                    v0, v1, u.x.xq, u.x.dx, tok_base, 0, 2, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig, t1 = t0 + 1;
        if (t0 < T) { u.tile_y[t0][lr0] = acc[0]; u.tile_y[t0][lr1] = acc[2]; }
        if (t1 < T) { u.tile_y[t1][lr0] = acc[1]; u.tile_y[t1][lr1] = acc[3]; }
        __syncthreads();

#pragma unroll 1
        for (int pass = 0; pass < n_passes; ++pass) {
            const int row_t = warp + (pass << 3);
            if (row_t < T) {
                const int ridx = pen_row_offset + row_t;
                const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ((s_pen_hit[0] >> row_t) & 1u))
                                                    ? &pen_table->rows[ridx]
                                                    : nullptr;
                const uint32_t* gm_row = nullptr;
                uint32_t gm_words = 0u;
                topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
                uint32_t nf_local = (nf_bits >> pass) & 1u;
                warp_update_topk64(s_topk[row_t], u.tile_y[row_t], nf_local, m0, half_rows,
                                   vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                                   gm_row, gm_words);
                if (nf_local != 0u) nf_bits |= (1u << pass);
            }
        }
        __syncthreads();
    }

#pragma unroll 1
    for (int pass = 0; pass < n_passes; ++pass) {
        const int row_t = warp + (pass << 3);
        if (row_t < T) {
            int2* dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                    static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            dst[lane] = s_topk[row_t][lane];
            dst[lane + 32] = s_topk[row_t][lane + 32];
            if (nf_half != nullptr && lane == 0 && ((nf_bits >> pass) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

// Register-accumulated single-pass Q6_K kernel for T=17..32 (`WT=32` peak batch):
//   - Holds `acc0[4]` (tokens 0..15) and `acc1[4]` (tokens 16..T-1) strictly in registers across
//     all K chunks -> ZERO `s_tile_y` SMEM round-trips inside K-loop.
//   - Aliases `s_x1` (4,608 B) into the `s_tile_y` dynamic SMEM slice during the K-loop ->
//     2 `__syncthreads()` per chunk (half of `wide`), dequantizes Q6_K weights ONCE across both
//     token groups, overlaps both Q8_1 loads with `cp.async.cg`, keeps `2 CTAs/SM` through T=32,
//     and uses host-guarded `uint32_t` weight offsets (0-ULP vs `t16` & `wide`, 0 B ptxas reg-spills).
__global__ void __launch_bounds__(256, 2)
split_head_q6k_bm64_topk64_t32_reg_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const uint32_t rbytes_u32 = static_cast<uint32_t>(chunks) * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(half_rows) * static_cast<size_t>(rbytes_u32);
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);
    const int grp1_t = T - BN;
    const bool run_grp1 = (tok_base < grp1_t);

    extern __shared__ uint8_t s_dyn[];
    const size_t pen_bytes = (static_cast<size_t>(T) * 64u + 15u) & ~size_t(15);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn);
    uint8_t* const s_xy_base = s_dyn + pen_bytes;
    int8_t* const s_xq1 = reinterpret_cast<int8_t*>(s_xy_base);
    __half* const s_dx1 = reinterpret_cast<__half*>(s_xy_base + BN * kXqRowStride);
    float* const s_tile_y = reinterpret_cast<float*>(s_xy_base);

    __shared__ alignas(16) uint8_t sw[2][BM][kQ6kSwStride];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x0;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ uint32_t s_nf[2];

    if (tid == 0) { s_nf[0] = 0u; s_nf[1] = 0u; }
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const uint32_t coff = static_cast<uint32_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(row_ok ? row : 0) * rbytes_u32 + coff);
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + static_cast<uintptr_t>(static_cast<uint32_t>(w_seg) * 16u);
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        const int off0_base = static_cast<int>((w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(v0 ? r0 : 0) * rbytes_u32)) & 15u);
        const int off1_base = static_cast<int>((w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(v1 ? r1 : 0) * rbytes_u32)) & 15u);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            bm64_load_q81_chunk<BN>(xq, s_x0.xq, s_x0.dx, 0, BN, nb32, chunk << 3, tid);
            bm64_load_q81_chunk<BN>(xq, s_xq1, s_dx1, BN, grp1_t, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const uint32_t coff = static_cast<uint32_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(row) * rbytes_u32 + coff);
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + static_cast<uintptr_t>(static_cast<uint32_t>(w_seg) * 16u);
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if (m0 + mw * 16 < half_rows) {
                const int c2 = chunk << 1;
                bm64_eval_q6k_nrange_2grp(
                    &sw[cur][lr0][(off0_base + c2) & 15],
                    &sw[cur][lr1][(off1_base + c2) & 15],
                    v0, v1, s_x0.xq, s_x0.dx, s_xq1, s_dx1,
                    tok_base, run_grp1, g, tig, acc0, acc1);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig, t1 = t0 + 1;
        s_tile_y[t0 * BM + lr0] = acc0[0]; s_tile_y[t0 * BM + lr1] = acc0[2];
        s_tile_y[t1 * BM + lr0] = acc0[1]; s_tile_y[t1 * BM + lr1] = acc0[3];
        if (BN + t0 < T) { s_tile_y[(BN + t0) * BM + lr0] = acc1[0]; s_tile_y[(BN + t0) * BM + lr1] = acc1[2]; }
        if (BN + t1 < T) { s_tile_y[(BN + t1) * BM + lr0] = acc1[1]; s_tile_y[(BN + t1) * BM + lr1] = acc1[3]; }
        __syncthreads();

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = pen_row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            int2* const dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                          static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            uint32_t nf_local = 0u;
            warp_update_topk64(dst, s_tile_y + row_t * BM, nf_local, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                               gm_row, gm_words);
            if (nf_local != 0u && lane == 0) {
                atomicOr(&s_nf[row_t >> 5], 1u << (row_t & 31));
            }
        }
        __syncthreads();
    }

    if (nf_half != nullptr) {
        for (int row_t = tid; row_t < T; row_t += 256) {
            if (((s_nf[row_t >> 5] >> (row_t & 31)) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_q6k_bm64_topk64_wide_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(half_rows) * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    extern __shared__ uint8_t s_dyn[];
    float* const s_tile_y = reinterpret_cast<float*>(s_dyn);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn + static_cast<size_t>(T) * 256u);

    __shared__ alignas(16) uint8_t sw[2][BM][kQ6kSwStride];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ uint32_t s_nf[2];

    if (tid == 0) { s_nf[0] = 0u; s_nf[1] = 0u; }
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const size_t coff = static_cast<size_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + static_cast<size_t>(row_ok ? row : 0) * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + static_cast<size_t>(w_seg) * 16u;
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        const int off0_base = static_cast<int>((w_lo + static_cast<size_t>(v0 ? r0 : 0) * rbytes) & 15u);
        const int off1_base = static_cast<int>((w_lo + static_cast<size_t>(v1 ? r1 : 0) * rbytes) & 15u);

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const size_t coff = static_cast<size_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + static_cast<size_t>(row) * rbytes + coff;
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + static_cast<size_t>(w_seg) * 16u;
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int c2 = chunk << 1;
            const uint8_t* const blk0 = &sw[cur][lr0][(off0_base + c2) & 15];
            const uint8_t* const blk1 = &sw[cur][lr1][(off1_base + c2) & 15];

#pragma unroll 1
            for (int grp_base = 0; grp_base < T; grp_base += BN) {
                const int grp_t = min(BN, T - grp_base);
                bm64_load_q81_chunk<BN>(xq, s_x.xq, s_x.dx, grp_base, grp_t, nb32, chunk << 3, tid);
                __syncthreads();

                if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
                    const int gt0 = grp_base + tok_base + 2 * tig;
                    const int gt1 = gt0 + 1;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (chunk > 0) {
                        if (gt0 < T) { acc[0] = s_tile_y[gt0 * BM + lr0]; acc[2] = s_tile_y[gt0 * BM + lr1]; }
                        if (gt1 < T) { acc[1] = s_tile_y[gt1 * BM + lr0]; acc[3] = s_tile_y[gt1 * BM + lr1]; }
                    }
                    bm64_eval_q6k_nrange(blk0, blk1, v0, v1, s_x.xq, s_x.dx, tok_base, 0, 2, g, tig, acc);
                    if (gt0 < T) { s_tile_y[gt0 * BM + lr0] = acc[0]; s_tile_y[gt0 * BM + lr1] = acc[2]; }
                    if (gt1 < T) { s_tile_y[gt1 * BM + lr0] = acc[1]; s_tile_y[gt1 * BM + lr1] = acc[3]; }
                }
                __syncthreads();
            }
        }

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = pen_row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            int2* const dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                          static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            uint32_t nf_local = 0u;
            warp_update_topk64(dst, s_tile_y + row_t * BM, nf_local, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                               gm_row, gm_words);
            if (nf_local != 0u && lane == 0) {
                atomicOr(&s_nf[row_t >> 5], 1u << (row_t & 31));
            }
        }
        __syncthreads();
    }

    if (nf_half != nullptr) {
        for (int row_t = tid; row_t < T; row_t += 256) {
            if (((s_nf[row_t >> 5] >> (row_t & 31)) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

// =================================================================================================
// Q5_K BM=64 Zero-DRAM Top-64 Kernels (Unified 0-ULP Accumulation Order across T=1..64)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
split_head_q5k_bm64_topk64_t16_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 176u;

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            float dx[BN * 8];
            float xs[BN * 8];
        } x;
        float tile_y[BN][BM];
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN * 16];
    __shared__ uint32_t s_pen_hit[2];
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const int n_passes = (T + 7) >> 3;
    uint32_t nf_bits = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 11) {
                const size_t coff = static_cast<size_t>(chunk) * 176u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool ok = row < half_rows;
                    const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(w_seg) * 16u;
                    const int z = ok ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            bm64_load_q81_chunk_xs<BN>(xq, u.x.xq, u.x.dx, u.x.xs, 0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < half_rows) && (tok_base < T)) {
                bm64_eval_q5k_jrange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                     u.x.xq, u.x.dx, u.x.xs, tok_base, 0, 4, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig, t1 = t0 + 1;
        if (t0 < T) { u.tile_y[t0][lr0] = acc[0]; u.tile_y[t0][lr1] = acc[2]; }
        if (t1 < T) { u.tile_y[t1][lr0] = acc[1]; u.tile_y[t1][lr1] = acc[3]; }
        __syncthreads();

#pragma unroll 1
        for (int pass = 0; pass < n_passes; ++pass) {
            const int row_t = warp + (pass << 3);
            if (row_t < T) {
                const int ridx = pen_row_offset + row_t;
                const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ((s_pen_hit[0] >> row_t) & 1u))
                                                    ? &pen_table->rows[ridx]
                                                    : nullptr;
                const uint32_t* gm_row = nullptr;
                uint32_t gm_words = 0u;
                topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
                uint32_t nf_local = (nf_bits >> pass) & 1u;
                warp_update_topk64(s_topk[row_t], u.tile_y[row_t], nf_local, m0, half_rows,
                                   vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                                   gm_row, gm_words);
                if (nf_local != 0u) nf_bits |= (1u << pass);
            }
        }
        __syncthreads();
    }

#pragma unroll 1
    for (int pass = 0; pass < n_passes; ++pass) {
        const int row_t = warp + (pass << 3);
        if (row_t < T) {
            int2* dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                    static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            dst[lane] = s_topk[row_t][lane];
            dst[lane + 32] = s_topk[row_t][lane + 32];
            if (nf_half != nullptr && lane == 0 && ((nf_bits >> pass) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_q5k_bm64_topk64_wide_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 176u;

    extern __shared__ uint8_t s_dyn[];
    float* const s_tile_y = reinterpret_cast<float*>(s_dyn);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn + static_cast<size_t>(T) * 256u);

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        float dx[BN * 8];
        float xs[BN * 8];
    } s_x;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ uint32_t s_nf[2];

    if (tid == 0) { s_nf[0] = 0u; s_nf[1] = 0u; }
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 11) {
                const size_t coff = static_cast<size_t>(chunk) * 176u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool ok = row < half_rows;
                    const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(w_seg) * 16u;
                    const int z = ok ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

#pragma unroll 1
            for (int grp_base = 0; grp_base < T; grp_base += BN) {
                const int grp_t = min(BN, T - grp_base);
                bm64_load_q81_chunk_xs<BN>(xq, s_x.xq, s_x.dx, s_x.xs, grp_base, grp_t, nb32, chunk << 3, tid);
                __syncthreads();

                if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
                    const int gt0 = grp_base + tok_base + 2 * tig;
                    const int gt1 = gt0 + 1;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (chunk > 0) {
                        if (gt0 < T) { acc[0] = s_tile_y[gt0 * BM + lr0]; acc[2] = s_tile_y[gt0 * BM + lr1]; }
                        if (gt1 < T) { acc[1] = s_tile_y[gt1 * BM + lr0]; acc[3] = s_tile_y[gt1 * BM + lr1]; }
                    }
                    bm64_eval_q5k_jrange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                         s_x.xq, s_x.dx, s_x.xs, tok_base, 0, 4, g, tig, acc);
                    if (gt0 < T) { s_tile_y[gt0 * BM + lr0] = acc[0]; s_tile_y[gt0 * BM + lr1] = acc[2]; }
                    if (gt1 < T) { s_tile_y[gt1 * BM + lr0] = acc[1]; s_tile_y[gt1 * BM + lr1] = acc[3]; }
                }
                __syncthreads();
            }
        }

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = pen_row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            int2* const dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                          static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            uint32_t nf_local = 0u;
            warp_update_topk64(dst, s_tile_y + row_t * BM, nf_local, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                               gm_row, gm_words);
            if (nf_local != 0u && lane == 0) {
                atomicOr(&s_nf[row_t >> 5], 1u << (row_t & 31));
            }
        }
        __syncthreads();
    }

    if (nf_half != nullptr) {
        for (int row_t = tid; row_t < T; row_t += 256) {
            if (((s_nf[row_t >> 5] >> (row_t & 31)) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

// =================================================================================================
// Q8_0 BM=64 Zero-DRAM Top-64 Kernels (Unified 0-ULP Accumulation Order across T=1..64;
// magic-multiply replaces inner-loop `idx / 17` division)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
split_head_q8_0_bm64_topk64_t16_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 272u;

    __shared__ alignas(16) uint8_t sw[2][BM][272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            __half dx[BN * 8];
        } x;
        float tile_y[BN][BM];
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN * 16];
    __shared__ uint32_t s_pen_hit[2];
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int n_passes = (T + 7) >> 3;
    uint32_t nf_bits = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            const size_t coff = static_cast<size_t>(chunk) * 272u;
#pragma unroll 1
            for (int idx = tid; idx < BM * 17; idx += 256) {
                const int lr = (idx * 3856) >> 16;  // exact floor(idx / 17) for all 0 <= idx < 1088
                const int seg = idx - lr * 17;
                const int row = m0 + lr;
                const bool ok = row < half_rows;
                const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(seg) * 16u;
                const int z = ok ? 16 : 0;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][seg * 16]));
                bm64_cp_async_cg_16_z(smem, src, z);
            }
        };

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            bm64_load_q81_chunk<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < half_rows) && (tok_base < T)) {
                bm64_eval_q8_0_brange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                      u.x.xq, u.x.dx, tok_base, 0, 8, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig, t1 = t0 + 1;
        if (t0 < T) { u.tile_y[t0][lr0] = acc[0]; u.tile_y[t0][lr1] = acc[2]; }
        if (t1 < T) { u.tile_y[t1][lr0] = acc[1]; u.tile_y[t1][lr1] = acc[3]; }
        __syncthreads();

#pragma unroll 1
        for (int pass = 0; pass < n_passes; ++pass) {
            const int row_t = warp + (pass << 3);
            if (row_t < T) {
                const int ridx = pen_row_offset + row_t;
                const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ((s_pen_hit[0] >> row_t) & 1u))
                                                    ? &pen_table->rows[ridx]
                                                    : nullptr;
                const uint32_t* gm_row = nullptr;
                uint32_t gm_words = 0u;
                topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
                uint32_t nf_local = (nf_bits >> pass) & 1u;
                warp_update_topk64(s_topk[row_t], u.tile_y[row_t], nf_local, m0, half_rows,
                                   vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                                   gm_row, gm_words);
                if (nf_local != 0u) nf_bits |= (1u << pass);
            }
        }
        __syncthreads();
    }

#pragma unroll 1
    for (int pass = 0; pass < n_passes; ++pass) {
        const int row_t = warp + (pass << 3);
        if (row_t < T) {
            int2* dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                    static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            dst[lane] = s_topk[row_t][lane];
            dst[lane + 32] = s_topk[row_t][lane + 32];
            if (nf_half != nullptr && lane == 0 && ((nf_bits >> pass) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_q8_0_bm64_topk64_wide_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 272u;

    extern __shared__ uint8_t s_dyn[];
    float* const s_tile_y = reinterpret_cast<float*>(s_dyn);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn + static_cast<size_t>(T) * 256u);

    __shared__ alignas(16) uint8_t sw[2][BM][272];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ uint32_t s_nf[2];

    if (tid == 0) { s_nf[0] = 0u; s_nf[1] = 0u; }
    topk64_load_pen_bitmap_dyn(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            const size_t coff = static_cast<size_t>(chunk) * 272u;
#pragma unroll 1
            for (int idx = tid; idx < BM * 17; idx += 256) {
                const int lr = (idx * 3856) >> 16;
                const int seg = idx - lr * 17;
                const int row = m0 + lr;
                const bool ok = row < half_rows;
                const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(seg) * 16u;
                const int z = ok ? 16 : 0;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][seg * 16]));
                bm64_cp_async_cg_16_z(smem, src, z);
            }
        };

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

#pragma unroll 1
            for (int grp_base = 0; grp_base < T; grp_base += BN) {
                const int grp_t = min(BN, T - grp_base);
                bm64_load_q81_chunk<BN>(xq, s_x.xq, s_x.dx, grp_base, grp_t, nb32, chunk << 3, tid);
                __syncthreads();

                if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
                    const int gt0 = grp_base + tok_base + 2 * tig;
                    const int gt1 = gt0 + 1;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (chunk > 0) {
                        if (gt0 < T) { acc[0] = s_tile_y[gt0 * BM + lr0]; acc[2] = s_tile_y[gt0 * BM + lr1]; }
                        if (gt1 < T) { acc[1] = s_tile_y[gt1 * BM + lr0]; acc[3] = s_tile_y[gt1 * BM + lr1]; }
                    }
                    bm64_eval_q8_0_brange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                          s_x.xq, s_x.dx, tok_base, 0, 8, g, tig, acc);
                    if (gt0 < T) { s_tile_y[gt0 * BM + lr0] = acc[0]; s_tile_y[gt0 * BM + lr1] = acc[2]; }
                    if (gt1 < T) { s_tile_y[gt1 * BM + lr0] = acc[1]; s_tile_y[gt1 * BM + lr1] = acc[3]; }
                }
                __syncthreads();
            }
        }

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = pen_row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            int2* const dst = sub_cand + (static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts) +
                                          static_cast<size_t>(sub_p)) * static_cast<size_t>(kTopk64MaxK);
            uint32_t nf_local = 0u;
            warp_update_topk64(dst, s_tile_y + row_t * BM, nf_local, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r, &s_pen_bits[row_t * 16], mt,
                               gm_row, gm_words);
            if (nf_local != 0u && lane == 0) {
                atomicOr(&s_nf[row_t >> 5], 1u << (row_t & 31));
            }
        }
        __syncthreads();
    }

    if (nf_half != nullptr) {
        for (int row_t = tid; row_t < T; row_t += 256) {
            if (((s_nf[row_t >> 5] >> (row_t & 31)) & 1u) != 0u) {
                nf_half[static_cast<size_t>(row_t) * static_cast<size_t>(kTopk64NonfiniteBlocks) +
                        static_cast<size_t>(blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
            }
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset;
    (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset; (void) T;
    (void) nb_half; (void) sentinel_id;
#endif
}

// =================================================================================================
// Exact 0-ULP Full-Vocab Logit Materialization Kernels (Q6_K, Q5_K, Q8_0)
// Executes the EXACT same `bm64_eval_*` math in the EXACT same chunk order as `t16` / `wide`
// so `split_head_bm64_materialize_logits` + real `sampler.cu` is bit-for-bit identical (0-ULP).
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
split_head_bm64_materialize_q6k_kernel(const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
                                       float* __restrict__ out_logits, int n_in, int half_rows, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int grp_base = static_cast<int>(blockIdx.y) * BN;
    if (m0 >= half_rows || grp_base >= T) return;
    const int grp_t = min(BN, T - grp_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < half_rows;
    const bool v1 = r1 < half_rows;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(half_rows) * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

    __shared__ alignas(16) uint8_t sw[2][BM][kQ6kSwStride];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 14) {
            const size_t coff = static_cast<size_t>(chunk) * 210u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool row_ok = row < half_rows;
                const uintptr_t raw = w_lo + static_cast<size_t>(row_ok ? row : 0) * rbytes + coff;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + static_cast<size_t>(w_seg) * 16u;
                const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                bm64_cp_async_cg_16_z(smem, src, z);
            }
        }
    };

    const int off0_base = static_cast<int>((w_lo + static_cast<size_t>(v0 ? r0 : 0) * rbytes) & 15u);
    const int off1_base = static_cast<int>((w_lo + static_cast<size_t>(v1 ? r1 : 0) * rbytes) & 15u);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    stage_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        bm64_load_q81_chunk<BN>(xq, s_x.xq, s_x.dx, grp_base, grp_t, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
            const size_t coff = static_cast<size_t>(chunk) * 210u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                if (row < half_rows) {
                    const uintptr_t raw = w_lo + static_cast<size_t>(row) * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + static_cast<size_t>(w_seg) * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                        for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                            sw[cur][lr][static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
            const int c2 = chunk << 1;
            bm64_eval_q6k_nrange(
                &sw[cur][lr0][(off0_base + c2) & 15],
                &sw[cur][lr1][(off1_base + c2) & 15],
                v0, v1, s_x.xq, s_x.dx, tok_base, 0, 2, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = grp_base + tok_base + 2 * tig;
    const int t1 = t0 + 1;
    if (t0 < T) {
        if (v0) out_logits[static_cast<size_t>(t0) * static_cast<size_t>(half_rows) + r0] = acc[0];
        if (v1) out_logits[static_cast<size_t>(t0) * static_cast<size_t>(half_rows) + r1] = acc[2];
    }
    if (t1 < T) {
        if (v0) out_logits[static_cast<size_t>(t1) * static_cast<size_t>(half_rows) + r0] = acc[1];
        if (v1) out_logits[static_cast<size_t>(t1) * static_cast<size_t>(half_rows) + r1] = acc[3];
    }
#else
    (void) weights; (void) xq; (void) out_logits; (void) n_in; (void) half_rows; (void) T;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_bm64_materialize_q5k_kernel(const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
                                       float* __restrict__ out_logits, int n_in, int half_rows, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int grp_base = static_cast<int>(blockIdx.y) * BN;
    if (m0 >= half_rows || grp_base >= T) return;
    const int grp_t = min(BN, T - grp_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < half_rows;
    const bool v1 = r1 < half_rows;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 176u;

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        float dx[BN * 8];
        float xs[BN * 8];
    } s_x;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 11) {
            const size_t coff = static_cast<size_t>(chunk) * 176u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool ok = row < half_rows;
                const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(w_seg) * 16u;
                const int z = ok ? 16 : 0;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                bm64_cp_async_cg_16_z(smem, src, z);
            }
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    stage_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        bm64_load_q81_chunk_xs<BN>(xq, s_x.xq, s_x.dx, s_x.xs, grp_base, grp_t, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
            bm64_eval_q5k_jrange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                 s_x.xq, s_x.dx, s_x.xs, tok_base, 0, 4, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = grp_base + tok_base + 2 * tig;
    const int t1 = t0 + 1;
    if (t0 < T) {
        if (v0) out_logits[static_cast<size_t>(t0) * static_cast<size_t>(half_rows) + r0] = acc[0];
        if (v1) out_logits[static_cast<size_t>(t0) * static_cast<size_t>(half_rows) + r1] = acc[2];
    }
    if (t1 < T) {
        if (v0) out_logits[static_cast<size_t>(t1) * static_cast<size_t>(half_rows) + r0] = acc[1];
        if (v1) out_logits[static_cast<size_t>(t1) * static_cast<size_t>(half_rows) + r1] = acc[3];
    }
#else
    (void) weights; (void) xq; (void) out_logits; (void) n_in; (void) half_rows; (void) T;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_bm64_materialize_q8_0_kernel(const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
                                        float* __restrict__ out_logits, int n_in, int half_rows, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int grp_base = static_cast<int>(blockIdx.y) * BN;
    if (m0 >= half_rows || grp_base >= T) return;
    const int grp_t = min(BN, T - grp_base);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < half_rows;
    const bool v1 = r1 < half_rows;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 272u;

    __shared__ alignas(16) uint8_t sw[2][BM][272];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = static_cast<size_t>(chunk) * 272u;
#pragma unroll 1
        for (int idx = tid; idx < BM * 17; idx += 256) {
            const int lr = (idx * 3856) >> 16;
            const int seg = idx - lr * 17;
            const int row = m0 + lr;
            const bool ok = row < half_rows;
            const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(seg) * 16u;
            const int z = ok ? 16 : 0;
            const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][seg * 16]));
            bm64_cp_async_cg_16_z(smem, src, z);
        }
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    stage_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        bm64_load_q81_chunk<BN>(xq, s_x.xq, s_x.dx, grp_base, grp_t, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
            bm64_eval_q8_0_brange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                  s_x.xq, s_x.dx, tok_base, 0, 8, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = grp_base + tok_base + 2 * tig;
    const int t1 = t0 + 1;
    if (t0 < T) {
        if (v0) out_logits[static_cast<size_t>(t0) * static_cast<size_t>(half_rows) + r0] = acc[0];
        if (v1) out_logits[static_cast<size_t>(t0) * static_cast<size_t>(half_rows) + r1] = acc[2];
    }
    if (t1 < T) {
        if (v0) out_logits[static_cast<size_t>(t1) * static_cast<size_t>(half_rows) + r0] = acc[1];
        if (v1) out_logits[static_cast<size_t>(t1) * static_cast<size_t>(half_rows) + r1] = acc[3];
    }
#else
    (void) weights; (void) xq; (void) out_logits; (void) n_in; (void) half_rows; (void) T;
#endif
}

// L2-resident 8-way Batcher register-only warp merge per (blk, t): collapses P <= 8 sorted 512-row
// sub-lists (stride kTopk64MaxK=64 in sub_cand) into one sorted 4096-row candidate list in
// cand_half[(t * nb_half + blk) * k_stride + r]. Zero 64-iter serial loops, zero SMEM, strict 0.0-ULP.
__global__ void __launch_bounds__(32)
split_head_topk64_submerge_kernel(const int2* __restrict__ sub_cand, int2* __restrict__ cand_half,
                                  int half_rows, int nb_half, int k_stride, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int blk = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int blk_rows = min(kTopk64BlockSpan, half_rows - blk * kTopk64BlockSpan);
    const int n_sub = (blk_rows + kTopk64SubSpan - 1) >> 9;

    const int2* base = sub_cand + static_cast<size_t>(t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts * kTopk64MaxK);
    int2* dst = cand_half + static_cast<size_t>(t * nb_half + blk) * static_cast<size_t>(k_stride);

    int ai0 = sentinel_id, ai1 = sentinel_id;
    float av0 = __int_as_float(0xff800000), av1 = __int_as_float(0xff800000);
    if (n_sub > 0) {
        const int2 e0 = base[lane];
        const int2 e1 = base[lane + 32];
        ai0 = e0.x; av0 = __int_as_float(e0.y);
        ai1 = e1.x; av1 = __int_as_float(e1.y);
    }

#pragma unroll 1
    for (int p = 1; p < n_sub; ++p) {
        const int2* src = base + static_cast<size_t>(p) * static_cast<size_t>(kTopk64MaxK);
        const int2 e0 = src[lane];
        const int2 e1 = src[lane + 32];
        warp_merge_two_sorted_topk64(av0, ai0, av1, ai1,
                                     __int_as_float(e0.y), e0.x,
                                     __int_as_float(e1.y), e1.x, lane);
    }

    if (lane < k_stride) dst[lane] = make_int2(ai0, __float_as_int(av0));
    if (lane + 32 < k_stride) dst[lane + 32] = make_int2(ai1, __float_as_int(av1));
#else
    (void) sub_cand; (void) cand_half; (void) half_rows; (void) nb_half; (void) k_stride; (void) sentinel_id;
#endif
}

// Final 2-half (or single-GPU `cand1==nullptr, nb1==0`) Batcher register-only warp merge per token t
// (nb0 + nb1 <= 64): produces sorted global Top-K (out_ids, out_vals), exact greedy argmax `argmax_out[t]`,
// optional `(p_top1, H_bits)` entropy telemetry, and zero-NaN `all_masked_out[t]` guard
// (`top0_id >= sentinel_id || !isfinite(top0_val)` -> deterministic `argmax=0` fallback).
__global__ void __launch_bounds__(32)
split_head_topk64_merge_final_kernel(const int2* __restrict__ cand0, int nb0,
                                     const int2* __restrict__ cand1, int nb1,
                                     int k_stride, int sentinel_id,
                                     int32_t* __restrict__ out_ids,
                                     float* __restrict__ out_vals,
                                     int32_t* __restrict__ argmax_out,
                                     float* __restrict__ out_entropy_p1 = nullptr,
                                     uint32_t* __restrict__ all_masked_out = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_tot = nb0 + nb1;   // <= 64

    const int2* c0 = cand0 + static_cast<size_t>(t * nb0) * static_cast<size_t>(k_stride);
    const int2* c1 = (cand1 != nullptr && nb1 > 0)
                         ? (cand1 + static_cast<size_t>(t * nb1) * static_cast<size_t>(k_stride))
                         : nullptr;

    const bool need_full_k = (out_ids != nullptr || out_vals != nullptr || out_entropy_p1 != nullptr);
    if (!need_full_k) {
        const int l0 = lane;
        const int l1 = lane + 32;
        int bi = sentinel_id;
        float bv = __int_as_float(0xff800000);
        if (l0 < n_tot) {
            const int2 e = (l0 < nb0) ? c0[static_cast<size_t>(l0) * static_cast<size_t>(k_stride)]
                                      : c1[static_cast<size_t>(l0 - nb0) * static_cast<size_t>(k_stride)];
            bi = e.x; bv = __int_as_float(e.y);
        }
        if (l1 < n_tot) {
            const int2 e = (l1 < nb0) ? c0[static_cast<size_t>(l1) * static_cast<size_t>(k_stride)]
                                      : c1[static_cast<size_t>(l1 - nb0) * static_cast<size_t>(k_stride)];
            const float v1 = __int_as_float(e.y);
            if (topk64_better(v1, e.x, bv, bi)) { bv = v1; bi = e.x; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (topk64_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const bool all_masked = (bi >= sentinel_id) || !isfinite(bv);
            if (argmax_out != nullptr) argmax_out[t] = all_masked ? 0 : bi;
            if (all_masked_out != nullptr) all_masked_out[t] = all_masked ? 1u : 0u;
        }
        return;
    }

    const bool has0 = lane < k_stride;
    const bool has1 = (lane + 32) < k_stride;

    int ai0 = sentinel_id, ai1 = sentinel_id;
    float av0 = __int_as_float(0xff800000), av1 = __int_as_float(0xff800000);
    if (n_tot > 0) {
        const int2* src0 = (0 < nb0) ? c0 : c1;
        if (has0) {
            const int2 e = src0[lane];
            ai0 = e.x; av0 = __int_as_float(e.y);
        }
        if (has1) {
            const int2 e = src0[lane + 32];
            ai1 = e.x; av1 = __int_as_float(e.y);
        }
    }

#pragma unroll 1
    for (int li = 1; li < n_tot; ++li) {
        const int2* src = (li < nb0)
                              ? (c0 + static_cast<size_t>(li) * static_cast<size_t>(k_stride))
                              : (c1 + static_cast<size_t>(li - nb0) * static_cast<size_t>(k_stride));
        const int2 b0_e = src[0];
        const float b0_v = __int_as_float(b0_e.y);
        const int b0_i = b0_e.x;
        const int tail_lane = (k_stride - 1) & 31;
        const float cur_tail_v = __shfl_sync(0xFFFFFFFFu, (k_stride > 32) ? av1 : av0, tail_lane);
        const int cur_tail_i = __shfl_sync(0xFFFFFFFFu, (k_stride > 32) ? ai1 : ai0, tail_lane);
        if (!topk64_better(b0_v, b0_i, cur_tail_v, cur_tail_i)) continue;

        int bi0 = sentinel_id, bi1 = sentinel_id;
        float bv0 = __int_as_float(0xff800000), bv1 = __int_as_float(0xff800000);
        if (has0) {
            const int2 e = src[lane];
            bi0 = e.x; bv0 = __int_as_float(e.y);
        }
        if (has1) {
            const int2 e = src[lane + 32];
            bi1 = e.x; bv1 = __int_as_float(e.y);
        }
        warp_merge_two_sorted_topk64(av0, ai0, av1, ai1, bv0, bi0, bv1, bi1, lane);
    }

    if (lane == 0) {
        const bool all_masked = (ai0 >= sentinel_id) || !isfinite(av0);
        if (argmax_out != nullptr) argmax_out[t] = all_masked ? 0 : ai0;
        if (all_masked_out != nullptr) all_masked_out[t] = all_masked ? 1u : 0u;
    }
    if (out_ids != nullptr) {
        int32_t* dst_i = out_ids + static_cast<size_t>(t) * static_cast<size_t>(k_stride);
        if (has0) dst_i[lane] = ai0;
        if (has1) dst_i[lane + 32] = ai1;
    }
    if (out_vals != nullptr) {
        float* dst_v = out_vals + static_cast<size_t>(t) * static_cast<size_t>(k_stride);
        if (has0) dst_v[lane] = av0;
        if (has1) dst_v[lane + 32] = av1;
    }
    if (out_entropy_p1 != nullptr) {
        __shared__ int32_t s_ids[kTopk64MaxK];
        __shared__ float   s_vals[kTopk64MaxK];
        s_ids[lane] = ai0;
        s_ids[lane + 32] = ai1;
        s_vals[lane] = av0;
        s_vals[lane + 32] = av1;
        __syncwarp();
        strata::agx::compute_top64_warp_entropy_p1_dev(s_vals, s_ids, k_stride, sentinel_id, lane,
                                                       out_entropy_p1 + static_cast<size_t>(t) * 2u);
    }
#else
    (void) cand0; (void) nb0; (void) cand1; (void) nb1; (void) k_stride; (void) sentinel_id;
    (void) out_ids; (void) out_vals; (void) argmax_out; (void) out_entropy_p1; (void) all_masked_out;
#endif
}

// Lightweight GPU Top-64 sampler kernel matching `sampler.cu:478-545` (`sampled_tail_warp`) bit-for-bit:
//   - Uses device `exp`/`logf` (zero host glibc vs CUDA libm drift)
//   - Supports heterogeneous per-row `Topk64SampleRowParams` (solo + multi-slot batch in 1 launch)
//   - Strict zero-NaN `all_masked` guard (never enters softmax when valid==0 or !isfinite(top0_val))
//   - 0 B ptxas reg-spills on sm_86 & sm_89.
__global__ void __launch_bounds__(32)
split_head_topk64_sample_tail_kernel(
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ top_vals,
    const uint32_t* __restrict__ all_masked,
    int k_stride, int sentinel_id, int full_n_vocab,
    const Topk64SampleRowParams* __restrict__ row_params,
    int32_t* __restrict__ out_tokens,
    int32_t fallback_token) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const Topk64SampleRowParams rp = row_params[t];
    if (rp.skip_row != 0u) return;

    __shared__ int32_t s_ids[kTopk64MaxK];
    __shared__ float   s_vals[kTopk64MaxK];
    __shared__ double  ex[kTopk64MaxK];

    const int lim = min(k_stride, kTopk64MaxK);
    const int32_t* ids_row = top_ids + static_cast<size_t>(t) * static_cast<size_t>(k_stride);
    const float* vals_row = top_vals + static_cast<size_t>(t) * static_cast<size_t>(k_stride);
    for (int i = lane; i < lim; i += 32) {
        s_ids[i] = ids_row[i];
        s_vals[i] = vals_row[i];
    }
    __syncwarp();

    int valid = 0;
    if (lane == 0) {
        const bool forced_am = (all_masked != nullptr && all_masked[t] != 0u);
        if (!forced_am) {
            for (int i = 0; i < lim; ++i) {
                const int32_t id = s_ids[i];
                const float v = s_vals[i];
                const uint32_t u = __float_as_uint(v);
                const bool dropped = ((u & 0x7fffffffu) > 0x7f800000u) || (u == 0xff800000u);
                if (id < 0 || id >= sentinel_id || dropped) break;
                ++valid;
            }
            if (valid > 0 && !isfinite(s_vals[0])) valid = 0;
        }
    }
    valid = __shfl_sync(0xFFFFFFFFu, valid, 0);

    if (valid == 0) {
        if (lane == 0) out_tokens[t] = fallback_token;
        return;
    }
    if (rp.greedy != 0u || !(rp.temperature > 0.0f)) {
        if (lane == 0) out_tokens[t] = s_ids[0];
        return;
    }

    int k_req = (rp.top_k > 0 && rp.top_k < kTopk64MaxK) ? rp.top_k : kTopk64MaxK;
    if (k_req > full_n_vocab) k_req = full_n_vocab;
    const int k = min(k_req, valid);
    const float inv_t = 1.0f / rp.temperature;

    int n_keep = k;
    float mx = s_vals[0];
    for (int i = 1; i < k; ++i) mx = fmaxf(mx, s_vals[i]);

    if (rp.top_p < 1.0f) {
        for (int i = lane; i < k; i += 32) ex[i] = exp(static_cast<double>(s_vals[i]) - static_cast<double>(mx));
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) {
            for (int i = 0; i < k; ++i) sum += ex[i];
        }
        sum = __shfl_sync(0xFFFFFFFFu, sum, 0);
        __syncwarp();
        for (int i = lane; i < k; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = k;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i];
                if (cum >= static_cast<double>(rp.top_p)) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(0xFFFFFFFFu, cut, 0);
        if (cut < rp.min_keep) cut = (rp.min_keep < k) ? rp.min_keep : k;
        n_keep = cut;
        __syncwarp();
    }

    if (rp.min_p > 0.0f) {
        const float thresh = s_vals[0] + logf(rp.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (s_vals[i] < thresh) { n_keep = i; break; }
        }
    }

    float smx = s_vals[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, s_vals[i] * inv_t);
    for (int i = lane; i < n_keep; i += 32) {
        ex[i] = exp(static_cast<double>(s_vals[i] * inv_t) - static_cast<double>(smx));
    }
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) {
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    }
    sum = __shfl_sync(0xFFFFFFFFu, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
    __syncwarp();

    if (lane == 0) {
        if (!(sum > 0.0) || !isfinite(sum)) {
            out_tokens[t] = s_ids[0];
            return;
        }
        const int pi = (n_keep > 0) ? (n_keep - 1) : 0;
        int32_t pick = s_ids[pi];
        if (rp.gumbel != 0u) {
            double best = -1.0;
            for (int i = 0; i < n_keep; ++i) {
                const double r = ex[i] / bm64_gumbel_exp(rp.seed, rp.counter, static_cast<uint32_t>(s_ids[i]));
                if (r > best) { best = r; pick = s_ids[i]; }
            }
        } else {
            const float u = bm64_philox_uniform(rp.seed, rp.counter);
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (static_cast<double>(u) < cum) { pick = s_ids[i]; break; }
            }
        }
        out_tokens[t] = pick;
    }
#else
    (void) top_ids; (void) top_vals; (void) all_masked; (void) k_stride; (void) sentinel_id;
    (void) full_n_vocab; (void) row_params; (void) out_tokens; (void) fallback_token;
#endif
}

// =================================================================================================
// Multi-Shard (2/3/4-Way) Vocab-Sharded LM-Head Kernels:
//   - Mode A (`kFlashSample_16B`): Q6_K/Q5_K/Q8_0 BM=64 in-register Greedy / Zero-FP64 Gumbel-Max ->
//     local nb*8->1 warp reduction -> 16 B/row BAR1-P2P push -> coherent M<=4 master merge
//   - Mode B (`kTopk64_576B`): local nb<=64->1 Batcher pre-merge (576 B/row) -> BAR1-P2P push ->
//     coherent M<=4 Batcher 4-way master merge (zero `ld.global.nc` on peer-written RX buffers)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
split_head_q6k_bm64_flash16_t16_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    TpHeadFlashPacket16B* __restrict__ sub_pkt,
    const Topk64FlashRowParams* __restrict__ flash_params, int row_offset,
    const Topk64PenaltyTable* __restrict__ pen_table,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const uint32_t rbytes_u32 = static_cast<uint32_t>(chunks) * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(half_rows) * static_cast<size_t>(rbytes_u32);
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[2][BM][kQ6kSwStride];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * kXqRowStride];
            __half dx[BN * 8];
        } x;
        float tile_y[BN][BM];
    } u;
    __shared__ uint32_t s_pen_bits[BN * 16];
    __shared__ uint32_t s_pen_hit[2];
    __shared__ TpHeadFlashPacket16B s_best[BN];
    if (tid < T) {
        s_best[tid].max_val = __int_as_float(0xff800000);
        s_best[tid].global_id = sentinel_id;
        s_best[tid].nf_flag = 0u;
        s_best[tid]._pad = 0u;
    }
    topk64_load_pen_bitmap_dyn(pen_table, row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const int n_passes = (T + 7) >> 3;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const uint32_t coff = static_cast<uint32_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(row_ok ? row : 0) * rbytes_u32 + coff);
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + static_cast<uintptr_t>(static_cast<uint32_t>(w_seg) * 16u);
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        const int off0_base = static_cast<int>((w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(v0 ? r0 : 0) * rbytes_u32)) & 15u);
        const int off1_base = static_cast<int>((w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(v1 ? r1 : 0) * rbytes_u32)) & 15u);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            bm64_load_q81_chunk<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const uint32_t coff = static_cast<uint32_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(row) * rbytes_u32 + coff);
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + static_cast<uintptr_t>(static_cast<uint32_t>(w_seg) * 16u);
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < half_rows) && (tok_base < T)) {
                const int c2 = chunk << 1;
                bm64_eval_q6k_nrange(
                    &sw[cur][lr0][(off0_base + c2) & 15],
                    &sw[cur][lr1][(off1_base + c2) & 15],
                    v0, v1, u.x.xq, u.x.dx, tok_base, 0, 2, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig, t1 = t0 + 1;
        if (t0 < T) { u.tile_y[t0][lr0] = acc[0]; u.tile_y[t0][lr1] = acc[2]; }
        if (t1 < T) { u.tile_y[t1][lr0] = acc[1]; u.tile_y[t1][lr1] = acc[3]; }
        __syncthreads();

#pragma unroll 1
        for (int pass = 0; pass < n_passes; ++pass) {
            const int row_t = warp + (pass << 3);
            if (row_t < T) {
                const int ridx = row_offset + row_t;
                const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ((s_pen_hit[0] >> row_t) & 1u))
                                                    ? &pen_table->rows[ridx]
                                                    : nullptr;
                const uint32_t* gm_row = nullptr;
                uint32_t gm_words = 0u;
                topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
                const Topk64FlashRowParams* frp = (flash_params != nullptr) ? &flash_params[ridx] : nullptr;
                float bv = (lane == 0) ? s_best[row_t].max_val : 0.0f;
                int bi = (lane == 0) ? s_best[row_t].global_id : sentinel_id;
                uint32_t nf_local = (lane == 0) ? s_best[row_t].nf_flag : 0u;
                warp_update_flash16(bv, bi, nf_local, u.tile_y[row_t],
                                    m0, half_rows, vocab_offset, sentinel_id, lane,
                                    pen_r, &s_pen_bits[row_t * 16], mt, gm_row, gm_words, frp);
                if (lane == 0) {
                    s_best[row_t].max_val = bv;
                    s_best[row_t].global_id = bi;
                    s_best[row_t].nf_flag = nf_local;
                }
            }
        }
        __syncthreads();
    }

    if (tid < T) {
        sub_pkt[(static_cast<size_t>(tid * nb_half + blk) * static_cast<size_t>(kTopk64SubParts)) +
                static_cast<size_t>(sub_p)] = s_best[tid];
    }
#else
    (void) weights; (void) xq; (void) sub_pkt; (void) flash_params; (void) row_offset;
    (void) pen_table; (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset;
    (void) T; (void) nb_half; (void) sentinel_id;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_q6k_bm64_flash16_wide_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    TpHeadFlashPacket16B* __restrict__ sub_pkt,
    const Topk64FlashRowParams* __restrict__ flash_params, int row_offset,
    const Topk64PenaltyTable* __restrict__ pen_table,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const uint32_t rbytes_u32 = static_cast<uint32_t>(chunks) * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(half_rows) * static_cast<size_t>(rbytes_u32);
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    extern __shared__ uint8_t s_dyn[];
    float* const s_tile_y = reinterpret_cast<float*>(s_dyn);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn + static_cast<size_t>(T) * 256u);

    __shared__ alignas(16) uint8_t sw[2][BM][kQ6kSwStride];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ TpHeadFlashPacket16B s_best[kTopk64MaxT];

    for (int r = tid; r < T; r += 256) {
        s_best[r].max_val = __int_as_float(0xff800000);
        s_best[r].global_id = sentinel_id;
        s_best[r].nf_flag = 0u;
        s_best[r]._pad = 0u;
    }
    topk64_load_pen_bitmap_dyn(pen_table, row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const uint32_t coff = static_cast<uint32_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(row_ok ? row : 0) * rbytes_u32 + coff);
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + static_cast<uintptr_t>(static_cast<uint32_t>(w_seg) * 16u);
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        const int off0_base = static_cast<int>((w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(v0 ? r0 : 0) * rbytes_u32)) & 15u);
        const int off1_base = static_cast<int>((w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(v1 ? r1 : 0) * rbytes_u32)) & 15u);

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const uint32_t coff = static_cast<uint32_t>(chunk) * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + static_cast<uintptr_t>(static_cast<uint32_t>(row) * rbytes_u32 + coff);
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + static_cast<uintptr_t>(static_cast<uint32_t>(w_seg) * 16u);
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int c2 = chunk << 1;
            const uint8_t* const blk0 = &sw[cur][lr0][(off0_base + c2) & 15];
            const uint8_t* const blk1 = &sw[cur][lr1][(off1_base + c2) & 15];

#pragma unroll 1
            for (int grp_base = 0; grp_base < T; grp_base += BN) {
                const int grp_t = min(BN, T - grp_base);
                bm64_load_q81_chunk<BN>(xq, s_x.xq, s_x.dx, grp_base, grp_t, nb32, chunk << 3, tid);
                __syncthreads();

                if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
                    const int gt0 = grp_base + tok_base + 2 * tig;
                    const int gt1 = gt0 + 1;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (chunk > 0) {
                        if (gt0 < T) { acc[0] = s_tile_y[gt0 * BM + lr0]; acc[2] = s_tile_y[gt0 * BM + lr1]; }
                        if (gt1 < T) { acc[1] = s_tile_y[gt1 * BM + lr0]; acc[3] = s_tile_y[gt1 * BM + lr1]; }
                    }
                    bm64_eval_q6k_nrange(blk0, blk1, v0, v1, s_x.xq, s_x.dx, tok_base, 0, 2, g, tig, acc);
                    if (gt0 < T) { s_tile_y[gt0 * BM + lr0] = acc[0]; s_tile_y[gt0 * BM + lr1] = acc[2]; }
                    if (gt1 < T) { s_tile_y[gt1 * BM + lr0] = acc[1]; s_tile_y[gt1 * BM + lr1] = acc[3]; }
                }
                __syncthreads();
            }
        }

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            const Topk64FlashRowParams* frp = (flash_params != nullptr) ? &flash_params[ridx] : nullptr;
            float bv = (lane == 0) ? s_best[row_t].max_val : 0.0f;
            int bi = (lane == 0) ? s_best[row_t].global_id : sentinel_id;
            uint32_t nf_local = (lane == 0) ? s_best[row_t].nf_flag : 0u;
            warp_update_flash16(bv, bi, nf_local, s_tile_y + row_t * BM,
                                m0, half_rows, vocab_offset, sentinel_id, lane,
                                pen_r, &s_pen_bits[row_t * 16], mt, gm_row, gm_words, frp);
            if (lane == 0) {
                s_best[row_t].max_val = bv;
                s_best[row_t].global_id = bi;
                s_best[row_t].nf_flag = nf_local;
            }
        }
        __syncthreads();
    }

    for (int row_t = tid; row_t < T; row_t += 256) {
        sub_pkt[(static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts)) +
                static_cast<size_t>(sub_p)] = s_best[row_t];
    }
#else
    (void) weights; (void) xq; (void) sub_pkt; (void) flash_params; (void) row_offset;
    (void) pen_table; (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset;
    (void) T; (void) nb_half; (void) sentinel_id;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_q5k_bm64_flash16_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    TpHeadFlashPacket16B* __restrict__ sub_pkt,
    const Topk64FlashRowParams* __restrict__ flash_params, int row_offset,
    const Topk64PenaltyTable* __restrict__ pen_table,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 176u;

    extern __shared__ uint8_t s_dyn[];
    float* const s_tile_y = reinterpret_cast<float*>(s_dyn);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn + static_cast<size_t>(T) * 256u);

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        float dx[BN * 8];
        float xs[BN * 8];
    } s_x;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ TpHeadFlashPacket16B s_best[kTopk64MaxT];

    for (int r = tid; r < T; r += 256) {
        s_best[r].max_val = __int_as_float(0xff800000);
        s_best[r].global_id = sentinel_id;
        s_best[r].nf_flag = 0u;
        s_best[r]._pad = 0u;
    }
    topk64_load_pen_bitmap_dyn(pen_table, row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;
        const int r0 = m0 + lr0, r1 = m0 + lr1;
        const bool v0 = r0 < half_rows, v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 11) {
                const size_t coff = static_cast<size_t>(chunk) * 176u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool ok = row < half_rows;
                    const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(w_seg) * 16u;
                    const int z = ok ? 16 : 0;
                    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                    bm64_cp_async_cg_16_z(smem, src, z);
                }
            }
        };

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
#pragma unroll 1
            for (int grp_base = 0; grp_base < T; grp_base += BN) {
                const int grp_t = min(BN, T - grp_base);
                bm64_load_q81_chunk_xs<BN>(xq, s_x.xq, s_x.dx, s_x.xs, grp_base, grp_t, nb32, chunk << 3, tid);
                __syncthreads();
                if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
                    const int gt0 = grp_base + tok_base + 2 * tig, gt1 = gt0 + 1;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (chunk > 0) {
                        if (gt0 < T) { acc[0] = s_tile_y[gt0 * BM + lr0]; acc[2] = s_tile_y[gt0 * BM + lr1]; }
                        if (gt1 < T) { acc[1] = s_tile_y[gt1 * BM + lr0]; acc[3] = s_tile_y[gt1 * BM + lr1]; }
                    }
                    bm64_eval_q5k_jrange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                         s_x.xq, s_x.dx, s_x.xs, tok_base, 0, 4, g, tig, acc);
                    if (gt0 < T) { s_tile_y[gt0 * BM + lr0] = acc[0]; s_tile_y[gt0 * BM + lr1] = acc[2]; }
                    if (gt1 < T) { s_tile_y[gt1 * BM + lr0] = acc[1]; s_tile_y[gt1 * BM + lr1] = acc[3]; }
                }
                __syncthreads();
            }
        }

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            const Topk64FlashRowParams* frp = (flash_params != nullptr) ? &flash_params[ridx] : nullptr;
            float bv = (lane == 0) ? s_best[row_t].max_val : 0.0f;
            int bi = (lane == 0) ? s_best[row_t].global_id : sentinel_id;
            uint32_t nf_local = (lane == 0) ? s_best[row_t].nf_flag : 0u;
            warp_update_flash16(bv, bi, nf_local, s_tile_y + row_t * BM,
                                m0, half_rows, vocab_offset, sentinel_id, lane,
                                pen_r, &s_pen_bits[row_t * 16], mt, gm_row, gm_words, frp);
            if (lane == 0) {
                s_best[row_t].max_val = bv;
                s_best[row_t].global_id = bi;
                s_best[row_t].nf_flag = nf_local;
            }
        }
        __syncthreads();
    }

    for (int row_t = tid; row_t < T; row_t += 256) {
        sub_pkt[(static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts)) +
                static_cast<size_t>(sub_p)] = s_best[row_t];
    }
#else
    (void) weights; (void) xq; (void) sub_pkt; (void) flash_params; (void) row_offset;
    (void) pen_table; (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset;
    (void) T; (void) nb_half; (void) sentinel_id;
#endif
}

__global__ void __launch_bounds__(256, 2)
split_head_q8_0_bm64_flash16_kernel(
    const uint8_t* __restrict__ weights, const Bm64Q81Block* __restrict__ xq,
    TpHeadFlashPacket16B* __restrict__ sub_pkt,
    const Topk64FlashRowParams* __restrict__ flash_params, int row_offset,
    const Topk64PenaltyTable* __restrict__ pen_table,
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int n_in, int half_rows, int vocab_offset, int T, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;
    const int tw = warp & 1;
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 272u;

    extern __shared__ uint8_t s_dyn[];
    float* const s_tile_y = reinterpret_cast<float*>(s_dyn);
    uint32_t* const s_pen_bits = reinterpret_cast<uint32_t*>(s_dyn + static_cast<size_t>(T) * 256u);

    __shared__ alignas(16) uint8_t sw[2][BM][272];
    __shared__ struct {
        alignas(16) int8_t xq[BN * kXqRowStride];
        __half dx[BN * 8];
    } s_x;
    __shared__ uint32_t s_pen_hit[2];
    __shared__ TpHeadFlashPacket16B s_best[kTopk64MaxT];

    for (int r = tid; r < T; r += 256) {
        s_best[r].max_val = __int_as_float(0xff800000);
        s_best[r].global_id = sentinel_id;
        s_best[r].nf_flag = 0u;
        s_best[r]._pad = 0u;
    }
    topk64_load_pen_bitmap_dyn(pen_table, row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit);

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;
        const int r0 = m0 + lr0, r1 = m0 + lr1;
        const bool v0 = r0 < half_rows, v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            const size_t coff = static_cast<size_t>(chunk) * 272u;
#pragma unroll 1
            for (int idx = tid; idx < BM * 17; idx += 256) {
                const int lr = (idx * 3856) >> 16;
                const int seg = idx - lr * 17;
                const int row = m0 + lr;
                const bool ok = row < half_rows;
                const uint8_t* src = weights + static_cast<size_t>(ok ? row : 0) * rbytes + coff + static_cast<size_t>(seg) * 16u;
                const int z = ok ? 16 : 0;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][seg * 16]));
                bm64_cp_async_cg_16_z(smem, src, z);
            }
        };

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
#pragma unroll 1
            for (int grp_base = 0; grp_base < T; grp_base += BN) {
                const int grp_t = min(BN, T - grp_base);
                bm64_load_q81_chunk<BN>(xq, s_x.xq, s_x.dx, grp_base, grp_t, nb32, chunk << 3, tid);
                __syncthreads();
                if ((m0 + mw * 16 < half_rows) && (tok_base < grp_t)) {
                    const int gt0 = grp_base + tok_base + 2 * tig, gt1 = gt0 + 1;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (chunk > 0) {
                        if (gt0 < T) { acc[0] = s_tile_y[gt0 * BM + lr0]; acc[2] = s_tile_y[gt0 * BM + lr1]; }
                        if (gt1 < T) { acc[1] = s_tile_y[gt1 * BM + lr0]; acc[3] = s_tile_y[gt1 * BM + lr1]; }
                    }
                    bm64_eval_q8_0_brange(sw[cur][lr0], sw[cur][lr1], v0, v1,
                                          s_x.xq, s_x.dx, tok_base, 0, 8, g, tig, acc);
                    if (gt0 < T) { s_tile_y[gt0 * BM + lr0] = acc[0]; s_tile_y[gt0 * BM + lr1] = acc[2]; }
                    if (gt1 < T) { s_tile_y[gt1 * BM + lr0] = acc[1]; s_tile_y[gt1 * BM + lr1] = acc[3]; }
                }
                __syncthreads();
            }
        }

#pragma unroll 1
        for (int row_t = warp; row_t < T; row_t += 8) {
            const int ridx = row_offset + row_t;
            const bool pen_hit = (pen_table != nullptr) && (((s_pen_hit[row_t >> 5] >> (row_t & 31)) & 1u) != 0u);
            const Topk64PenaltyRow* pen_r = pen_hit ? &pen_table->rows[ridx] : nullptr;
            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            topk64_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            const Topk64FlashRowParams* frp = (flash_params != nullptr) ? &flash_params[ridx] : nullptr;
            float bv = (lane == 0) ? s_best[row_t].max_val : 0.0f;
            int bi = (lane == 0) ? s_best[row_t].global_id : sentinel_id;
            uint32_t nf_local = (lane == 0) ? s_best[row_t].nf_flag : 0u;
            warp_update_flash16(bv, bi, nf_local, s_tile_y + row_t * BM,
                                m0, half_rows, vocab_offset, sentinel_id, lane,
                                pen_r, &s_pen_bits[row_t * 16], mt, gm_row, gm_words, frp);
            if (lane == 0) {
                s_best[row_t].max_val = bv;
                s_best[row_t].global_id = bi;
                s_best[row_t].nf_flag = nf_local;
            }
        }
        __syncthreads();
    }

    for (int row_t = tid; row_t < T; row_t += 256) {
        sub_pkt[(static_cast<size_t>(row_t * nb_half + blk) * static_cast<size_t>(kTopk64SubParts)) +
                static_cast<size_t>(sub_p)] = s_best[row_t];
    }
#else
    (void) weights; (void) xq; (void) sub_pkt; (void) flash_params; (void) row_offset;
    (void) pen_table; (void) grammar_table; (void) n_in; (void) half_rows; (void) vocab_offset;
    (void) T; (void) nb_half; (void) sentinel_id;
#endif
}

// Local shard reduction of `[T, nb_half, 8]` Flash16 sub-packets -> `[T]` 16 B/row packet.
__global__ void __launch_bounds__(32)
split_head_tp_flash16_reduce_local_kernel(
    const TpHeadFlashPacket16B* __restrict__ sub_pkt,
    int half_rows, int nb_half, int sentinel_id,
    TpHeadFlashPacket16B* __restrict__ out_pkt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_subs_total = nb_half * kTopk64SubParts;
    const TpHeadFlashPacket16B* base = sub_pkt + static_cast<size_t>(t) * static_cast<size_t>(n_subs_total);

    float bv = __int_as_float(0xff800000);
    int bi = sentinel_id;
    uint32_t nf = 0u;
#pragma unroll 1
    for (int idx = lane; idx < n_subs_total; idx += 32) {
        const int blk = idx >> 3;
        const int sub_p = idx & 7;
        const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
        if (sub_start >= half_rows) continue;
        const TpHeadFlashPacket16B p = base[idx];
        nf |= p.nf_flag;
        if (topk64_better(p.max_val, p.global_id, bv, bi)) {
            bv = p.max_val;
            bi = p.global_id;
        }
    }
    const uint32_t any_nf = __any_sync(0xFFFFFFFFu, nf != 0u) ? 1u : 0u;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (topk64_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        TpHeadFlashPacket16B res{};
        res.max_val = bv;
        res.global_id = bi;
        res.nf_flag = any_nf;
        res._pad = 0u;
        out_pkt[t] = res;
    }
#else
    (void) sub_pkt; (void) half_rows; (void) nb_half; (void) sentinel_id; (void) out_pkt;
#endif
}

// Local shard Batcher register-only pre-merge (`nb_shard <= 64 -> 1`) packing sorted Top-64 + nf[16]
// into contiguous 576 B/row `TpHeadTopk64Packet576B` for BAR1-P2P push / master 4-way merge.
__global__ void __launch_bounds__(32)
split_head_tp_local_premerge_topk64_kernel(
    const int2* __restrict__ cand_shard, const uint32_t* __restrict__ nf_shard,
    int nb_shard, int sentinel_id,
    TpHeadTopk64Packet576B* __restrict__ out_pkt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int2* base = cand_shard + static_cast<size_t>(t * nb_shard) * static_cast<size_t>(kTopk64MaxK);

    int ai0 = sentinel_id, ai1 = sentinel_id;
    float av0 = __int_as_float(0xff800000), av1 = __int_as_float(0xff800000);
    if (nb_shard > 0) {
        const int2 e0 = base[lane];
        const int2 e1 = base[lane + 32];
        ai0 = e0.x; av0 = __int_as_float(e0.y);
        ai1 = e1.x; av1 = __int_as_float(e1.y);
    }

#pragma unroll 1
    for (int b = 1; b < nb_shard; ++b) {
        const int2* src = base + static_cast<size_t>(b) * static_cast<size_t>(kTopk64MaxK);
        const int2 b0_e = src[0];
        const float cur_tail_v = __shfl_sync(0xFFFFFFFFu, av1, 31);
        const int cur_tail_i = __shfl_sync(0xFFFFFFFFu, ai1, 31);
        if (!topk64_better(__int_as_float(b0_e.y), b0_e.x, cur_tail_v, cur_tail_i)) continue;
        const int2 e0 = src[lane];
        const int2 e1 = src[lane + 32];
        warp_merge_two_sorted_topk64(av0, ai0, av1, ai1,
                                     __int_as_float(e0.y), e0.x,
                                     __int_as_float(e1.y), e1.x, lane);
    }

    int2* dst_c = reinterpret_cast<int2*>(out_pkt[t].cand_xy);
    dst_c[lane] = make_int2(ai0, __float_as_int(av0));
    dst_c[lane + 32] = make_int2(ai1, __float_as_int(av1));
    if (lane < kTopk64NonfiniteBlocks) {
        out_pkt[t].nf[lane] = (nf_shard != nullptr)
                                  ? nf_shard[static_cast<size_t>(t) * static_cast<size_t>(kTopk64NonfiniteBlocks) + lane]
                                  : 0u;
    }
#else
    (void) cand_shard; (void) nf_shard; (void) nb_shard; (void) sentinel_id; (void) out_pkt;
#endif
}

// Posted streaming 128-bit BAR1-P2P push of `[T]` 16 B/row Flash16 packets + system-scope fence.
__global__ void __launch_bounds__(64)
split_head_tp_push_flash16_bar1_kernel(
    const TpHeadFlashPacket16B* src_local, TpHeadFlashPacket16B* dst_peer_rx, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(threadIdx.x);
    if (t < T) {
        const uint4 v = *reinterpret_cast<const uint4*>(src_local + t);
        bm64_st_cs_u4(dst_peer_rx + t, v);
        __threadfence_system();
    }
#else
    (void) src_local; (void) dst_peer_rx; (void) T;
#endif
}

// Posted streaming 128-bit BAR1-P2P push of `[T]` 576 B/row Top-64 packets + system-scope fence (<=4 CTAs).
__global__ void __launch_bounds__(128)
split_head_tp_push_topk64_576_bar1_kernel(
    const TpHeadTopk64Packet576B* src_local, TpHeadTopk64Packet576B* dst_peer_rx, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int n_u4 = T * 36;  // 576 / 16 = 36 uint4 per row
    const uint4* src4 = reinterpret_cast<const uint4*>(src_local);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_peer_rx);
    bool wrote = false;
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < n_u4;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        bm64_st_cs_u4(dst4 + i, src4[i]);
        wrote = true;
    }
    if (wrote) __threadfence_system();
#else
    (void) src_local; (void) dst_peer_rx; (void) T;
#endif
}

// Master 2/3/4-way coherent merge of 16 B/row Flash16 packets (ZERO `.nc` / `LDG.E.CONSTANT` on peer RX).
__global__ void __launch_bounds__(32)
split_head_tp_merge_flash16_kernel(
    const TpHeadFlashPacket16B* pkt0, const TpHeadFlashPacket16B* pkt1,
    const TpHeadFlashPacket16B* pkt2, const TpHeadFlashPacket16B* pkt3,
    int n_shards, int sentinel_id,
    int32_t* __restrict__ argmax_out, uint32_t* __restrict__ nf_out,
    uint32_t* __restrict__ all_masked_out, int32_t fallback_token) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    float lv = __int_as_float(0xff800000);
    int li = sentinel_id;
    uint32_t nf = 0u;
    if (lane < n_shards) {
        const TpHeadFlashPacket16B* p =
            (lane == 0) ? pkt0 : ((lane == 1) ? pkt1 : ((lane == 2) ? pkt2 : pkt3));
        if (p != nullptr) {
            const uint4 raw = bm64_ld_cv_u4(p + t);
            lv = __uint_as_float(raw.x);
            if (lv == 0.0f) lv = 0.0f;
            li = static_cast<int>(raw.y);
            nf = raw.z;
        }
    }
    const uint32_t any_nf = __any_sync(0xFFFFFFFFu, nf != 0u) ? 1u : 0u;
    // Exact 2-shuffle merge across lanes 0..3 (M <= 4).
#pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
        if (topk64_better(ov, oi, lv, li)) { lv = ov; li = oi; }
    }
    if (lane == 0) {
        const bool all_masked = (li >= sentinel_id) || !isfinite(lv);
        if (argmax_out != nullptr) argmax_out[t] = all_masked ? fallback_token : li;
        if (all_masked_out != nullptr) all_masked_out[t] = all_masked ? 1u : 0u;
    }
    if (nf_out != nullptr && lane < kTopk64NonfiniteBlocks) {
        nf_out[static_cast<size_t>(t) * static_cast<size_t>(kTopk64NonfiniteBlocks) + lane] =
            (lane == 0) ? any_nf : 0u;
    }
#else
    (void) pkt0; (void) pkt1; (void) pkt2; (void) pkt3; (void) n_shards; (void) sentinel_id;
    (void) argmax_out; (void) nf_out; (void) all_masked_out; (void) fallback_token;
#endif
}

// Master 2/3/4-way coherent Batcher register-only warp bitonic merge of 576 B/row Top-64 packets
// (ZERO `.nc` / `LDG.E.CONSTANT` on peer RX buffers; 18 warp shuffles for M=4, exact 0.0-ULP).
__global__ void __launch_bounds__(32)
split_head_tp_merge_topk64_4way_kernel(
    const TpHeadTopk64Packet576B* pkt0, const TpHeadTopk64Packet576B* pkt1,
    const TpHeadTopk64Packet576B* pkt2, const TpHeadTopk64Packet576B* pkt3,
    int n_shards, int k_stride, int sentinel_id,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
    int32_t* __restrict__ argmax_out, uint32_t* __restrict__ nf_out,
    float* __restrict__ out_entropy_p1, uint32_t* __restrict__ all_masked_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    auto load_shard = [&](const TpHeadTopk64Packet576B* p, float& v0, int& i0, float& v1, int& i1) {
        if (p == nullptr) {
            i0 = sentinel_id; v0 = __int_as_float(0xff800000);
            i1 = sentinel_id; v1 = __int_as_float(0xff800000);
            return;
        }
        const int2* src = reinterpret_cast<const int2*>(p[t].cand_xy);
        const int2 e0 = bm64_ld_cv_i2(src + lane);
        const int2 e1 = bm64_ld_cv_i2(src + lane + 32);
        i0 = e0.x; v0 = __int_as_float(e0.y); if (v0 == 0.0f) v0 = 0.0f;
        i1 = e1.x; v1 = __int_as_float(e1.y); if (v1 == 0.0f) v1 = 0.0f;
    };

    float av0, av1, bv0, bv1;
    int ai0, ai1, bi0, bi1;
    load_shard(pkt0, av0, ai0, av1, ai1);
    if (n_shards >= 2) {
        load_shard(pkt1, bv0, bi0, bv1, bi1);
        warp_merge_two_sorted_topk64(av0, ai0, av1, ai1, bv0, bi0, bv1, bi1, lane);
    }
    if (n_shards == 3) {
        load_shard(pkt2, bv0, bi0, bv1, bi1);
        warp_merge_two_sorted_topk64(av0, ai0, av1, ai1, bv0, bi0, bv1, bi1, lane);
    } else if (n_shards >= 4) {
        float cv0, cv1, dv0, dv1;
        int ci0, ci1, di0, di1;
        load_shard(pkt2, cv0, ci0, cv1, ci1);
        load_shard(pkt3, dv0, di0, dv1, di1);
        warp_merge_two_sorted_topk64(cv0, ci0, cv1, ci1, dv0, di0, dv1, di1, lane);
        warp_merge_two_sorted_topk64(av0, ai0, av1, ai1, cv0, ci0, cv1, ci1, lane);
    }

    if (lane == 0) {
        const bool all_masked = (ai0 >= sentinel_id) || !isfinite(av0);
        if (argmax_out != nullptr) argmax_out[t] = all_masked ? 0 : ai0;
        if (all_masked_out != nullptr) all_masked_out[t] = all_masked ? 1u : 0u;
    }
    const bool has0 = lane < k_stride;
    const bool has1 = (lane + 32) < k_stride;
    if (out_ids != nullptr) {
        int32_t* dst_i = out_ids + static_cast<size_t>(t) * static_cast<size_t>(k_stride);
        if (has0) dst_i[lane] = ai0;
        if (has1) dst_i[lane + 32] = ai1;
    }
    if (out_vals != nullptr) {
        float* dst_v = out_vals + static_cast<size_t>(t) * static_cast<size_t>(k_stride);
        if (has0) dst_v[lane] = av0;
        if (has1) dst_v[lane + 32] = av1;
    }
    if (nf_out != nullptr && lane < kTopk64NonfiniteBlocks) {
        uint32_t nf = (pkt0 != nullptr) ? bm64_ld_cv_u32(&pkt0[t].nf[lane]) : 0u;
        if (n_shards >= 2 && pkt1 != nullptr) nf |= bm64_ld_cv_u32(&pkt1[t].nf[lane]);
        if (n_shards >= 3 && pkt2 != nullptr) nf |= bm64_ld_cv_u32(&pkt2[t].nf[lane]);
        if (n_shards >= 4 && pkt3 != nullptr) nf |= bm64_ld_cv_u32(&pkt3[t].nf[lane]);
        nf_out[static_cast<size_t>(t) * static_cast<size_t>(kTopk64NonfiniteBlocks) + lane] = nf;
    }
    if (out_entropy_p1 != nullptr) {
        __shared__ int32_t s_ids[kTopk64MaxK];
        __shared__ float   s_vals[kTopk64MaxK];
        s_ids[lane] = ai0;
        s_ids[lane + 32] = ai1;
        s_vals[lane] = av0;
        s_vals[lane + 32] = av1;
        __syncwarp();
        strata::agx::compute_top64_warp_entropy_p1_dev(s_vals, s_ids, k_stride, sentinel_id, lane,
                                                       out_entropy_p1 + static_cast<size_t>(t) * 2u);
    }
#else
    (void) pkt0; (void) pkt1; (void) pkt2; (void) pkt3; (void) n_shards; (void) k_stride; (void) sentinel_id;
    (void) out_ids; (void) out_vals; (void) argmax_out; (void) nf_out; (void) out_entropy_p1; (void) all_masked_out;
#endif
}

struct Topk64SubScratch {
    std::mutex mu;
    std::atomic<int2*> buf{nullptr};
};

Topk64SubScratch g_bm64_sub_scratch[64];
constexpr size_t kTopk64ScratchElems =
    static_cast<size_t>(kTopk64MaxT) * static_cast<size_t>(kTopk64MaxBlocks) *
    static_cast<size_t>(kTopk64SubParts) * static_cast<size_t>(kTopk64MaxK);

bool stream_is_capturing(cudaStream_t s) noexcept {
    if (s == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

bool bm64_type_ok(int t) noexcept {
    return t == kTypeQ6_K || t == kTypeQ5_K || t == kTypeQ8_0;
}

bool bm64_attrs_ok(int dev) noexcept {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        ScopedCaptureRelaxed capture_guard;
        cudaFuncAttributes fa[24]{};
        const bool ok =
            cudaFuncGetAttributes(&fa[0], split_head_q6k_bm64_topk64_t16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[1], split_head_q6k_bm64_topk64_t32_reg_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[2], split_head_q6k_bm64_topk64_wide_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[3], split_head_q5k_bm64_topk64_t16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[4], split_head_q5k_bm64_topk64_wide_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[5], split_head_q8_0_bm64_topk64_t16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[6], split_head_q8_0_bm64_topk64_wide_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[7], split_head_bm64_materialize_q6k_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[8], split_head_bm64_materialize_q5k_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[9], split_head_bm64_materialize_q8_0_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[10], split_head_topk64_submerge_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[11], split_head_topk64_merge_final_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[12], split_head_bm64_pack_penalties_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[13], split_head_topk64_sample_tail_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[14], split_head_q6k_bm64_flash16_t16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[15], split_head_q6k_bm64_flash16_wide_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[16], split_head_q5k_bm64_flash16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[17], split_head_q8_0_bm64_flash16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[18], split_head_tp_flash16_reduce_local_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[19], split_head_tp_local_premerge_topk64_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[20], split_head_tp_push_flash16_bar1_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[21], split_head_tp_push_topk64_576_bar1_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[22], split_head_tp_merge_flash16_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa[23], split_head_tp_merge_topk64_4way_kernel) == cudaSuccess;
        bool sm_ok = ok;
        for (int i = 0; i < 24 && sm_ok; ++i) {
            sm_ok = (fa[i].binaryVersion >= 80 && fa[i].ptxVersion >= 80);
        }
        if (sm_ok) {
            (void) cudaFuncSetAttribute(split_head_q6k_bm64_topk64_t16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q6k_bm64_topk64_t32_reg_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q6k_bm64_topk64_wide_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q5k_bm64_topk64_t16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q5k_bm64_topk64_wide_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q8_0_bm64_topk64_t16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q8_0_bm64_topk64_wide_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_bm64_materialize_q6k_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_bm64_materialize_q5k_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_bm64_materialize_q8_0_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q6k_bm64_flash16_t16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q6k_bm64_flash16_wide_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q5k_bm64_flash16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(split_head_q8_0_bm64_flash16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
            const bool dyn_ok =
                cudaFuncSetAttribute(split_head_q6k_bm64_topk64_t32_reg_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess &&
                cudaFuncSetAttribute(split_head_q6k_bm64_topk64_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess &&
                cudaFuncSetAttribute(split_head_q5k_bm64_topk64_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess &&
                cudaFuncSetAttribute(split_head_q8_0_bm64_topk64_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess &&
                cudaFuncSetAttribute(split_head_q6k_bm64_flash16_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess &&
                cudaFuncSetAttribute(split_head_q5k_bm64_flash16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess &&
                cudaFuncSetAttribute(split_head_q8_0_bm64_flash16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWideMaxDynSmem) == cudaSuccess;
            if (!dyn_ok) (void) cudaGetLastError();
            v = dyn_ok ? 1 : -1;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

int2* bm64_get_scratch(int dev, bool allow_alloc) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    Topk64SubScratch& sc = g_bm64_sub_scratch[dev];
    int2* p = sc.buf.load(std::memory_order_acquire);
    if (p != nullptr || !allow_alloc) return p;
    std::lock_guard<std::mutex> lk(sc.mu);
    p = sc.buf.load(std::memory_order_relaxed);
    if (p != nullptr) return p;
    int2* alloc = nullptr;
    if (cudaMalloc(&alloc, kTopk64ScratchElems * sizeof(int2)) != cudaSuccess || alloc == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    sc.buf.store(alloc, std::memory_order_release);
    return alloc;
}

}  // namespace

bool split_head_bm64_topk64_prepare(int ggml_type, int n_in, int half_rows, int max_t) noexcept {
    if (!bm64_type_ok(ggml_type) || n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 ||
        max_t < 1 || max_t > kTopk64MaxT) {
        return false;
    }
    const int nb_half = (half_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!bm64_attrs_ok(dev)) return false;
    return bm64_get_scratch(dev, /*allow_alloc=*/true) != nullptr;
}

bool split_head_bm64_topk64_ready(int ggml_type, int n_in, int half_rows, int T) noexcept {
    if (!bm64_type_ok(ggml_type) || n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 ||
        T < 1 || T > kTopk64MaxT) {
        return false;
    }
    const int nb_half = (half_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return bm64_attrs_ok(dev) && bm64_get_scratch(dev, /*allow_alloc=*/false) != nullptr;
}

bool split_head_bm64_pack_penalties_device(const int32_t* d_hist, int hist_len, int T,
                                           int penalty_last_n, float penalty_repeat,
                                           float penalty_freq, float penalty_present,
                                           int full_n_vocab, Topk64PenaltyTable* d_pen_table,
                                           uint32_t* d_overflow_out, void* stream) noexcept {
    if (d_pen_table == nullptr || T < 1 || T > kTopk64MaxPenRows) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!bm64_attrs_ok(dev)) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_bm64_pack_penalties_kernel<<<1u, 256u, 0, s>>>(
        d_hist, hist_len, T, penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
        full_n_vocab, d_pen_table, d_overflow_out);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_bm64_topk64_mmvq(int ggml_type, const void* w, const void* xq,
                                 void* cand_half, uint32_t* nf_half,
                                 int n_in, int half_rows, int vocab_offset,
                                 int T, int k_stride, void* stream, int full_n_vocab,
                                 const Topk64PenaltyTable* pen_table, int pen_row_offset,
                                 const Topk64GrammarMaskTable* grammar_table) noexcept {
    if (!bm64_type_ok(ggml_type) || w == nullptr || xq == nullptr || cand_half == nullptr ||
        n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 || vocab_offset < 0 ||
        T < 1 || T > kTopk64MaxT || k_stride < 1 || k_stride > kTopk64MaxK) {
        return false;
    }
    if (pen_table != nullptr && (pen_row_offset < 0 || pen_row_offset + T > kTopk64MaxPenRows)) {
        return false;
    }
    if (grammar_table != nullptr && (pen_row_offset < 0 || pen_row_offset + T > kTopk64MaxMaskRows)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    if (ggml_type == kTypeQ6_K && ((reinterpret_cast<uintptr_t>(w) & 1u) != 0u)) return false;
    if ((ggml_type == kTypeQ5_K || ggml_type == kTypeQ8_0) && ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u)) {
        return false;
    }

    const int nb_half = (half_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!bm64_attrs_ok(dev)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(s);
    int2* const sub_cand = bm64_get_scratch(dev, /*allow_alloc=*/!capturing);
    if (sub_cand == nullptr) return false;

    const int min_sentinel = vocab_offset + half_rows;
    const int sentinel_id = (full_n_vocab >= min_sentinel) ? full_n_vocab : INT_MAX;
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    const auto* xq_b = static_cast<const Bm64Q81Block*>(xq);
    auto* cand_i2 = static_cast<int2*>(cand_half);

    if (nf_half != nullptr) {
        split_head_zero_u32_kernel<<<1u, 256u, 0, s>>>(nf_half, T * kTopk64NonfiniteBlocks);
    }

    const dim3 grid(static_cast<unsigned>(kTopk64SubParts), static_cast<unsigned>(nb_half));
    const size_t dyn_bytes = static_cast<size_t>(T) * 320u;
    if (ggml_type == kTypeQ6_K) {
        const uint64_t q6k_total_b = static_cast<uint64_t>(half_rows) * static_cast<uint64_t>(n_in >> 8) * 210ull;
        if (T <= 16) {
            split_head_q6k_bm64_topk64_t16_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        } else if (T <= 32 && q6k_total_b < (1ull << 31)) {
            const size_t t32_pen_bytes = (static_cast<size_t>(T) * 64u + 15u) & ~size_t(15);
            const size_t t32_xy_bytes = (static_cast<size_t>(T) * 256u > 4608u) ? (static_cast<size_t>(T) * 256u) : 4608u;
            split_head_q6k_bm64_topk64_t32_reg_kernel<<<grid, 256u, t32_pen_bytes + t32_xy_bytes, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        } else {
            split_head_q6k_bm64_topk64_wide_kernel<<<grid, 256u, dyn_bytes, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        }
    } else if (ggml_type == kTypeQ5_K) {
        if (T <= 16) {
            split_head_q5k_bm64_topk64_t16_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        } else {
            split_head_q5k_bm64_topk64_wide_kernel<<<grid, 256u, dyn_bytes, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        }
    } else {
        if (T <= 16) {
            split_head_q8_0_bm64_topk64_t16_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        } else {
            split_head_q8_0_bm64_topk64_wide_kernel<<<grid, 256u, dyn_bytes, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset, grammar_table,
                n_in, half_rows, vocab_offset, T, nb_half, sentinel_id);
        }
    }

    split_head_topk64_submerge_kernel<<<dim3(static_cast<unsigned>(nb_half), static_cast<unsigned>(T)), 32u, 0, s>>>(
        sub_cand, cand_i2, half_rows, nb_half, k_stride, sentinel_id);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_topk64_merge_final(const void* cand0, int nb0, const void* cand1, int nb1,
                                   int T, int k_stride, int full_n_vocab,
                                   int32_t* out_ids, float* out_vals,
                                   int32_t* argmax_out, void* stream,
                                   float* out_entropy_p1,
                                   uint32_t* all_masked_out) noexcept {
    if (cand0 == nullptr || nb0 < 1 || nb1 < 0 || (nb0 + nb1) > kTopk64MaxBlocks ||
        T < 1 || T > kTopk64MaxT || k_stride < 1 || k_stride > kTopk64MaxK) {
        return false;
    }
    if (out_ids == nullptr && out_vals == nullptr && argmax_out == nullptr &&
        out_entropy_p1 == nullptr && all_masked_out == nullptr) return false;
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_topk64_merge_final_kernel<<<static_cast<unsigned>(T), 32u, 0, s>>>(
        static_cast<const int2*>(cand0), nb0, static_cast<const int2*>(cand1), nb1,
        k_stride, sentinel_id, out_ids, out_vals, argmax_out, out_entropy_p1, all_masked_out);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_topk64_sample_gpu(const int32_t* d_top_ids, const float* d_top_vals,
                                  const uint32_t* d_all_masked, int T, int k_stride,
                                  int full_n_vocab, const Topk64SampleRowParams* d_row_params,
                                  int32_t* d_out_tokens, void* stream,
                                  int32_t fallback_token) noexcept {
    if (d_top_ids == nullptr || d_top_vals == nullptr || d_row_params == nullptr ||
        d_out_tokens == nullptr || T < 1 || T > kTopk64MaxPenRows ||
        k_stride < 1 || k_stride > kTopk64MaxK || full_n_vocab <= 0) {
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!bm64_attrs_ok(dev)) return false;
    const int sentinel_id = full_n_vocab;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_topk64_sample_tail_kernel<<<static_cast<unsigned>(T), 32u, 0, s>>>(
        d_top_ids, d_top_vals, d_all_masked, k_stride, sentinel_id, full_n_vocab,
        d_row_params, d_out_tokens, fallback_token);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_bm64_materialize_logits(int ggml_type, const void* w, const void* xq,
                                        float* out_logits, int n_in, int half_rows,
                                        int T, void* stream) noexcept {
    if (!bm64_type_ok(ggml_type) || w == nullptr || xq == nullptr || out_logits == nullptr ||
        n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 || T < 1 || T > kTopk64MaxT) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    if (ggml_type == kTypeQ6_K && ((reinterpret_cast<uintptr_t>(w) & 1u) != 0u)) return false;
    if ((ggml_type == kTypeQ5_K || ggml_type == kTypeQ8_0) && ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u)) {
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!bm64_attrs_ok(dev)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    const auto* xq_b = static_cast<const Bm64Q81Block*>(xq);
    const dim3 grid(static_cast<unsigned>((half_rows + 63) / 64), static_cast<unsigned>((T + 15) / 16));
    if (ggml_type == kTypeQ6_K) {
        split_head_bm64_materialize_q6k_kernel<<<grid, 256u, 0, s>>>(w_u8, xq_b, out_logits, n_in, half_rows, T);
    } else if (ggml_type == kTypeQ5_K) {
        split_head_bm64_materialize_q5k_kernel<<<grid, 256u, 0, s>>>(w_u8, xq_b, out_logits, n_in, half_rows, T);
    } else {
        split_head_bm64_materialize_q8_0_kernel<<<grid, 256u, 0, s>>>(w_u8, xq_b, out_logits, n_in, half_rows, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_bm64_flash_sample_mmvq(int ggml_type, const void* w, const void* xq,
                                       TpHeadFlashPacket16B* out_pkt,
                                       int n_in, int shard_rows, int vocab_offset,
                                       int T, void* stream, int full_n_vocab,
                                       const Topk64FlashRowParams* flash_params,
                                       int row_offset,
                                       const Topk64PenaltyTable* pen_table,
                                       const Topk64GrammarMaskTable* grammar_table) noexcept {
    static_assert(kTopk64ScratchElems * sizeof(int2) >=
                      static_cast<size_t>(kTopk64MaxT) * static_cast<size_t>(kTopk64MaxBlocks) *
                          static_cast<size_t>(kTopk64SubParts) * sizeof(TpHeadFlashPacket16B),
                  "sub scratch must cover Flash16 sub-packets");
    if (!bm64_type_ok(ggml_type) || w == nullptr || xq == nullptr || out_pkt == nullptr ||
        n_in <= 0 || (n_in % 256) != 0 || shard_rows <= 0 || vocab_offset < 0 ||
        T < 1 || T > kTopk64MaxT) {
        return false;
    }
    if (row_offset < 0 || row_offset + T > kTopk64MaxPenRows) return false;
    if ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u) return false;
    if (ggml_type == kTypeQ6_K && ((reinterpret_cast<uintptr_t>(w) & 1u) != 0u)) return false;
    if ((ggml_type == kTypeQ5_K || ggml_type == kTypeQ8_0) && ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u)) {
        return false;
    }
    if (ggml_type == kTypeQ6_K) {
        const uint64_t q6k_total_b = static_cast<uint64_t>(shard_rows) * static_cast<uint64_t>(n_in >> 8) * 210ull;
        if (q6k_total_b >= (1ull << 31)) return false;
    }

    const int nb_half = (shard_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!bm64_attrs_ok(dev)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(s);
    auto* const sub_pkt = reinterpret_cast<TpHeadFlashPacket16B*>(bm64_get_scratch(dev, /*allow_alloc=*/!capturing));
    if (sub_pkt == nullptr) return false;

    const int min_sentinel = vocab_offset + shard_rows;
    const int sentinel_id = (full_n_vocab >= min_sentinel) ? full_n_vocab : INT_MAX;
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    const auto* xq_b = static_cast<const Bm64Q81Block*>(xq);

    const dim3 grid(static_cast<unsigned>(kTopk64SubParts), static_cast<unsigned>(nb_half));
    const size_t dyn_bytes = static_cast<size_t>(T) * 320u;
    if (ggml_type == kTypeQ6_K) {
        if (T <= 16) {
            split_head_q6k_bm64_flash16_t16_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_pkt, flash_params, row_offset, pen_table, grammar_table,
                n_in, shard_rows, vocab_offset, T, nb_half, sentinel_id);
        } else {
            split_head_q6k_bm64_flash16_wide_kernel<<<grid, 256u, dyn_bytes, s>>>(
                w_u8, xq_b, sub_pkt, flash_params, row_offset, pen_table, grammar_table,
                n_in, shard_rows, vocab_offset, T, nb_half, sentinel_id);
        }
    } else if (ggml_type == kTypeQ5_K) {
        split_head_q5k_bm64_flash16_kernel<<<grid, 256u, dyn_bytes, s>>>(
            w_u8, xq_b, sub_pkt, flash_params, row_offset, pen_table, grammar_table,
            n_in, shard_rows, vocab_offset, T, nb_half, sentinel_id);
    } else {
        split_head_q8_0_bm64_flash16_kernel<<<grid, 256u, dyn_bytes, s>>>(
            w_u8, xq_b, sub_pkt, flash_params, row_offset, pen_table, grammar_table,
            n_in, shard_rows, vocab_offset, T, nb_half, sentinel_id);
    }

    if (cudaGetLastError() != cudaSuccess) return false;

    split_head_tp_flash16_reduce_local_kernel<<<static_cast<unsigned>(T), 32u, 0, s>>>(
        sub_pkt, shard_rows, nb_half, sentinel_id, out_pkt);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_tp_local_premerge_topk64(const void* cand_shard, const uint32_t* nf_shard,
                                         int nb_shard, int T, int full_n_vocab,
                                         TpHeadTopk64Packet576B* out_pkt, void* stream) noexcept {
    if (cand_shard == nullptr || out_pkt == nullptr || nb_shard < 1 || nb_shard > kTopk64MaxBlocks ||
        T < 1 || T > kTopk64MaxT) {
        return false;
    }
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_tp_local_premerge_topk64_kernel<<<static_cast<unsigned>(T), 32u, 0, s>>>(
        static_cast<const int2*>(cand_shard), nf_shard, nb_shard, sentinel_id, out_pkt);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_tp_push_flash16_bar1(const TpHeadFlashPacket16B* src_local,
                                     TpHeadFlashPacket16B* dst_peer_rx,
                                     int T, void* stream) noexcept {
    if (src_local == nullptr || dst_peer_rx == nullptr || T < 1 || T > kTopk64MaxT) return false;
    if (((reinterpret_cast<uintptr_t>(src_local) | reinterpret_cast<uintptr_t>(dst_peer_rx)) & 15u) != 0u) {
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_tp_push_flash16_bar1_kernel<<<1u, 64u, 0, s>>>(src_local, dst_peer_rx, T);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_tp_push_topk64_576_bar1(const TpHeadTopk64Packet576B* src_local,
                                        TpHeadTopk64Packet576B* dst_peer_rx,
                                        int T, void* stream) noexcept {
    if (src_local == nullptr || dst_peer_rx == nullptr || T < 1 || T > kTopk64MaxT) return false;
    if (((reinterpret_cast<uintptr_t>(src_local) | reinterpret_cast<uintptr_t>(dst_peer_rx)) & 15u) != 0u) {
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned n_ctas = (T < 4) ? static_cast<unsigned>(T) : 4u;
    split_head_tp_push_topk64_576_bar1_kernel<<<n_ctas, 128u, 0, s>>>(src_local, dst_peer_rx, T);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_tp_merge_flash16_0ulp(const TpHeadFlashPacket16B* pkt0,
                                      const TpHeadFlashPacket16B* pkt1,
                                      const TpHeadFlashPacket16B* pkt2,
                                      const TpHeadFlashPacket16B* pkt3,
                                      int n_shards, int T, int full_n_vocab,
                                      int32_t* argmax_out, uint32_t* nf_out,
                                      uint32_t* all_masked_out, void* stream,
                                      int32_t fallback_token) noexcept {
    if (n_shards < 1 || n_shards > kTpHeadMaxShards || T < 1 || T > kTopk64MaxT || pkt0 == nullptr) {
        return false;
    }
    if ((n_shards >= 2 && pkt1 == nullptr) || (n_shards >= 3 && pkt2 == nullptr) ||
        (n_shards >= 4 && pkt3 == nullptr)) {
        return false;
    }
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_tp_merge_flash16_kernel<<<static_cast<unsigned>(T), 32u, 0, s>>>(
        pkt0, pkt1, pkt2, pkt3, n_shards, sentinel_id, argmax_out, nf_out, all_masked_out, fallback_token);
    return cudaGetLastError() == cudaSuccess;
}

bool split_head_tp_merge_topk64_4way_0ulp(const TpHeadTopk64Packet576B* pkt0,
                                          const TpHeadTopk64Packet576B* pkt1,
                                          const TpHeadTopk64Packet576B* pkt2,
                                          const TpHeadTopk64Packet576B* pkt3,
                                          int n_shards, int T, int k_stride, int full_n_vocab,
                                          int32_t* out_ids, float* out_vals,
                                          int32_t* argmax_out, uint32_t* nf_out,
                                          void* stream, float* out_entropy_p1,
                                          uint32_t* all_masked_out) noexcept {
    if (n_shards < 1 || n_shards > kTpHeadMaxShards || T < 1 || T > kTopk64MaxT ||
        k_stride < 1 || k_stride > kTopk64MaxK || pkt0 == nullptr) {
        return false;
    }
    if ((n_shards >= 2 && pkt1 == nullptr) || (n_shards >= 3 && pkt2 == nullptr) ||
        (n_shards >= 4 && pkt3 == nullptr)) {
        return false;
    }
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    split_head_tp_merge_topk64_4way_kernel<<<static_cast<unsigned>(T), 32u, 0, s>>>(
        pkt0, pkt1, pkt2, pkt3, n_shards, k_stride, sentinel_id,
        out_ids, out_vals, argmax_out, nf_out, out_entropy_p1, all_masked_out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
