// src/agx/cuda/moe_sh9_w32_agx.cu - 2-launch 0-ULP Q8_0 INT8 Tensor Core fused
// shared expert (Gate+Up+SwiGLU->Q8_1 + Down) for T=1..32 (STRATA_MOE_SH9_W32=1|2, default 0).
//
// Compiled WITHOUT --use_fast_math:
//   - Launch 1 (`sh_gu_swiglu_q8_tc_w32_kernel`, 256 thr, __launch_bounds__(256, 2), 21.0 KiB SMEM):
//     TW=1, NTILES=2 (BN=16 tokens/pass -> 1 pass T<=16, 2 passes T=17..32 = 4x fewer weight reads
//     than LDS_NT=4). Reproduces SmallTraits<Q80Block, 8> exact 4-warp FP32 tree + non-FMA __fadd_rn
//     across w=0..3 + XOR-butterfly reduction, then fuses exact --use_fast_math SwiGLU
//     (__fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu)) + div.full.f32 block_q8_1 quant
//     directly to sh_hq_q8_1 (0-ULP bitwise identical to shared_expert_multi).
//   - Launch 2 (`sh_down_q8_tc_w32_kernel`, 256 thr, __launch_bounds__(256, 2), 17.0 KiB SMEM):
//     TW=1, NTILES=2 (BN=16, grid=(128, 1|2)), stages both K=512 chunks simultaneously and combines
//     chunk 0 & chunk 1 with non-FMA __fadd_rn (exact 2-warp tree match to SmallTraits<Q80Block, 8>).

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

struct alignas(4) ShW32Q81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(ShW32Q81Block) == 36, "ShW32Q81Block must match 36B block_q8_1");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ float sh_w32_smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void sh_w32_mma_s8_m16n8k16(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Match native_mmvq.cu (--use_fast_math) div.full.f32 without enabling -use_fast_math on this TU.
__device__ __forceinline__ float sh_w32_fast_div(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ int8_t sh_w32_q8_1_quant_fast(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(sh_w32_fast_div(xi, d));
    return static_cast<int8_t>(q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// Launch 1: Fused Q8_0 Gate + Up + SwiGLU + block_q8_1 (K=2048, N=512, BN=16)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
sh_gu_swiglu_q8_tc_w32_kernel(const uint8_t* __restrict__ w_gate,
                              const uint8_t* __restrict__ w_up,
                              const ShW32Q81Block* __restrict__ xq,
                              ShW32Q81Block* __restrict__ sh_hq,
                              int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kBN       = 16;          // TW=1, NTILES=2 -> 16 tokens/CTA
    constexpr int kNTiles   = 2;
    constexpr int kNb32     = 64;          // 2048 / 32
    constexpr int kHb       = 16;          // 512 / 32
    constexpr size_t kRowB  = 64u * 34u;   // 2,176 B (8 chunks * 272 B)

    const int blk_t0 = static_cast<int>(blockIdx.y) * kBN;
    if (blk_t0 >= n_tok) return;
    const int t_cnt = (n_tok - blk_t0 < kBN) ? (n_tok - blk_t0) : kBN;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 = b8
    const int b8   = warp;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3
    const int bs   = b8 ^ g;

    // Static SMEM = 4,096 + 17,408 = 21,504 B (21.0 KiB -> fits 2 CTAs/SM under 48 KiB default).
    __shared__ alignas(16) float s_res[kBN][64];
    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][16][272];    //  8,704 B
            alignas(16) uint4   xq4[2][kBN * 16];  //  8,192 B
            alignas(16) __half  dx[2][8][kBN];     //    512 B
        } k;
        struct {
            alignas(16) float red[8][kBN][16];     //  8,192 B
            alignas(16) float sq4[4][kBN][16];     //  4,096 B
        } r;
    } u;
    static_assert(sizeof(s_res) + sizeof(u) == 21504u, "SH9_W32 Launch 1 SMEM must be 21.0 KiB");

    auto load_a_q4 = [&](const uint8_t* blk0, const uint8_t* blk1, int q4, uint32_t& a0, uint32_t& a1) {
        a0 = 0u;
        a1 = 0u;
        if (tig < 2) {
            const int widx = q4 * 2 + tig;
            if (b8 & 1) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 2);
                a0 = p0[widx];
                a1 = p1[widx];
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                a0 = __funnelshift_r(p0[widx], p0[widx + 1], 16u);
                a1 = __funnelshift_r(p1[widx], p1[widx + 1], 16u);
            }
        }
    };

    const int base_row = static_cast<int>(blockIdx.x) * 32;

    // 4 passes: gate[0..15], gate[16..31], up[0..15], up[16..31].
    // Keeps acc[4][2][4] = 32 floats (<= 80 regs, 0 B ptxas reg-spills) while X stays 100% L1-hot across passes.
#pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const uint8_t* const w_mat = (pass < 2) ? w_gate : w_up;
        const int m0 = base_row + ((pass & 1) << 4);
        const uint8_t* const w_tile = w_mat + static_cast<size_t>(m0) * kRowB;

        auto stage_w = [&](int chunk, int slot) {
            const size_t coff = static_cast<size_t>(chunk) * 272u;
            const int w_row = tid >> 4;
            const int w_seg = tid & 15;
            const uint8_t* src0 = w_tile + static_cast<size_t>(w_row) * kRowB + coff + static_cast<size_t>(w_seg) * 16u;
            const unsigned sm0 = static_cast<unsigned>(__cvta_generic_to_shared(&u.k.sw[slot][w_row][w_seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm0), "l"(src0) : "memory");
            if (tid < 16) {
                const uint8_t* src1 = w_tile + static_cast<size_t>(tid) * kRowB + coff + 256u;
                const unsigned sm1 = static_cast<unsigned>(__cvta_generic_to_shared(&u.k.sw[slot][tid][256]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm1), "l"(src1) : "memory");
            }
        };

        float acc[4][kNTiles][4];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                acc[q4][nt][0] = 0.0f;
                acc[q4][nt][1] = 0.0f;
                acc[q4][nt][2] = 0.0f;
                acc[q4][nt][3] = 0.0f;
            }
        }

#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            stage_w(w, 0);
            stage_w(w + 4, 1);
            asm volatile("cp.async.commit_group;" ::: "memory");

            // All 256 threads load 256 Q8_1 blocks (16 tokens * 8 blocks * 2 chunks) in 1 step.
            {
                const int xslot = tid >> 7;      // 0 -> chunk w, 1 -> chunk w + 4
                const int idx   = tid & 127;     // 0..127
                const int tk    = idx >> 3;      // 0..15
                const int b     = idx & 7;       // 0..7
                const int b_swz = b ^ (tk & 7);
                const int kb0   = (w + (xslot << 2)) << 3;
                if (tk < t_cnt) {
                    const ShW32Q81Block& blk = xq[static_cast<size_t>(blk_t0 + tk) * kNb32 + static_cast<size_t>(kb0 + b)];
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    u.k.dx[xslot][b][tk] = __low2half(blk.ds);
                    u.k.xq4[xslot][tk * 16 + b_swz]     = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    u.k.xq4[xslot][tk * 16 + 8 + b_swz] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    u.k.dx[xslot][b][tk] = __ushort_as_half(0u);
                    u.k.xq4[xslot][tk * 16 + b_swz]     = make_uint4(0u, 0u, 0u, 0u);
                    u.k.xq4[xslot][tk * 16 + 8 + b_swz] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            const uint8_t* const blk0_a = u.k.sw[0][g]     + b8 * 34;
            const uint8_t* const blk1_a = u.k.sw[0][g + 8] + b8 * 34;
            const uint8_t* const blk0_b = u.k.sw[1][g]     + b8 * 34;
            const uint8_t* const blk1_b = u.k.sw[1][g + 8] + b8 * 34;
            const float dw0_a = sh_w32_smem_fp16_b2(blk0_a);
            const float dw1_a = sh_w32_smem_fp16_b2(blk1_a);
            const float dw0_b = sh_w32_smem_fp16_b2(blk0_b);
            const float dw1_b = sh_w32_smem_fp16_b2(blk1_b);
            const uint32_t* const s_xq32_a = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
            const uint32_t* const s_xq32_b = reinterpret_cast<const uint32_t*>(u.k.xq4[1]);

#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const int q4_hi = (q4 >> 1) * 8;
                const int q4_lo = (q4 & 1) * 2 + tig;
                uint32_t a0_a, a1_a, a0_b, a1_b;
                load_a_q4(blk0_a, blk1_a, q4, a0_a, a1_a);
                load_a_q4(blk0_b, blk1_b, q4, a0_b, a1_b);
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int tg   = nt * 8 + g;
                    const int xoff = (tg * 16 + q4_hi + bs) * 4 + q4_lo;
                    const int t0   = nt * 8 + 2 * tig;
                    const uint32_t bv_a = (tig < 2) ? s_xq32_a[xoff] : 0u;
                    const uint32_t bv_b = (tig < 2) ? s_xq32_b[xoff] : 0u;
                    int32_t da[4] = {0, 0, 0, 0};
                    int32_t db[4] = {0, 0, 0, 0};
                    sh_w32_mma_s8_m16n8k16(da, a0_a, a1_a, bv_a);
                    sh_w32_mma_s8_m16n8k16(db, a0_b, a1_b, bv_b);
                    const float2 dxa = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                    const float2 dxb = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[1][b8][t0]));
                    float sw0 = __fmaf_rn(dw0_a * dxa.x, static_cast<float>(da[0]), 0.0f);
                    float sw1 = __fmaf_rn(dw0_a * dxa.y, static_cast<float>(da[1]), 0.0f);
                    float sw2 = __fmaf_rn(dw1_a * dxa.x, static_cast<float>(da[2]), 0.0f);
                    float sw3 = __fmaf_rn(dw1_a * dxa.y, static_cast<float>(da[3]), 0.0f);
                    sw0 = __fmaf_rn(dw0_b * dxb.x, static_cast<float>(db[0]), sw0);
                    sw1 = __fmaf_rn(dw0_b * dxb.y, static_cast<float>(db[1]), sw1);
                    sw2 = __fmaf_rn(dw1_b * dxb.x, static_cast<float>(db[2]), sw2);
                    sw3 = __fmaf_rn(dw1_b * dxb.y, static_cast<float>(db[3]), sw3);
                    acc[q4][nt][0] = (w == 0) ? sw0 : __fadd_rn(acc[q4][nt][0], sw0);
                    acc[q4][nt][1] = (w == 0) ? sw1 : __fadd_rn(acc[q4][nt][1], sw1);
                    acc[q4][nt][2] = (w == 0) ? sw2 : __fadd_rn(acc[q4][nt][2], sw2);
                    acc[q4][nt][3] = (w == 0) ? sw3 : __fadd_rn(acc[q4][nt][3], sw3);
                }
            }
            __syncthreads();
        }

        // Exact XOR-butterfly reduction: b8 (xor 16,8,4) -> u.r.sq4, then q4 (xor 2,1) -> s_res.
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int lt0 = nt * 8 + 2 * tig;
                const int lt1 = lt0 + 1;
                u.r.red[b8][lt0][g]     = acc[q4][nt][0];
                u.r.red[b8][lt1][g]     = acc[q4][nt][1];
                u.r.red[b8][lt0][8 + g] = acc[q4][nt][2];
                u.r.red[b8][lt1][8 + g] = acc[q4][nt][3];
            }
            __syncthreads();
            if (tid < t_cnt * 16) {
                const int lt = tid >> 4;
                const int lr = tid & 15;
                const float p0 = __fadd_rn(u.r.red[0][lt][lr], u.r.red[4][lt][lr]);
                const float p1 = __fadd_rn(u.r.red[1][lt][lr], u.r.red[5][lt][lr]);
                const float p2 = __fadd_rn(u.r.red[2][lt][lr], u.r.red[6][lt][lr]);
                const float p3 = __fadd_rn(u.r.red[3][lt][lr], u.r.red[7][lt][lr]);
                u.r.sq4[q4][lt][lr] = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
            }
            __syncthreads();
        }

        if (tid < t_cnt * 16) {
            const int lt = tid >> 4;
            const int lr = tid & 15;
            const float s0 = __fadd_rn(u.r.sq4[0][lt][lr], u.r.sq4[2][lt][lr]);
            const float s1 = __fadd_rn(u.r.sq4[1][lt][lr], u.r.sq4[3][lt][lr]);
            s_res[lt][pass * 16 + lr] = __fadd_rn(s0, s1);
        }
        __syncthreads();
    }

    // Exact native_swiglu_quantize_q8_1_kernel (--use_fast_math) epilogue across all t_cnt <= 16 tokens.
    for (int lt = warp; lt < t_cnt; lt += 8) {
        const float gg = s_res[lt][lane];
        const float uu = s_res[lt][32 + lane];
        const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d  = strata::kernels::q8_1_finite(sh_w32_fast_div(amax, 127.0f));
        const int8_t q = sh_w32_q8_1_quant_fast(xi, d, amax);
        ShW32Q81Block* out_b = sh_hq + static_cast<size_t>(blk_t0 + lt) * kHb + static_cast<size_t>(blockIdx.x);
        out_b->qs[lane] = q;
        if (lane == 0) out_b->ds = strata::kernels::q8_1_ds(d, sum);
    }
#else
    (void) w_gate; (void) w_up; (void) xq; (void) sh_hq; (void) n_tok;
#endif
}

// ============================================================================
// Launch 2: Q8_0 Down Projection (K=512, N=2048, BN=16, 2-half non-FMA tree)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
sh_down_q8_tc_w32_kernel(const uint8_t* __restrict__ w_down,
                         const ShW32Q81Block* __restrict__ sh_hq,
                         float* __restrict__ sh_out,
                         int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kBN      = 16;          // TW=1, NTILES=2 -> 16 tokens/CTA
    constexpr int kNTiles  = 2;
    constexpr int kNb32    = 16;          // 512 / 32
    constexpr int kNEmbd   = 2048;
    constexpr size_t kRowB = 16u * 34u;   // 544 B (2 chunks * 272 B)

    const int blk_t0 = static_cast<int>(blockIdx.y) * kBN;
    if (blk_t0 >= n_tok) return;
    const int t_cnt = (n_tok - blk_t0 < kBN) ? (n_tok - blk_t0) : kBN;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 = b8
    const int b8   = warp;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3
    const int bs   = b8 ^ g;
    const int m0   = static_cast<int>(blockIdx.x) * 16;

    // Static SMEM = 17,408 B (17.0 KiB -> fits 2 CTAs/SM under 48 KiB default).
    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][16][272];    //  8,704 B
            alignas(16) uint4   xq4[2][kBN * 16];  //  8,192 B
            alignas(16) __half  dx[2][8][kBN];     //    512 B
        } k;
        struct {
            alignas(16) float red[8][kBN][16];     //  8,192 B
            alignas(16) float sq4[4][kBN][16];     //  4,096 B
        } r;
    } u;
    static_assert(sizeof(u) == 17408u, "SH9_W32 Launch 2 SMEM must be 17.0 KiB");

    const uint8_t* const w_tile = w_down + static_cast<size_t>(m0) * kRowB;

    // Stage BOTH K=512 chunks (chunk 0 and chunk 1) in a single async burst.
    {
        const int w_row = tid >> 4;
        const int w_seg = tid & 15;
#pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            const size_t coff = static_cast<size_t>(slot) * 272u;
            const uint8_t* src0 = w_tile + static_cast<size_t>(w_row) * kRowB + coff + static_cast<size_t>(w_seg) * 16u;
            const unsigned sm0 = static_cast<unsigned>(__cvta_generic_to_shared(&u.k.sw[slot][w_row][w_seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm0), "l"(src0) : "memory");
            if (tid < 16) {
                const uint8_t* src1 = w_tile + static_cast<size_t>(tid) * kRowB + coff + 256u;
                const unsigned sm1 = static_cast<unsigned>(__cvta_generic_to_shared(&u.k.sw[slot][tid][256]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm1), "l"(src1) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    // All 256 threads load all 256 Q8_1 blocks (16 tokens * 16 blocks = 2 chunks) in 1 step.
    {
        const int xslot = tid >> 7;   // 0 -> chunk 0, 1 -> chunk 1
        const int idx   = tid & 127;
        const int tk    = idx >> 3;   // 0..15
        const int b     = idx & 7;    // 0..7
        const int b_swz = b ^ (tk & 7);
        const int kb0   = xslot << 3;
        if (tk < t_cnt) {
            const ShW32Q81Block& blk = sh_hq[static_cast<size_t>(blk_t0 + tk) * kNb32 + static_cast<size_t>(kb0 + b)];
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            u.k.dx[xslot][b][tk] = __low2half(blk.ds);
            u.k.xq4[xslot][tk * 16 + b_swz]     = make_uint4(s32[0], s32[1], s32[2], s32[3]);
            u.k.xq4[xslot][tk * 16 + 8 + b_swz] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
        } else {
            u.k.dx[xslot][b][tk] = __ushort_as_half(0u);
            u.k.xq4[xslot][tk * 16 + b_swz]     = make_uint4(0u, 0u, 0u, 0u);
            u.k.xq4[xslot][tk * 16 + 8 + b_swz] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto load_a_q4 = [&](const uint8_t* blk0, const uint8_t* blk1, int q4, uint32_t& a0, uint32_t& a1) {
        a0 = 0u;
        a1 = 0u;
        if (tig < 2) {
            const int widx = q4 * 2 + tig;
            if (b8 & 1) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 2);
                a0 = p0[widx];
                a1 = p1[widx];
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                a0 = __funnelshift_r(p0[widx], p0[widx + 1], 16u);
                a1 = __funnelshift_r(p1[widx], p1[widx + 1], 16u);
            }
        }
    };

    const uint8_t* const blk0_a = u.k.sw[0][g]     + b8 * 34;
    const uint8_t* const blk1_a = u.k.sw[0][g + 8] + b8 * 34;
    const uint8_t* const blk0_b = u.k.sw[1][g]     + b8 * 34;
    const uint8_t* const blk1_b = u.k.sw[1][g + 8] + b8 * 34;
    const float dw0_a = sh_w32_smem_fp16_b2(blk0_a);
    const float dw1_a = sh_w32_smem_fp16_b2(blk1_a);
    const float dw0_b = sh_w32_smem_fp16_b2(blk0_b);
    const float dw1_b = sh_w32_smem_fp16_b2(blk1_b);
    const uint32_t* const s_xq32_a = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
    const uint32_t* const s_xq32_b = reinterpret_cast<const uint32_t*>(u.k.xq4[1]);

    float acc[4][kNTiles][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4) {
        const int q4_hi = (q4 >> 1) * 8;
        const int q4_lo = (q4 & 1) * 2 + tig;
        uint32_t a0_a, a1_a, a0_b, a1_b;
        load_a_q4(blk0_a, blk1_a, q4, a0_a, a1_a);
        load_a_q4(blk0_b, blk1_b, q4, a0_b, a1_b);
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int tg   = nt * 8 + g;
            const int xoff = (tg * 16 + q4_hi + bs) * 4 + q4_lo;
            const int t0   = nt * 8 + 2 * tig;
            const uint32_t bv_a = (tig < 2) ? s_xq32_a[xoff] : 0u;
            const uint32_t bv_b = (tig < 2) ? s_xq32_b[xoff] : 0u;
            int32_t da[4] = {0, 0, 0, 0};
            int32_t db[4] = {0, 0, 0, 0};
            sh_w32_mma_s8_m16n8k16(da, a0_a, a1_a, bv_a);
            sh_w32_mma_s8_m16n8k16(db, a0_b, a1_b, bv_b);
            const float2 dxa = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
            const float2 dxb = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[1][b8][t0]));
            // Exact 2-warp non-FMA __fadd_rn tree matching SmallTraits<Q80Block, 8> & moe_sh9_q4.cuh:303-312.
            const float a00 = __fmaf_rn(dw0_a * dxa.x, static_cast<float>(da[0]), 0.0f);
            const float a01 = __fmaf_rn(dw0_a * dxa.y, static_cast<float>(da[1]), 0.0f);
            const float a10 = __fmaf_rn(dw1_a * dxa.x, static_cast<float>(da[2]), 0.0f);
            const float a11 = __fmaf_rn(dw1_a * dxa.y, static_cast<float>(da[3]), 0.0f);
            const float b00 = __fmaf_rn(dw0_b * dxb.x, static_cast<float>(db[0]), 0.0f);
            const float b01 = __fmaf_rn(dw0_b * dxb.y, static_cast<float>(db[1]), 0.0f);
            const float b10 = __fmaf_rn(dw1_b * dxb.x, static_cast<float>(db[2]), 0.0f);
            const float b11 = __fmaf_rn(dw1_b * dxb.y, static_cast<float>(db[3]), 0.0f);
            acc[q4][nt][0] = __fadd_rn(a00, b00);
            acc[q4][nt][1] = __fadd_rn(a01, b01);
            acc[q4][nt][2] = __fadd_rn(a10, b10);
            acc[q4][nt][3] = __fadd_rn(a11, b11);
        }
    }
    __syncthreads();

#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int lt0 = nt * 8 + 2 * tig;
            const int lt1 = lt0 + 1;
            u.r.red[b8][lt0][g]     = acc[q4][nt][0];
            u.r.red[b8][lt1][g]     = acc[q4][nt][1];
            u.r.red[b8][lt0][8 + g] = acc[q4][nt][2];
            u.r.red[b8][lt1][8 + g] = acc[q4][nt][3];
        }
        __syncthreads();
        if (tid < t_cnt * 16) {
            const int lt = tid >> 4;
            const int lr = tid & 15;
            const float p0 = __fadd_rn(u.r.red[0][lt][lr], u.r.red[4][lt][lr]);
            const float p1 = __fadd_rn(u.r.red[1][lt][lr], u.r.red[5][lt][lr]);
            const float p2 = __fadd_rn(u.r.red[2][lt][lr], u.r.red[6][lt][lr]);
            const float p3 = __fadd_rn(u.r.red[3][lt][lr], u.r.red[7][lt][lr]);
            u.r.sq4[q4][lt][lr] = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
        }
        __syncthreads();
    }

    if (tid < t_cnt * 16) {
        const int lt = tid >> 4;
        const int lr = tid & 15;
        const float s0 = __fadd_rn(u.r.sq4[0][lt][lr], u.r.sq4[2][lt][lr]);
        const float s1 = __fadd_rn(u.r.sq4[1][lt][lr], u.r.sq4[3][lt][lr]);
        sh_out[static_cast<size_t>(blk_t0 + lt) * kNEmbd + static_cast<size_t>(m0 + lr)] = __fadd_rn(s0, s1);
    }
#else
    (void) w_down; (void) sh_hq; (void) sh_out; (void) n_tok;
#endif
}

bool sh_w32_device_ready(int& dev_out) noexcept {
    dev_out = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, sh_gu_swiglu_q8_tc_w32_kernel) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa1, sh_down_q8_tc_w32_kernel) == cudaSuccess &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    if (v <= 0) return false;
    dev_out = dev;
    return true;
}

bool ranges_overlap(const void* a, size_t na, const void* b, size_t nb) noexcept {
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return (ua < ub + nb) && (ub < ua + na);
}

}  // namespace

bool try_moe_sh9_w32_agx(int n_tok,
                         const void* x_q8_1,
                         const void* sh_gate_q8,
                         const void* sh_up_q8,
                         const void* sh_down_q8,
                         void* sh_hq_q8_1,
                         float* sh_out,
                         int n_embd,
                         int n_ff,
                         void* stream) noexcept {
    const int mode = strata::agx::moe_sh9_w32_mode();
    if (mode <= 0) return false;
    if (mode == 1) {
        if (n_tok < 17 || n_tok > 32) return false;
    } else {
        if (n_tok < 1 || n_tok > 32) return false;
    }
    if (n_embd != 2048 || n_ff != 512) return false;
    if (!x_q8_1 || !sh_gate_q8 || !sh_up_q8 || !sh_down_q8 || !sh_hq_q8_1 || !sh_out) return false;
    if (x_q8_1 == sh_hq_q8_1) return false;

    if (((reinterpret_cast<uintptr_t>(sh_gate_q8) |
          reinterpret_cast<uintptr_t>(sh_up_q8) |
          reinterpret_cast<uintptr_t>(sh_down_q8)) & 15u) != 0u) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x_q8_1) |
          reinterpret_cast<uintptr_t>(sh_hq_q8_1) |
          reinterpret_cast<uintptr_t>(sh_out)) & 3u) != 0u) {
        return false;
    }

    const size_t x_bytes = static_cast<size_t>(n_tok) * 64u * sizeof(ShW32Q81Block);
    const size_t h_bytes = static_cast<size_t>(n_tok) * 16u * sizeof(ShW32Q81Block);
    const size_t o_bytes = static_cast<size_t>(n_tok) * 2048u * sizeof(float);
    if (ranges_overlap(x_q8_1, x_bytes, sh_hq_q8_1, h_bytes) ||
        ranges_overlap(sh_out, o_bytes, sh_hq_q8_1, h_bytes)) {
        return false;
    }

    int dev = -1;
    if (!sh_w32_device_ready(dev)) return false;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] moe_sh9_w32: active (dev=%d, mode=%d, n=%d)\n", dev, mode, n_tok);
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned grid_t = static_cast<unsigned>((n_tok + 15) / 16);
    sh_gu_swiglu_q8_tc_w32_kernel<<<dim3(16u, grid_t), dim3(256u), 0, cs>>>(
        static_cast<const uint8_t*>(sh_gate_q8),
        static_cast<const uint8_t*>(sh_up_q8),
        static_cast<const ShW32Q81Block*>(x_q8_1),
        static_cast<ShW32Q81Block*>(sh_hq_q8_1),
        n_tok);
    if (cudaGetLastError() != cudaSuccess) return false;

    sh_down_q8_tc_w32_kernel<<<dim3(128u, grid_t), dim3(256u), 0, cs>>>(
        static_cast<const uint8_t*>(sh_down_q8),
        static_cast<const ShW32Q81Block*>(sh_hq_q8_1),
        sh_out,
        n_tok);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
