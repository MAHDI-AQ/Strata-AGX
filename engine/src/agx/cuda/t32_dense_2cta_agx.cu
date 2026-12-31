// src/agx/cuda/t32_dense_2cta_agx.cu - 2-CTA/SM (`__launch_bounds__(512, 2)`, <=64 GPRs,
// 0 B ptxas reg-spills) 0-ULP Q8_0 multi-matrix and Q6_K single-matrix exact dense kernels for
// T=17..32 on sm_80+ (`STRATA_T32_DENSE_2CTA=1`, default 0).
// Flushes Q8_0 persistent accumulators into SMEM (`<= 48 KiB` static) and recomputes compact
// staging pointers inside loops to hold <=56 GPRs and 2 CTAs/SM on sm_86/sm_89.

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/t32_dense_exact_contract.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

struct alignas(4) T32Q81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(T32Q81Block) == 36, "T32Q81Block must match 36B Q81Block");

constexpr int kT32I2fMagic = 0x4B400000;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ float t2c_i2f_small(int p_plus_magic) {
    return __int_as_float(p_plus_magic) - 12582912.0f;
}

__device__ __forceinline__ float t2c_smem_fp16(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t t2c_ld32_even(const uint8_t* blk, int word_idx) {
    const auto* u = reinterpret_cast<const uint32_t*>(blk);
    return __funnelshift_r(u[word_idx], u[word_idx + 1], 16u);
}

__device__ __forceinline__ uint32_t t2c_ld32_odd(const uint8_t* blk, int byte_off) {
    return *reinterpret_cast<const uint32_t*>(blk + byte_off);
}

__device__ __forceinline__ uint32_t t2c_smem_ld32_b2(const uint8_t* p) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

__device__ __forceinline__ uint32_t t2c_q6_sub32(uint32_t u) {
    return __vsub4(u, 0x20202020u);
}

__device__ __forceinline__ void t2c_mma_m8n8k16_z(int32_t (&d)[2], uint32_t a0, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %4};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a0), "r"(b0), "r"(z));
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// Kernel 1: True 2-CTA/SM 512t 0-ULP Q8_0 Multi-Matrix Exact T=17..32
// ============================================================================
__global__ void __launch_bounds__(strata::kernels::t32_dense_exact::kThreads, 2)
q8_0_tc_exact_w32_2cta_kernel(const uint8_t* __restrict__ w0, float* y0, int n0, int b0,
                              const uint8_t* __restrict__ w1, float* y1, int n1, int b1,
                              const uint8_t* __restrict__ w2, float* y2, int n2,
                              const T32Q81Block* xq_,
                              int n_in,
                              int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace strata::kernels::t32_dense_exact;

    // 4,352 + 9,728 + 32,768 = 46,848 B (+1K rsv = 47,872 B <= 48 KiB; 2x = 95,744 B <= 99 KiB).
    __shared__ struct {
        alignas(16) uint8_t sw[2][kTileRows][kQ8SmemWStride];        //  4,352 B
        alignas(16) uint8_t sx[kTileCols][kSmemXStride];             //  9,728 B
        alignas(16) float   sum[kWarpsK][4][kTileCols][kTileRows];   // 32,768 B
    } sm;
    static_assert(sizeof(sm) == 46848u, "Q8 2-CTA SMEM must be 46,848 B");
    static_assert(sizeof(sm) + 1024u <= 49152u, "Q8 2-CTA SMEM must fit 48 KiB static limit");
    static_assert(2u * (sizeof(sm) + 1024u) <= 101376u, "Q8 2-CTA SMEM must fit 2 CTAs/SM");

    const int tid    = static_cast<int>(threadIdx.x);
    const int chunks = n_in >> 8;

    // Select active matrix slice (re-derived in epilogue so y/n_out/m0 stay off live GPRs).
    const uint8_t* weights_m0 = nullptr;
    int rows_rem = 0;
    {
        const int bxi = static_cast<int>(blockIdx.x);
        const uint8_t* w_mat = w0;
        int n_out = n0;
        int m0 = bxi * kTileRows;
        if (bxi >= b1) {
            w_mat = w2; n_out = n2; m0 = (bxi - b1) * kTileRows;
        } else if (bxi >= b0) {
            w_mat = w1; n_out = n1; m0 = (bxi - b0) * kTileRows;
        }
        const int rem = n_out - m0;
        rows_rem = (rem > kTileRows) ? kTileRows : (rem > 0 ? rem : 0);
        weights_m0 = w_mat + static_cast<size_t>(m0) * (static_cast<size_t>(chunks) * kQ8ChunkWBytes);
    }

    auto stage_w = [&](int c, int slot) {
        if (tid < kQ8StageWCount) {
            const int w_row = tid / kQ8ChunkWU4;
            const int w_seg = tid - w_row * kQ8ChunkWU4;
            const bool ok = (w_row < rows_rem);
            const size_t w_rbytes = static_cast<size_t>(chunks) * kQ8ChunkWBytes;
            const uint8_t* src = ok
                ? (weights_m0 + static_cast<size_t>(w_row) * w_rbytes +
                   static_cast<size_t>(c) * kQ8ChunkWBytes + static_cast<size_t>(w_seg) * 16u)
                : weights_m0;
            const unsigned sm_a = static_cast<unsigned>(__cvta_generic_to_shared(&sm.sw[slot][w_row][w_seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_a), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
    };

    stage_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    strata::kernels::pdl_wait();
    strata::kernels::pdl_trigger();

    const uint8_t* STRATA_PDL_RESTRICT x_bytes = reinterpret_cast<const uint8_t*>(xq_);

    auto stage_x = [&](int c) {
        const size_t x_rbytes = static_cast<size_t>(chunks) * kChunkXBytes;
        const size_t c_off = static_cast<size_t>(c) * kChunkXBytes;
        {
            const int tk  = tid / kChunkXU4;
            const int seg = tid - tk * kChunkXU4;
            const bool ok = (tk < T);
            const uint8_t* src = ok
                ? (x_bytes + static_cast<size_t>(tk) * x_rbytes + c_off + static_cast<size_t>(seg) * 16u)
                : x_bytes;
            const unsigned sm_a = static_cast<unsigned>(__cvta_generic_to_shared(&sm.sx[tk][seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_a), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if (tid < (kStageXTotal - kThreads)) {
            const int idx = tid + kThreads;
            const int tk  = idx / kChunkXU4;
            const int seg = idx - tk * kChunkXU4;
            const bool ok = (tk < T);
            const uint8_t* src = ok
                ? (x_bytes + static_cast<size_t>(tk) * x_rbytes + c_off + static_cast<size_t>(seg) * 16u)
                : x_bytes;
            const unsigned sm_a = static_cast<unsigned>(__cvta_generic_to_shared(&sm.sx[tk][seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_a), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
    };

    float tmp_w[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        tmp_w[s][0] = 0.0f; tmp_w[s][1] = 0.0f;
        tmp_w[s][2] = 0.0f; tmp_w[s][3] = 0.0f;
    }

    int chunk = 0;
#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        const int cur = step & 1;
        const bool is_first = chunk_is_first_it(chunk);
        const bool is_last  = chunk_is_last_it(chunk, chunks);
        const int nxt = next_chunk(chunk, chunks);

        stage_x(chunk);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (step + 1 < chunks) {
            stage_w(nxt, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        if (is_first) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                tmp_w[s][0] = 0.0f; tmp_w[s][1] = 0.0f;
                tmp_w[s][2] = 0.0f; tmp_w[s][3] = 0.0f;
            }
        }

        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int kw   = warp & 7;
        const int tw   = warp >> 3;
        const int g    = lane >> 2;
        const int tig  = lane & 3;
        const bool v0  = (g < rows_rem);
        const int t0_a = tw * 16 + 2 * tig;
        const int t0_b = t0_a + 8;
        const int tg_a = tw * 16 + g;
        const int tg_b = tg_a + 8;
        const bool has_b  = (tw * 16 + 8) < T;
        const bool odd_kw = (kw & 1) != 0;

        const uint8_t* const blk0 = sm.sw[cur][g] + kw * kQ8BlockWBytes;
        const float dw0   = v0 ? t2c_smem_fp16(blk0) : 0.0f;
        const float sc0_a = dw0 * ((t0_a     < T) ? t2c_smem_fp16(sm.sx[t0_a]     + kw * kBlockXBytes) : 0.0f);
        const float sc1_a = dw0 * ((t0_a + 1 < T) ? t2c_smem_fp16(sm.sx[t0_a + 1] + kw * kBlockXBytes) : 0.0f);
        const float sc0_b = has_b ? (dw0 * ((t0_b     < T) ? t2c_smem_fp16(sm.sx[t0_b]     + kw * kBlockXBytes) : 0.0f)) : 0.0f;
        const float sc1_b = has_b ? (dw0 * ((t0_b + 1 < T) ? t2c_smem_fp16(sm.sx[t0_b + 1] + kw * kBlockXBytes) : 0.0f)) : 0.0f;

        // Half 0: qs[0..15] -> sub-dots s=0 (qs[0..7]) and s=1 (qs[8..15])
        {
            const uint32_t a0 = v0
                ? (odd_kw ? t2c_ld32_odd(blk0, 2 + tig * 4) : t2c_ld32_even(blk0, tig))
                : 0u;
            const uint32_t a_lo = (tig < 2) ? a0 : 0u;
            const uint32_t a_hi = (tig >= 2) ? a0 : 0u;
            const uint32_t b_a = *reinterpret_cast<const uint32_t*>(sm.sx[tg_a] + kw * kBlockXBytes + 4 + tig * 4);
            int32_t d[2];
            t2c_mma_m8n8k16_z(d, a_lo, b_a);
            tmp_w[0][0] = __fmaf_rn(sc0_a, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[0][0]);
            tmp_w[0][1] = __fmaf_rn(sc1_a, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[0][1]);

            t2c_mma_m8n8k16_z(d, a_hi, b_a);
            tmp_w[1][0] = __fmaf_rn(sc0_a, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[1][0]);
            tmp_w[1][1] = __fmaf_rn(sc1_a, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[1][1]);

            if (has_b) {
                const uint32_t b_b = *reinterpret_cast<const uint32_t*>(sm.sx[tg_b] + kw * kBlockXBytes + 4 + tig * 4);
                t2c_mma_m8n8k16_z(d, a_lo, b_b);
                tmp_w[0][2] = __fmaf_rn(sc0_b, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[0][2]);
                tmp_w[0][3] = __fmaf_rn(sc1_b, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[0][3]);

                t2c_mma_m8n8k16_z(d, a_hi, b_b);
                tmp_w[1][2] = __fmaf_rn(sc0_b, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[1][2]);
                tmp_w[1][3] = __fmaf_rn(sc1_b, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[1][3]);
            }
        }

        // Half 1: qs[16..31] -> sub-dots s=2 (qs[16..23]) and s=3 (qs[24..31])
        {
            const uint32_t a0 = v0
                ? (odd_kw ? t2c_ld32_odd(blk0, 18 + tig * 4) : t2c_ld32_even(blk0, 4 + tig))
                : 0u;
            const uint32_t a_lo = (tig < 2) ? a0 : 0u;
            const uint32_t a_hi = (tig >= 2) ? a0 : 0u;
            const uint32_t b_a = *reinterpret_cast<const uint32_t*>(sm.sx[tg_a] + kw * kBlockXBytes + 20 + tig * 4);
            int32_t d[2];
            t2c_mma_m8n8k16_z(d, a_lo, b_a);
            tmp_w[2][0] = __fmaf_rn(sc0_a, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[2][0]);
            tmp_w[2][1] = __fmaf_rn(sc1_a, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[2][1]);

            t2c_mma_m8n8k16_z(d, a_hi, b_a);
            tmp_w[3][0] = __fmaf_rn(sc0_a, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[3][0]);
            tmp_w[3][1] = __fmaf_rn(sc1_a, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[3][1]);

            if (has_b) {
                const uint32_t b_b = *reinterpret_cast<const uint32_t*>(sm.sx[tg_b] + kw * kBlockXBytes + 20 + tig * 4);
                t2c_mma_m8n8k16_z(d, a_lo, b_b);
                tmp_w[2][2] = __fmaf_rn(sc0_b, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[2][2]);
                tmp_w[2][3] = __fmaf_rn(sc1_b, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[2][3]);

                t2c_mma_m8n8k16_z(d, a_hi, b_b);
                tmp_w[3][2] = __fmaf_rn(sc0_b, t2c_i2f_small(d[0] + kT32I2fMagic), tmp_w[3][2]);
                tmp_w[3][3] = __fmaf_rn(sc1_b, t2c_i2f_small(d[1] + kT32I2fMagic), tmp_w[3][3]);
            }
        }

        if (is_last) {
            if (chunk_warp(chunk) == 0) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    sm.sum[kw][s][t0_a][g]     = tmp_w[s][0];
                    sm.sum[kw][s][t0_a + 1][g] = tmp_w[s][1];
                }
                if (has_b) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        sm.sum[kw][s][t0_b][g]     = tmp_w[s][2];
                        sm.sum[kw][s][t0_b + 1][g] = tmp_w[s][3];
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    sm.sum[kw][s][t0_a][g]     = __fadd_rn(sm.sum[kw][s][t0_a][g],     tmp_w[s][0]);
                    sm.sum[kw][s][t0_a + 1][g] = __fadd_rn(sm.sum[kw][s][t0_a + 1][g], tmp_w[s][1]);
                }
                if (has_b) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        sm.sum[kw][s][t0_b][g]     = __fadd_rn(sm.sum[kw][s][t0_b][g],     tmp_w[s][2]);
                        sm.sum[kw][s][t0_b + 1][g] = __fadd_rn(sm.sum[kw][s][t0_b + 1][g], tmp_w[s][3]);
                    }
                }
            }
        }
        chunk = nxt;
        __syncthreads();
    }

    // Preserve exact -0.0f -> +0.0f canonicalization for chunks < 4 (e.g. K=256/512).
    if (chunks < 4) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int kw   = warp & 7;
        const int tw   = warp >> 3;
        const int g    = lane >> 2;
        const int tig  = lane & 3;
        const int t0_a = tw * 16 + 2 * tig;
        const int t0_b = t0_a + 8;
        const bool has_b = (tw * 16 + 8) < T;
        for (int wr = chunks; wr < 4; ++wr) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                sm.sum[kw][s][t0_a][g]     = __fadd_rn(sm.sum[kw][s][t0_a][g],     0.0f);
                sm.sum[kw][s][t0_a + 1][g] = __fadd_rn(sm.sum[kw][s][t0_a + 1][g], 0.0f);
                if (has_b) {
                    sm.sum[kw][s][t0_b][g]     = __fadd_rn(sm.sum[kw][s][t0_b][g],     0.0f);
                    sm.sum[kw][s][t0_b + 1][g] = __fadd_rn(sm.sum[kw][s][t0_b + 1][g], 0.0f);
                }
            }
        }
        __syncthreads();
    }

    // Single-pass exact XOR-butterfly epilogue from sm.sum[8][4][32][8] (0 bank conflicts).
    if (tid < 256) {
        const int bxi = static_cast<int>(blockIdx.x);
        float* y = y0;
        int n_out = n0;
        int m0 = bxi * kTileRows;
        if (bxi >= b1) {
            y = y2; n_out = n2; m0 = (bxi - b1) * kTileRows;
        } else if (bxi >= b0) {
            y = y1; n_out = n1; m0 = (bxi - b0) * kTileRows;
        }
        const int erow = tid & 7;
        const int ecol = tid >> 3;
        const int row  = m0 + erow;
        if (ecol < T && row < n_out) {
            auto red_s = [&](int s) {
                return __fadd_rn(
                    __fadd_rn(__fadd_rn(sm.sum[0][s][ecol][erow], sm.sum[4][s][ecol][erow]),
                              __fadd_rn(sm.sum[2][s][ecol][erow], sm.sum[6][s][ecol][erow])),
                    __fadd_rn(__fadd_rn(sm.sum[1][s][ecol][erow], sm.sum[5][s][ecol][erow]),
                              __fadd_rn(sm.sum[3][s][ecol][erow], sm.sum[7][s][ecol][erow])));
            };
            const float c0 = red_s(0);
            const float c1 = red_s(1);
            const float c2 = red_s(2);
            const float c3 = red_s(3);
            y[static_cast<size_t>(ecol) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] =
                __fadd_rn(__fadd_rn(c0, c2), __fadd_rn(c1, c3));
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) b0;
    (void) w1; (void) y1; (void) n1; (void) b1;
    (void) w2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

// ============================================================================
// Kernel 2: True 2-CTA/SM 512t 0-ULP Q6_K Single-Matrix Exact T=17..32
// ============================================================================
__global__ void __launch_bounds__(strata::kernels::t32_dense_exact::kThreads, 2)
q6k_tc_exact_w32_2cta_kernel(const uint8_t* __restrict__ weights,
                             const T32Q81Block* xq_,
                             float* y_,
                             int n_in,
                             int n_out,
                             int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace strata::kernels::t32_dense_exact;

    // 3,840 + 9,728 + 32,768 = 46,336 B (+1K rsv = 47,360 B <= 48 KiB; 2x = 94,720 B <= 99 KiB).
    __shared__ struct {
        alignas(16) uint8_t sw[2][kTileRows][kQ6SmemWStride];        //  3,840 B
        alignas(16) uint8_t sx[kTileCols][kSmemXStride];             //  9,728 B
        alignas(16) float   sum[kWarpsK][4][kTileCols][kTileRows];   // 32,768 B
    } sm;
    static_assert(sizeof(sm) == 46336u, "Q6_K 2-CTA SMEM must be 46,336 B");
    static_assert(sizeof(sm) + 1024u <= 49152u, "Q6_K 2-CTA SMEM must fit 48 KiB static limit");
    static_assert(2u * (sizeof(sm) + 1024u) <= 101376u, "Q6_K 2-CTA SMEM must fit 2 CTAs/SM");

    const int tid    = static_cast<int>(threadIdx.x);
    const int m0     = static_cast<int>(blockIdx.x) * kTileRows;
    const int chunks = n_in >> 8;

    auto issue_w = [&](int c, int slot) {
        if (tid < kQ6StageWCount) {
            const uintptr_t w_lo   = reinterpret_cast<uintptr_t>(weights);
            const size_t w_rbytes  = static_cast<size_t>(chunks) * kQ6BlockWBytes;
            const uintptr_t w_hi   = w_lo + static_cast<size_t>(n_out) * w_rbytes;
            const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);
            const int w_row = tid / kQ6StageWU4;
            const int w_seg = tid - w_row * kQ6StageWU4;
            const bool w_ok = (m0 + w_row) < n_out;
            const uintptr_t raw = w_lo + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * w_rbytes +
                                  static_cast<size_t>(c) * kQ6BlockWBytes;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr   = base16 + static_cast<size_t>(w_seg * 16);
            const bool full16 = w_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const unsigned sm_a = static_cast<unsigned>(__cvta_generic_to_shared(&sm.sw[slot][w_row][w_seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_a), "l"(src), "r"(full16 ? 16 : 0) : "memory");
        }
    };

    issue_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    strata::kernels::pdl_wait();
    strata::kernels::pdl_trigger();

    const uint8_t* STRATA_PDL_RESTRICT x_bytes = reinterpret_cast<const uint8_t*>(xq_);

    auto issue_x = [&](int c) {
        const size_t x_rbytes = static_cast<size_t>(chunks) * kChunkXBytes;
        const size_t c_off = static_cast<size_t>(c) * kChunkXBytes;
        {
            const int tk  = tid / kChunkXU4;
            const int seg = tid - tk * kChunkXU4;
            const bool ok = (tk < T);
            const uint8_t* src = ok
                ? (x_bytes + static_cast<size_t>(tk) * x_rbytes + c_off + static_cast<size_t>(seg) * 16u)
                : x_bytes;
            const unsigned sm_a = static_cast<unsigned>(__cvta_generic_to_shared(&sm.sx[tk][seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_a), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if (tid < (kStageXTotal - kThreads)) {
            const int idx = tid + kThreads;
            const int tk  = idx / kChunkXU4;
            const int seg = idx - tk * kChunkXU4;
            const bool ok = (tk < T);
            const uint8_t* src = ok
                ? (x_bytes + static_cast<size_t>(tk) * x_rbytes + c_off + static_cast<size_t>(seg) * 16u)
                : x_bytes;
            const unsigned sm_a = static_cast<unsigned>(__cvta_generic_to_shared(&sm.sx[tk][seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_a), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
    };

    float tmp_w[4][4];
#pragma unroll
    for (int w4 = 0; w4 < 4; ++w4) {
        tmp_w[w4][0] = 0.0f; tmp_w[w4][1] = 0.0f;
        tmp_w[w4][2] = 0.0f; tmp_w[w4][3] = 0.0f;
    }

    int chunk = 0;
#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        const int cur = step & 1;
        const bool is_first_it = chunk_is_first_it(chunk);
        const bool is_last_it  = chunk_is_last_it(chunk, chunks);
        const int nxt_chunk    = next_chunk(chunk, chunks);

        issue_x(chunk);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");

        // Exact zero-OOB scalar boundary fixup for unaligned 2B Q6_K head/tail edges (cold path).
        if (tid < kQ6StageWCount && (chunk == 0 || chunk == chunks - 1)) {
            const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
            if (((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + kTileRows >= n_out)) {
                const int w_row = tid / kQ6StageWU4;
                if ((m0 + w_row) < n_out) {
                    const int w_seg = tid - w_row * kQ6StageWU4;
                    const size_t w_rbytes = static_cast<size_t>(chunks) * kQ6BlockWBytes;
                    const uintptr_t w_hi  = w_lo + static_cast<size_t>(n_out) * w_rbytes;
                    const uintptr_t raw   = w_lo + static_cast<size_t>(m0 + w_row) * w_rbytes +
                                            static_cast<size_t>(chunk) * kQ6BlockWBytes;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr   = base16 + static_cast<size_t>(w_seg * 16);
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = (addr > raw) ? addr : raw;
                        const uintptr_t hi = (addr + 16u < raw + kQ6BlockWBytes)
                                                 ? (addr + 16u)
                                                 : (raw + kQ6BlockWBytes);
                        for (uintptr_t p = lo; p < hi; ++p) {
                            sm.sw[cur][w_row][static_cast<int>(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (step + 1 < chunks) {
            issue_w(nxt_chunk, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        if (is_first_it) {
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                tmp_w[w4][0] = 0.0f; tmp_w[w4][1] = 0.0f;
                tmp_w[w4][2] = 0.0f; tmp_w[w4][3] = 0.0f;
            }
        }

        // Recompute compact kw/lane coordinates inline -> zero Q6KwCoords GPRs live across staging.
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int kw   = warp & 7;
        const int tw   = warp >> 3;
        const int g    = lane >> 2;
        const int tig  = lane & 3;
        const int n_q6   = kw >> 2;
        const int sub32  = (kw >> 1) & 1;
        const int half16 = kw & 1;
        const int b0_x   = 4 * n_q6 + sub32;
        const int b1_x   = b0_x + 2;
        const int r0     = m0 + g;
        const bool v0    = (r0 < n_out);

        float d0 = 0.0f;
        int sc0_r0 = 0, sc1_r0 = 0;
        uint32_t a0_r0 = 0u, a1_r0 = 0u;
        if (v0) {
            const uintptr_t w_lo  = reinterpret_cast<uintptr_t>(weights);
            const size_t w_rbytes = static_cast<size_t>(chunks) * kQ6BlockWBytes;
            const uint32_t off0   = static_cast<uint32_t>(
                (w_lo + static_cast<size_t>(r0) * w_rbytes + static_cast<size_t>(chunk) * kQ6BlockWBytes) & 15u);
            const uint8_t* const blk = &sm.sw[cur][g][off0];
            d0 = t2c_smem_fp16(blk + 208u);
            const int sc0_idx = 8 * n_q6 + 2 * sub32 + half16;
            sc0_r0 = static_cast<int>(static_cast<int8_t>(blk[192u + sc0_idx]));
            sc1_r0 = static_cast<int>(static_cast<int8_t>(blk[196u + sc0_idx]));
            const uint32_t ql0 = t2c_smem_ld32_b2(blk + static_cast<uint32_t>(16 * kw + tig * 4));
            const uint32_t qh0 = t2c_smem_ld32_b2(
                blk + static_cast<uint32_t>(128 + 32 * n_q6 + 16 * half16 + tig * 4)) >> (2 * sub32);
            a0_r0 = t2c_q6_sub32((ql0 & 0x0f0f0f0fu) | ((qh0 << 4) & 0x30303030u));
            a1_r0 = t2c_q6_sub32(((ql0 >> 4) & 0x0f0f0f0fu) | (qh0 & 0x30303030u));
        }

        const int t0_a = tw * 16 + 2 * tig;
        const int t0_b = t0_a + 8;
        const int tg_a = tw * 16 + g;
        const int tg_b = tg_a + 8;
        const bool has_b = (tw * 16 + 8) < T;
        const int xq_off0 = b0_x * kBlockXBytes + 4 + half16 * 16 + tig * 4;
        const int xq_off1 = b1_x * kBlockXBytes + 4 + half16 * 16 + tig * 4;

        // Scope tile A then tile B so d8/xb live ranges never overlap (cuts peak live GPRs by 6).
        // Uniform warp-level has_b guard skips dead tile B MMAs/SMEM for tw==1 on T=17..24.
        {
            const float d8_00a = (t0_a     < T) ? t2c_smem_fp16(&sm.sx[t0_a][b0_x * kBlockXBytes])     : 0.0f;
            const float d8_01a = (t0_a + 1 < T) ? t2c_smem_fp16(&sm.sx[t0_a + 1][b0_x * kBlockXBytes]) : 0.0f;
            const float d8_10a = (t0_a     < T) ? t2c_smem_fp16(&sm.sx[t0_a][b1_x * kBlockXBytes])     : 0.0f;
            const float d8_11a = (t0_a + 1 < T) ? t2c_smem_fp16(&sm.sx[t0_a + 1][b1_x * kBlockXBytes]) : 0.0f;
            const uint32_t xb0_a = *reinterpret_cast<const uint32_t*>(&sm.sx[tg_a][xq_off0]);
            const uint32_t xb1_a = *reinterpret_cast<const uint32_t*>(&sm.sx[tg_a][xq_off1]);
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                int32_t dp[2];
                t2c_mma_m8n8k16_z(dp, a0_r0, (tig == w4) ? xb0_a : 0u);
                float s0a = __fmaf_rn(d8_00a, t2c_i2f_small(dp[0] * sc0_r0 + kT32I2fMagic), 0.0f);
                float s1a = __fmaf_rn(d8_01a, t2c_i2f_small(dp[1] * sc0_r0 + kT32I2fMagic), 0.0f);
                t2c_mma_m8n8k16_z(dp, a1_r0, (tig == w4) ? xb1_a : 0u);
                s0a = __fmaf_rn(d8_10a, t2c_i2f_small(dp[0] * sc1_r0 + kT32I2fMagic), s0a);
                s1a = __fmaf_rn(d8_11a, t2c_i2f_small(dp[1] * sc1_r0 + kT32I2fMagic), s1a);
                tmp_w[w4][0] = __fmaf_rn(d0, s0a, tmp_w[w4][0]);
                tmp_w[w4][1] = __fmaf_rn(d0, s1a, tmp_w[w4][1]);
            }
        }
        if (has_b) {
            const float d8_00b = (t0_b     < T) ? t2c_smem_fp16(&sm.sx[t0_b][b0_x * kBlockXBytes])     : 0.0f;
            const float d8_01b = (t0_b + 1 < T) ? t2c_smem_fp16(&sm.sx[t0_b + 1][b0_x * kBlockXBytes]) : 0.0f;
            const float d8_10b = (t0_b     < T) ? t2c_smem_fp16(&sm.sx[t0_b][b1_x * kBlockXBytes])     : 0.0f;
            const float d8_11b = (t0_b + 1 < T) ? t2c_smem_fp16(&sm.sx[t0_b + 1][b1_x * kBlockXBytes]) : 0.0f;
            const uint32_t xb0_b = *reinterpret_cast<const uint32_t*>(&sm.sx[tg_b][xq_off0]);
            const uint32_t xb1_b = *reinterpret_cast<const uint32_t*>(&sm.sx[tg_b][xq_off1]);
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                int32_t dp[2];
                t2c_mma_m8n8k16_z(dp, a0_r0, (tig == w4) ? xb0_b : 0u);
                float s0b = __fmaf_rn(d8_00b, t2c_i2f_small(dp[0] * sc0_r0 + kT32I2fMagic), 0.0f);
                float s1b = __fmaf_rn(d8_01b, t2c_i2f_small(dp[1] * sc0_r0 + kT32I2fMagic), 0.0f);
                t2c_mma_m8n8k16_z(dp, a1_r0, (tig == w4) ? xb1_b : 0u);
                s0b = __fmaf_rn(d8_10b, t2c_i2f_small(dp[0] * sc1_r0 + kT32I2fMagic), s0b);
                s1b = __fmaf_rn(d8_11b, t2c_i2f_small(dp[1] * sc1_r0 + kT32I2fMagic), s1b);
                tmp_w[w4][2] = __fmaf_rn(d0, s0b, tmp_w[w4][2]);
                tmp_w[w4][3] = __fmaf_rn(d0, s1b, tmp_w[w4][3]);
            }
        }

        if (is_last_it) {
            if (chunk_warp(chunk) == 0) {
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    sm.sum[kw][w4][t0_a][g]     = tmp_w[w4][0];
                    sm.sum[kw][w4][t0_a + 1][g] = tmp_w[w4][1];
                }
                if (has_b) {
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        sm.sum[kw][w4][t0_b][g]     = tmp_w[w4][2];
                        sm.sum[kw][w4][t0_b + 1][g] = tmp_w[w4][3];
                    }
                }
            } else {
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    sm.sum[kw][w4][t0_a][g]     = __fadd_rn(sm.sum[kw][w4][t0_a][g],     tmp_w[w4][0]);
                    sm.sum[kw][w4][t0_a + 1][g] = __fadd_rn(sm.sum[kw][w4][t0_a + 1][g], tmp_w[w4][1]);
                }
                if (has_b) {
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        sm.sum[kw][w4][t0_b][g]     = __fadd_rn(sm.sum[kw][w4][t0_b][g],     tmp_w[w4][2]);
                        sm.sum[kw][w4][t0_b + 1][g] = __fadd_rn(sm.sum[kw][w4][t0_b + 1][g], tmp_w[w4][3]);
                    }
                }
            }
        }
        chunk = nxt_chunk;
        __syncthreads();
    }

    // Preserve exact -0.0f -> +0.0f canonicalization for chunks < 4.
    if (chunks < 4) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int kw   = warp & 7;
        const int tw   = warp >> 3;
        const int g    = lane >> 2;
        const int tig  = lane & 3;
        const int t0_a = tw * 16 + 2 * tig;
        const int t0_b = t0_a + 8;
        const bool has_b = (tw * 16 + 8) < T;
        for (int wr = chunks; wr < 4; ++wr) {
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                sm.sum[kw][w4][t0_a][g]     = __fadd_rn(sm.sum[kw][w4][t0_a][g],     0.0f);
                sm.sum[kw][w4][t0_a + 1][g] = __fadd_rn(sm.sum[kw][w4][t0_a + 1][g], 0.0f);
                if (has_b) {
                    sm.sum[kw][w4][t0_b][g]     = __fadd_rn(sm.sum[kw][w4][t0_b][g],     0.0f);
                    sm.sum[kw][w4][t0_b + 1][g] = __fadd_rn(sm.sum[kw][w4][t0_b + 1][g], 0.0f);
                }
            }
        }
        __syncthreads();
    }

    // Single-pass exact XOR-butterfly tree reduction from sm.sum[8][4][32][8] (0 bank conflicts).
    if (tid < 256) {
        const int erow = tid & 7;
        const int ecol = tid >> 3;
        const int row  = m0 + erow;
        if (ecol < T && row < n_out) {
            auto red_w4 = [&](int w4) {
                return __fadd_rn(
                    __fadd_rn(__fadd_rn(sm.sum[0][w4][ecol][erow], sm.sum[4][w4][ecol][erow]),
                              __fadd_rn(sm.sum[2][w4][ecol][erow], sm.sum[6][w4][ecol][erow])),
                    __fadd_rn(__fadd_rn(sm.sum[1][w4][ecol][erow], sm.sum[5][w4][ecol][erow]),
                              __fadd_rn(sm.sum[3][w4][ecol][erow], sm.sum[7][w4][ecol][erow])));
            };
            const float s02 = __fadd_rn(red_w4(0), red_w4(2));
            const float s13 = __fadd_rn(red_w4(1), red_w4(3));
            y_[static_cast<size_t>(ecol) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] =
                __fadd_rn(s02, s13);
        }
    }
#else
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

std::atomic<int> g_t32_2cta_carveout[64]{};

bool t32_2cta_set_carveout_current_dev(int dev) noexcept {
    const cudaError_t e0 = cudaFuncSetAttribute(
        q8_0_tc_exact_w32_2cta_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    const cudaError_t e1 = cudaFuncSetAttribute(
        q6k_tc_exact_w32_2cta_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e0 == cudaSuccess && e1 == cudaSuccess) {
        g_t32_2cta_carveout[dev].store(1, std::memory_order_release);
        return true;
    }
    (void) cudaGetLastError();
    return false;
}

bool t32_2cta_device_ready(cudaStream_t stream, int& dev_out) noexcept {
    dev_out = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64]{};
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, q8_0_tc_exact_w32_2cta_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa1, q6k_tc_exact_w32_2cta_kernel) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cap = ok ? 1 : -1;
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;

    // Mandatory PreferredSharedMemoryCarveout=100 for 2 CTAs/SM (~95 KiB <= 99 KiB on sm_86/sm_89).
    // verifier_on_init_agx pre-warms carveout=100 strictly outside CUDA Graph capture; keep
    // cudaStreamCaptureModeRelaxed here as defense-in-depth so any edge caller inside capture
    // never drops to 1 CTA/SM or poisons capture state.
    if (g_t32_2cta_carveout[dev].load(std::memory_order_acquire) == 0) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool non_capturing =
            (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone);
        if (!non_capturing) (void) cudaGetLastError();
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        const bool ok = t32_2cta_set_carveout_current_dev(dev);
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        if (!ok && non_capturing) {
            g_t32_2cta_carveout[dev].store(-1, std::memory_order_release);
        }
    }
    dev_out = dev;
    return true;
}

constexpr int      kT32PtrCacheMaxDevs = 16;
constexpr uint32_t kT32PtrCacheSets    = 512u;
constexpr uint32_t kT32PtrCacheWays    = 4u;

struct alignas(32) T32PtrCacheSet {
    std::atomic<std::uintptr_t> addr[kT32PtrCacheWays];
};

bool t32_2cta_ptr_local_vram_query(const void* ptr, int dev) noexcept {
    cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
    cudaPointerAttributes pattr{};
    const cudaError_t err = cudaPointerGetAttributes(&pattr, ptr);
    const bool ok = (err == cudaSuccess) && (pattr.type == cudaMemoryTypeDevice) && (pattr.device == dev);
    if (err != cudaSuccess) (void) cudaGetLastError();
    if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
    return ok;
}

bool t32_2cta_ptr_local_vram(const void* ptr, int dev) noexcept {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    if (addr == 0u || dev < 0) return false;
    if (dev >= kT32PtrCacheMaxDevs) {
        return t32_2cta_ptr_local_vram_query(ptr, dev);
    }

    static T32PtrCacheSet g_cache[kT32PtrCacheMaxDevs][kT32PtrCacheSets]{};
    static std::atomic<uint32_t> g_rr[kT32PtrCacheMaxDevs]{};

    const uint32_t set_idx =
        static_cast<uint32_t>((static_cast<uint64_t>(addr) * 0x9E3779B97F4A7C15ull) >> 55) & (kT32PtrCacheSets - 1u);
    auto& set = g_cache[dev][set_idx];
    uint32_t empty_way = kT32PtrCacheWays;
    for (uint32_t w = 0u; w < kT32PtrCacheWays; ++w) {
        const std::uintptr_t cur = set.addr[w].load(std::memory_order_relaxed);
        if (cur == addr) return true;
        if (cur == 0u && empty_way == kT32PtrCacheWays) empty_way = w;
    }

    if (!t32_2cta_ptr_local_vram_query(ptr, dev)) return false;

    const uint32_t slot = (empty_way < kT32PtrCacheWays)
                              ? empty_way
                              : (g_rr[dev].fetch_add(1u, std::memory_order_relaxed) & (kT32PtrCacheWays - 1u));
    set.addr[slot].store(addr, std::memory_order_relaxed);
    return true;
}

}  // namespace

void prewarm_t32_dense_2cta_carveout(int dev) noexcept {
    if (dev < 0 || dev >= 64 || !strata::agx::t32_dense_2cta_enabled()) return;
    if (g_t32_2cta_carveout[dev].load(std::memory_order_acquire) != 0) return;
    int prev_dev = -1;
    bool restore_dev = false;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    } else if (prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        restore_dev = true;
    }
    if (!t32_2cta_set_carveout_current_dev(dev)) {
        g_t32_2cta_carveout[dev].store(-1, std::memory_order_release);
    }
    if (restore_dev) {
        if (cudaSetDevice(prev_dev) != cudaSuccess) (void) cudaGetLastError();
    }
}

bool try_t32_dense_2cta_q8_multi_agx(bool eligible_gate,
                                     const void* x_q8_1, int n_in, int ncols,
                                     const void* w0, float* y0, int n0,
                                     const void* w1, float* y1, int n1,
                                     const void* w2, float* y2, int n2,
                                     void* stream) noexcept {
    if (!eligible_gate || !strata::agx::t32_dense_2cta_enabled()) return false;
    using namespace strata::kernels::t32_dense_exact;
    if (!eligible_q8_multi(
            1, true, n_in, ncols, kMaxCols,
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(w0), reinterpret_cast<std::uintptr_t>(y0), n0,
            reinterpret_cast<std::uintptr_t>(w1), reinterpret_cast<std::uintptr_t>(y1), n1,
            reinterpret_cast<std::uintptr_t>(w2), reinterpret_cast<std::uintptr_t>(y2), n2)) {
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!t32_2cta_device_ready(cs, dev)) return false;
    if (!t32_2cta_ptr_local_vram(x_q8_1, dev) || !t32_2cta_ptr_local_vram(w0, dev)) return false;
    if (n1 > 0 && !t32_2cta_ptr_local_vram(w1, dev)) return false;
    if (n2 > 0 && !t32_2cta_ptr_local_vram(w2, dev)) return false;

    const MultiGrid mg = compute_multi_grid(n0, n1, n2);
    if (mg.total <= 0) return false;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] t32_dense_2cta: active (dev=%d, type=8, T=%d)\n", dev, ncols);
    }

    strata::kernels::launch_pdl(
        q8_0_tc_exact_w32_2cta_kernel,
        dim3(static_cast<unsigned>(mg.total)),
        dim3(static_cast<unsigned>(kThreads)), 0, cs,
        static_cast<const uint8_t*>(w0), y0, n0, mg.b0,
        static_cast<const uint8_t*>(w1), y1, n1, mg.b1,
        static_cast<const uint8_t*>(w2), y2, n2,
        static_cast<const T32Q81Block*>(x_q8_1), n_in, ncols);
    return cudaGetLastError() == cudaSuccess;
}

bool try_t32_dense_2cta_q6_single_agx(bool eligible_gate,
                                      const void* weights,
                                      const void* x_q8_1,
                                      float* y,
                                      int n_in, int n_out, int ncols,
                                      void* stream) noexcept {
    if (!eligible_gate || !strata::agx::t32_dense_2cta_enabled()) return false;
    using namespace strata::kernels::t32_dense_exact;
    if (!eligible_q6_single(
            1, true, n_in, n_out, ncols, kMaxCols,
            reinterpret_cast<std::uintptr_t>(weights),
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(y))) {
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!t32_2cta_device_ready(cs, dev)) return false;
    if (!t32_2cta_ptr_local_vram(weights, dev) || !t32_2cta_ptr_local_vram(x_q8_1, dev)) return false;

    // For K=2048 at T=17..18 (exact 3x6=18 balance) or large Q6_K LM heads (N>=16384, L2::evict_first),
    // the 2-CTA/SM single-slab nospill kernel is 35-40% faster than 8-barrier TC staging at 0-ULP.
    if (n_in == 2048 && (ncols <= 18 || n_out >= 16384)) {
        if (strata::agx::try_dense_exact_nospill_cuda_agx(
                kTypeQ6_K, weights, x_q8_1, y, n_in, n_out, ncols, stream, /*force_enable=*/true)) {
            return true;
        }
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] t32_dense_2cta: active (dev=%d, type=14, T=%d)\n", dev, ncols);
    }

    const unsigned grid_x = static_cast<unsigned>((static_cast<size_t>(n_out) + kTileRows - 1u) / kTileRows);
    strata::kernels::launch_pdl(
        q6k_tc_exact_w32_2cta_kernel,
        dim3(grid_x),
        dim3(static_cast<unsigned>(kThreads)), 0, cs,
        static_cast<const uint8_t*>(weights),
        static_cast<const T32Q81Block*>(x_q8_1), y, n_in, n_out, ncols);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
