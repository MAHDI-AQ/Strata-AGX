// src/agx/cuda/dense_q6k_exact_agx.cu - 0-spill, 0.000000-ULP Q6_K (K=2048, T=9..32) and Q8_0
// exact dense MMVQ sidecar kernels for sm_86 & sm_89 (STRATA_DENSE_Q6K_NOSPILL=1, default 0).
//
// Compiled WITHOUT --use_fast_math to guarantee bitwise identical (memcmp == 0) output vs upstream
// dense_i8_tc_q6k_exact_k2048_kernel and dense_i8_tc_q8_exact_swiz_kernel while eliminating every
// 32B/48B/80B local-stack spill:
//   - Q6_K T=9..16:  RW=4, TW=2, NT=8 (256 thr, 2+ CTAs/SM, 8 rows/CTA, 0 spills, L2::evict_first).
//   - Q6_K T=17..18: RW=4, TW=3, NT=6 (384 thr, 2 CTAs/SM, 8 rows/CTA, 100% balanced 6/6/6 tok/warp, 0 spills).
//   - Q6_K T=19..24: RW=4, TW=3, NT=8 (384 thr, 2 CTAs/SM, 8 rows/CTA, 0 idle token warps, 0 spills).
//   - Q6_K T=25..32: RW=2, TW=4, NT=8 (256 thr, 2+ CTAs/SM, 4 rows/CTA, single weight pass, 0 spills).
//     Replaces 64-bit row_p[RPW] with uint32_t SMEM offsets + packs 4 signed int8 scales into 1 uint32_t
//     unpacked via 1-cycle PTX prmt.b32 sign-replicate (0x8880/0x9991/0xAAA2/0xBBB3).
//   - Q8_0 T=9..128 (KMODE=1,2): TW=1, NTILES=2 (grid_t=(T+15)/16, 256 thr, 2 CTAs/SM, 0 spills).
//   - Q8_0 KMODE=0 (chunks > 4 && chunks != 8): TW=1, NTILES=1 (grid_t=(T+7)/8, 32 floats total, 0 spills).

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::agx {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;

struct alignas(4) ExactQ81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(ExactQ81Block) == 36, "ExactQ81Block must match 36B block_q8_1");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ uint64_t dq_l2_w_pol(bool use_ef) {
    (void) use_ef;
    return 0ull;
}

__device__ __forceinline__ void dq_cp16_ef(void* dst_smem, const void* src_glob, int z_bytes, uint64_t pol) {
    (void) pol;
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    // Dossier Trap #2: NEVER emit .L2::cache_hint on cp.async.cg (triggers CUDA 715 illegal instruction on sm_89).
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ float dq_smem_ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t dq_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

__device__ __forceinline__ float dq_i2f_small(int p) {
    return __int_as_float(p + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ int dq_q6k_sub32_bytes(int x) {
    return (x + 0x60606060) ^ 0x80808080;
}

template <int BYTE_IDX>
__device__ __forceinline__ int dq_sext_i8_prmt(uint32_t packed) {
    constexpr uint32_t kSel = (BYTE_IDX == 0) ? 0x8880u : (BYTE_IDX == 1) ? 0x9991u
                            : (BYTE_IDX == 2) ? 0xAAA2u : 0xBBB3u;
    int out;
    asm("prmt.b32 %0, %1, 0, %2;\n" : "=r"(out) : "r"(packed), "r"(kSel));
    return out;
}

__device__ __forceinline__ void dq_mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
}

#endif  // __CUDA_ARCH__ >= 800

// 0-spill, 0.000000-ULP Q6_K K=2048 2-CTA/SM kernel for T=9..32:
//   - T=9..16:  <4, 2, 8, 2> (256t, 8 rows/CTA, 2+ CTAs/SM)
//   - T=17..18: <4, 3, 6, 2> (384t, 8 rows/CTA, 2 CTAs/SM, exact 3x6=18 token balance)
//   - T=19..24: <4, 3, 8, 2> (384t, 8 rows/CTA, 2 CTAs/SM, 0 idle token warps)
//   - T=25..32: <2, 4, 8, 2> (256t, 4 rows/CTA, 2+ CTAs/SM, single weight pass)
template <int RW, int TW, int NT, int MIN_CTA>
__global__ void __launch_bounds__(RW * TW * 32, MIN_CTA)
dense_q6k_exact_k2048_nospill_kernel(const uint8_t* __restrict__ weights,
                                     const ExactQ81Block* __restrict__ xq,
                                     float* __restrict__ y,
                                     int n_out, int T, bool use_ef) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = RW * TW * 32;
    constexpr int RPW = 2;
    constexpr int ROWS = RW * RPW;
    constexpr size_t kRowBytes = 8u * 210u;   // 1,680 B
    constexpr int kSlabBytes = 1696;          // 106 x 16 B covers any 2B-aligned 1,680 B row

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int iqs  = tid & 31;
    const int rw   = warp / TW;
    const int tw   = warp % TW;
    const int tok_base = static_cast<int>(blockIdx.y) * (TW * NT) + tw * NT;
    const int m0   = static_cast<int>(blockIdx.x) * ROWS;

    const uintptr_t w_lo   = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi   = w_lo + static_cast<size_t>(n_out) * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);
    const uint64_t ef_pol  = dq_l2_w_pol(use_ef);

    __shared__ alignas(16) uint8_t sw[ROWS][kSlabBytes];  // 13,568 B

    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + ROWS >= n_out);
    for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
        const int sr  = idx / 106;
        const int seg = idx - sr * 106;
        const int gr  = m0 + sr;
        const bool ok = gr < n_out;
        const uintptr_t raw    = w_lo + static_cast<size_t>(ok ? gr : 0) * kRowBytes;
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr   = base16 + static_cast<size_t>(seg) * 16u;
        const bool full16      = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
        dq_cp16_ef(&sw[sr][seg * 16], reinterpret_cast<const void*>(full16 ? addr : safe16),
                   full16 ? 16 : 0, ef_pol);
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    if (__builtin_expect(tile_has_edge, 0)) {
        for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
            const int sr  = idx / 106;
            const int seg = idx - sr * 106;
            const int gr  = m0 + sr;
            if (gr < n_out) {
                const uintptr_t raw    = w_lo + static_cast<size_t>(gr) * kRowBytes;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr   = base16 + static_cast<size_t>(seg) * 16u;
                if ((addr < w_lo) || (addr + 16u > w_hi)) {
                    const uintptr_t lo = addr > raw ? addr : raw;
                    const uintptr_t hi = (addr + 16u) < (raw + kRowBytes) ? (addr + 16u) : (raw + kRowBytes);
                    for (uintptr_t p = lo; p < hi; ++p) {
                        sw[sr][static_cast<int>(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tok_base >= T) return;

    // Store compact uint32_t SMEM offsets instead of 64-bit pointers (saves 4 GPRs).
    const int wr_base = rw * RPW;
    uint32_t row_off[RPW];
    uint32_t row_ok_mask = 0u;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int sr = wr_base + r;
        const int gr = m0 + sr;
        const bool ok = (gr < n_out);
        if (ok) row_ok_mask |= (1u << r);
        const uint32_t align_off = static_cast<uint32_t>((w_lo + static_cast<size_t>(ok ? gr : 0) * kRowBytes) & 15u);
        row_off[r] = static_cast<uint32_t>(sr * kSlabBytes) + align_off;
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    const int b0 = 4 * n + qhalf;
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

    const uint8_t* const sw_flat = &sw[0][0];

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;
        int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
        float d0[RPW], d1[RPW];
        uint32_t sc_pk[RPW];  // 4 signed int8 scales packed into 1 uint32_t (saves 6 GPRs!)
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if ((row_ok_mask & (1u << r)) != 0u) {
                const uint8_t* const rp = sw_flat + row_off[r];
                const uint8_t* const blk0 = rp + kb0 * 210;
                const uint8_t* const blk1 = rp + kb1 * 210;
                d0[r] = dq_smem_ld_fp16_b2(blk0 + 208);
                d1[r] = dq_smem_ld_fp16_b2(blk1 + 208);
                const uint8_t* const sc0_p = blk0 + 192 + scale_off;
                const uint8_t* const sc1_p = blk1 + 192 + scale_off;
                sc_pk[r] = static_cast<uint32_t>(sc0_p[0]) |
                           (static_cast<uint32_t>(sc0_p[4]) << 8) |
                           (static_cast<uint32_t>(sc1_p[0]) << 16) |
                           (static_cast<uint32_t>(sc1_p[4]) << 24);
                const uint32_t vl0 = dq_smem_ld32_b2(blk0 + 4 * iqs);
                const uint32_t vh0 = dq_smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                w0a[r] = dq_q6k_sub32_bytes(static_cast<int>((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                w1a[r] = dq_q6k_sub32_bytes(static_cast<int>(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                const uint32_t vl1 = dq_smem_ld32_b2(blk1 + 4 * iqs);
                const uint32_t vh1 = dq_smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                w0b[r] = dq_q6k_sub32_bytes(static_cast<int>((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                w1b[r] = dq_q6k_sub32_bytes(static_cast<int>(((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
            } else {
                d0[r] = 0.0f; d1[r] = 0.0f; sc_pk[r] = 0u;
                w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
            }
        }

        const int xa0 = kb0 * 8 + b0;
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) {
            const int t = tok_base + lt;
            if (t < T) {
                const ExactQ81Block* const xt = xq + static_cast<size_t>(t) * 64u + xa0;
                float sw_p[RPW];
                {
                    const int x0a = __ldg(reinterpret_cast<const int*>(xt[0].qs) + w8);
                    const int x1a = __ldg(reinterpret_cast<const int*>(xt[2].qs) + w8);
                    const float dx0a = __low2float(__ldg(&xt[0].ds));
                    const float dx1a = __low2float(__ldg(&xt[2].ds));
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        float s0 = 0.0f;
                        s0 += dx0a * dq_i2f_small(__dp4a(w0a[r], x0a, 0) * dq_sext_i8_prmt<0>(sc_pk[r]));
                        s0 += dx1a * dq_i2f_small(__dp4a(w1a[r], x1a, 0) * dq_sext_i8_prmt<1>(sc_pk[r]));
                        sw_p[r] = 0.0f + d0[r] * s0;
                    }
                }
                {
                    const int x0b = __ldg(reinterpret_cast<const int*>(xt[32].qs) + w8);
                    const int x1b = __ldg(reinterpret_cast<const int*>(xt[34].qs) + w8);
                    const float dx0b = __low2float(__ldg(&xt[32].ds));
                    const float dx1b = __low2float(__ldg(&xt[34].ds));
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        float s1 = 0.0f;
                        s1 += dx0b * dq_i2f_small(__dp4a(w0b[r], x0b, 0) * dq_sext_i8_prmt<2>(sc_pk[r]));
                        s1 += dx1b * dq_i2f_small(__dp4a(w1b[r], x1b, 0) * dq_sext_i8_prmt<3>(sc_pk[r]));
                        float sw_v = sw_p[r];
                        sw_v += d1[r] * s1;
                        acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if ((row_ok_mask & (1u << r)) != 0u) {
            const int gr = m0 + wr_base + r;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int t = tok_base + lt;
                if (t < T) {
                    float v = acc[r][lt];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (iqs == 0) y[static_cast<size_t>(t) * static_cast<size_t>(n_out) + static_cast<size_t>(gr)] = v;
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T; (void) use_ef;
#endif
}

// 0-spill, 0.000000-ULP Q8_0 exact swiz kernel (TW=1, 256t, 2 CTAs/SM):
//   - KMODE=1 (chunks <= 4, NTILES=2 -> 16 tok/CTA)
//   - KMODE=2 (chunks == 8, NTILES=2 -> 16 tok/CTA)
//   - KMODE=0 (chunks > 4 && chunks != 8, NTILES=1 -> 8 tok/CTA: acc[4][1][4] + sw_w[4][1][4] = 32 floats -> 0 spills!)
template <int NTILES, int KMODE>
__global__ void __launch_bounds__(256, 2)
dense_q8_exact_nospill_kernel(const uint8_t* __restrict__ weights,
                              const ExactQ81Block* __restrict__ xq,
                              float* __restrict__ y,
                              int n_in, int n_out, int T, bool use_ef) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = 256;
    constexpr int BN = NTILES * 8;
    constexpr int XBUFS = (KMODE == 2) ? 2 : 1;

    const int blk_t0 = static_cast<int>(blockIdx.y) * BN;
    if (blk_t0 >= T) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int b8  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int g   = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3
    const int m0  = static_cast<int>(blockIdx.x) * 16;
    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (m0 + g + 8) < n_out;

    const int chunks = n_in >> 8;
    const int nb32   = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 272u;
    const int nw_act = (chunks < 4) ? chunks : 4;
    const uint64_t ef_pol = dq_l2_w_pol(use_ef);

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][16][272];
            alignas(16) uint4   xq4[XBUFS][BN * 16];
            alignas(16) __half  dx[XBUFS][8][BN];
        } k;
        struct {
            float red[8][BN][16];
            float sq4[4][BN][16];
        } r;
    } u;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = static_cast<size_t>(chunk) * 272u;
        const int w_row = tid >> 4;
        const int w_seg = tid & 15;
        const bool ok0 = (m0 + w_row) < n_out;
        const uint8_t* src0 = weights + static_cast<size_t>(ok0 ? (m0 + w_row) : 0) * rbytes + coff + static_cast<size_t>(w_seg) * 16u;
        dq_cp16_ef(&u.k.sw[slot][w_row][w_seg * 16], src0, ok0 ? 16 : 0, ef_pol);
        if (tid < 16) {
            const bool ok1 = (m0 + tid) < n_out;
            const uint8_t* src1 = weights + static_cast<size_t>(ok1 ? (m0 + tid) : 0) * rbytes + coff + 256u;
            dq_cp16_ef(&u.k.sw[slot][tid][256], src1, ok1 ? 16 : 0, ef_pol);
        }
    };

    auto stage_x = [&](int chunk, int xslot) {
        const int kb0 = chunk << 3;
        for (int idx = tid; idx < BN * 8; idx += kThreads) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const int bs = b ^ (tk & 7);
            const int t_glob = blk_t0 + tk;
            if (t_glob < T) {
                const ExactQ81Block& blk = xq[static_cast<size_t>(t_glob) * static_cast<size_t>(nb32) + static_cast<size_t>(kb0 + b)];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                u.k.dx[xslot][b][tk] = __low2half(blk.ds);
                u.k.xq4[xslot][tk * 16 + bs]     = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.k.dx[xslot][b][tk] = __ushort_as_half(0u);
                u.k.xq4[xslot][tk * 16 + bs]     = make_uint4(0u, 0u, 0u, 0u);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_a_q4 = [&](const uint8_t* blk0, const uint8_t* blk1, int q4, uint32_t& a0, uint32_t& a1) {
        a0 = 0u;
        a1 = 0u;
        if (tig < 2) {
            const int widx = q4 * 2 + tig;
            if (b8 & 1) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 2);
                a0 = v0 ? p0[widx] : 0u;
                a1 = v1 ? p1[widx] : 0u;
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                a0 = v0 ? __funnelshift_r(p0[widx], p0[widx + 1], 16) : 0u;
                a1 = v1 ? __funnelshift_r(p1[widx], p1[widx + 1], 16) : 0u;
            }
        }
    };

    float acc[4][NTILES][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[q4][nt][0] = 0.f; acc[q4][nt][1] = 0.f; acc[q4][nt][2] = 0.f; acc[q4][nt][3] = 0.f;
        }

    const int bs = b8 ^ g;

    if constexpr (KMODE == 1) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int w = 0; w < nw_act; ++w) {
            const int cur = w & 1;
            stage_x(w, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (w + 1 < nw_act) {
                stage_w(w + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
            const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
            const float dw0 = v0 ? dq_smem_ld_fp16_b2(blk0) : 0.0f;
            const float dw1 = v1 ? dq_smem_ld_fp16_b2(blk1) : 0.0f;
            const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                uint32_t a0, a1;
                load_a_q4(blk0, blk1, q4, a0, a1);
                const int q4_hi = (q4 >> 1) * 8;
                const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                    int32_t d[4] = {0, 0, 0, 0};
                    dq_mma_s8_m16n8k16(d, a0, a1, bv);
                    const int t0 = nt * 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                    const float v00 = __fmaf_rn(dw0 * dx01.x, static_cast<float>(d[0]), 0.0f);
                    const float v01 = __fmaf_rn(dw0 * dx01.y, static_cast<float>(d[1]), 0.0f);
                    const float v10 = __fmaf_rn(dw1 * dx01.x, static_cast<float>(d[2]), 0.0f);
                    const float v11 = __fmaf_rn(dw1 * dx01.y, static_cast<float>(d[3]), 0.0f);
                    acc[q4][nt][0] = (w == 0) ? v00 : __fadd_rn(acc[q4][nt][0], v00);
                    acc[q4][nt][1] = (w == 0) ? v01 : __fadd_rn(acc[q4][nt][1], v01);
                    acc[q4][nt][2] = (w == 0) ? v10 : __fadd_rn(acc[q4][nt][2], v10);
                    acc[q4][nt][3] = (w == 0) ? v11 : __fadd_rn(acc[q4][nt][3], v11);
                }
            }
            __syncthreads();
        }
    } else if constexpr (KMODE == 2) {
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            stage_w(w, 0);
            stage_w(w + 4, 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            stage_x(w, 0);
            stage_x(w + 4, 1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            const uint8_t* blk0_a = u.k.sw[0][g] + b8 * 34;
            const uint8_t* blk1_a = u.k.sw[0][g + 8] + b8 * 34;
            const uint8_t* blk0_b = u.k.sw[1][g] + b8 * 34;
            const uint8_t* blk1_b = u.k.sw[1][g + 8] + b8 * 34;
            const float dw0_a = v0 ? dq_smem_ld_fp16_b2(blk0_a) : 0.0f;
            const float dw1_a = v1 ? dq_smem_ld_fp16_b2(blk1_a) : 0.0f;
            const float dw0_b = v0 ? dq_smem_ld_fp16_b2(blk0_b) : 0.0f;
            const float dw1_b = v1 ? dq_smem_ld_fp16_b2(blk1_b) : 0.0f;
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
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const int xoff = (tg * 16 + q4_hi + bs) * 4 + q4_lo;
                    const int t0 = nt * 8 + 2 * tig;
                    const uint32_t bv_a = (tig < 2) ? s_xq32_a[xoff] : 0u;
                    const uint32_t bv_b = (tig < 2) ? s_xq32_b[xoff] : 0u;
                    int32_t da[4] = {0, 0, 0, 0};
                    int32_t db[4] = {0, 0, 0, 0};
                    dq_mma_s8_m16n8k16(da, a0_a, a1_a, bv_a);
                    dq_mma_s8_m16n8k16(db, a0_b, a1_b, bv_b);
                    const float2 dxa = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                    const float2 dxb = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[1][b8][t0]));
                    float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f;
                    sw0 += (dw0_a * dxa.x) * static_cast<float>(da[0]);
                    sw1 += (dw0_a * dxa.y) * static_cast<float>(da[1]);
                    sw2 += (dw1_a * dxa.x) * static_cast<float>(da[2]);
                    sw3 += (dw1_a * dxa.y) * static_cast<float>(da[3]);
                    sw0 += (dw0_b * dxb.x) * static_cast<float>(db[0]);
                    sw1 += (dw0_b * dxb.y) * static_cast<float>(db[1]);
                    sw2 += (dw1_b * dxb.x) * static_cast<float>(db[2]);
                    sw3 += (dw1_b * dxb.y) * static_cast<float>(db[3]);
                    acc[q4][nt][0] = (w == 0) ? sw0 : __fadd_rn(acc[q4][nt][0], sw0);
                    acc[q4][nt][1] = (w == 0) ? sw1 : __fadd_rn(acc[q4][nt][1], sw1);
                    acc[q4][nt][2] = (w == 0) ? sw2 : __fadd_rn(acc[q4][nt][2], sw2);
                    acc[q4][nt][3] = (w == 0) ? sw3 : __fadd_rn(acc[q4][nt][3], sw3);
                }
            }
            __syncthreads();
        }
    } else {
        // KMODE=0 (NTILES=1 -> 16 acc floats + 16 sw_w floats = 32 floats total -> 0 spills!)
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        int slot = 0;
        for (int w = 0; w < nw_act; ++w) {
            float sw_w[4][NTILES][4];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    sw_w[q4][nt][0] = 0.f; sw_w[q4][nt][1] = 0.f; sw_w[q4][nt][2] = 0.f; sw_w[q4][nt][3] = 0.f;
                }
            for (int chunk = w; chunk < chunks; chunk += 4) {
                const int cur = slot;
                stage_x(chunk, 0);
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                const int next_chunk = (chunk + 4 < chunks) ? (chunk + 4) : ((w + 1 < nw_act) ? (w + 1) : -1);
                if (next_chunk >= 0) {
                    stage_w(next_chunk, cur ^ 1);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                const float dw0 = v0 ? dq_smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? dq_smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    uint32_t a0, a1;
                    load_a_q4(blk0, blk1, q4, a0, a1);
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                        int32_t d[4] = {0, 0, 0, 0};
                        dq_mma_s8_m16n8k16(d, a0, a1, bv);
                        const int t0 = nt * 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        sw_w[q4][nt][0] += (dw0 * dx01.x) * static_cast<float>(d[0]);
                        sw_w[q4][nt][1] += (dw0 * dx01.y) * static_cast<float>(d[1]);
                        sw_w[q4][nt][2] += (dw1 * dx01.x) * static_cast<float>(d[2]);
                        sw_w[q4][nt][3] += (dw1 * dx01.y) * static_cast<float>(d[3]);
                    }
                }
                slot ^= 1;
                __syncthreads();
            }
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[q4][nt][k] = (w == 0) ? sw_w[q4][nt][k] : __fadd_rn(acc[q4][nt][k], sw_w[q4][nt][k]);
        }
    }

    // Exact xor-16,8,4 (b8=0..7) then xor-2,1 (q4=0..3) non-FMA reduction (0.000000-ULP!).
    const int g_tcnt = (T - blk_t0 < BN) ? (T - blk_t0) : BN;
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int lt0 = nt * 8 + 2 * tig;
            const int lt1 = lt0 + 1;
            u.r.red[b8][lt0][g]     = acc[q4][nt][0];
            u.r.red[b8][lt1][g]     = acc[q4][nt][1];
            u.r.red[b8][lt0][8 + g] = acc[q4][nt][2];
            u.r.red[b8][lt1][8 + g] = acc[q4][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
            const int lt = idx >> 4;
            const int lr = idx & 15;
            const float p0 = __fadd_rn(u.r.red[0][lt][lr], u.r.red[4][lt][lr]);
            const float p1 = __fadd_rn(u.r.red[1][lt][lr], u.r.red[5][lt][lr]);
            const float p2 = __fadd_rn(u.r.red[2][lt][lr], u.r.red[6][lt][lr]);
            const float p3 = __fadd_rn(u.r.red[3][lt][lr], u.r.red[7][lt][lr]);
            u.r.sq4[q4][lt][lr] = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
        }
        __syncthreads();
    }
    for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
        const int lt = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            const float s0 = __fadd_rn(u.r.sq4[0][lt][lr], u.r.sq4[2][lt][lr]);
            const float s1 = __fadd_rn(u.r.sq4[1][lt][lr], u.r.sq4[3][lt][lr]);
            y[static_cast<size_t>(blk_t0 + lt) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = __fadd_rn(s0, s1);
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T; (void) use_ef;
#endif
}

bool dense_exact_nospill_hw_ok() noexcept {
    static std::atomic<int> ready[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        int major = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (major >= 8);
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

void log_dense_nospill_once() noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx: dense_q6k_exact_nospill: active (0-spill 0-ULP Q6_K T=9..32 & Q8_0 T=9..128 2-CTA/SM)\n");
    }
}

}  // namespace

bool try_dense_exact_nospill_cuda_agx(int ggml_type, const void* weights, const void* x_q8_1,
                                      float* y, int n_in, int n_out, int T, void* stream,
                                      bool force_enable) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().dense_q6k_nospill) return false;
    if (!weights || !x_q8_1 || !y || T < 1 || T > 128 || n_out <= 0 || n_in <= 0 || (n_in % 256) != 0) {
        return false;
    }
    if (!dense_exact_nospill_hw_ok()) return false;

    const auto* w  = static_cast<const uint8_t*>(weights);
    const auto* xq = static_cast<const ExactQ81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool use_ef = (n_out >= 16384) || moe_ro_evict_first_enabled();

    if (ggml_type == kTypeQ6_K && n_in == 2048 && T >= 9 && T <= 32) {
        log_dense_nospill_once();
        if (T <= 16) {
            const unsigned grid_m = static_cast<unsigned>((n_out + 7) / 8);
            dense_q6k_exact_k2048_nospill_kernel<4, 2, 8, 2><<<dim3(grid_m, 1u), 256u, 0, s>>>(w, xq, y, n_out, T, use_ef);
        } else if (T <= 18) {
            const unsigned grid_m = static_cast<unsigned>((n_out + 7) / 8);
            dense_q6k_exact_k2048_nospill_kernel<4, 3, 6, 2><<<dim3(grid_m, 1u), 384u, 0, s>>>(w, xq, y, n_out, T, use_ef);
        } else if (T <= 24) {
            const unsigned grid_m = static_cast<unsigned>((n_out + 7) / 8);
            dense_q6k_exact_k2048_nospill_kernel<4, 3, 8, 2><<<dim3(grid_m, 1u), 384u, 0, s>>>(w, xq, y, n_out, T, use_ef);
        } else {
            const unsigned grid_m = static_cast<unsigned>((n_out + 3) / 4);
            dense_q6k_exact_k2048_nospill_kernel<2, 4, 8, 2><<<dim3(grid_m, 1u), 256u, 0, s>>>(w, xq, y, n_out, T, use_ef);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ8_0 && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
        const int chunks = n_in >> 8;
        const bool want_q8 = (T >= 9) || (chunks > 4 && chunks != 8);
        if (!want_q8) return false;
        log_dense_nospill_once();
        const unsigned grid_m = static_cast<unsigned>((n_out + 15) / 16);
        if (chunks <= 4) {
            dense_q8_exact_nospill_kernel<2, 1><<<dim3(grid_m, static_cast<unsigned>((T + 15) / 16)), 256u, 0, s>>>(
                w, xq, y, n_in, n_out, T, use_ef);
        } else if (chunks == 8) {
            dense_q8_exact_nospill_kernel<2, 2><<<dim3(grid_m, static_cast<unsigned>((T + 15) / 16)), 256u, 0, s>>>(
                w, xq, y, n_in, n_out, T, use_ef);
        } else {
            if (T > 8 && T <= 16) return false;
            dense_q8_exact_nospill_kernel<1, 0><<<dim3(grid_m, static_cast<unsigned>((T + 7) / 8)), 256u, 0, s>>>(
                w, xq, y, n_in, n_out, T, use_ef);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    return false;
}

}  // namespace strata::agx
