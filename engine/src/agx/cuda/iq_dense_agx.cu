// src/agx/cuda/iq_dense_agx.cu - Strata-AGX -rdc=false sidecar for:
//   1. Dense BM=64 cp.async decode (Q6K_BM64_DEC, Q8_BM64_DEC, Q5K/IQ4XS_BM64_DEC)
//   2. IlQ5K applyr_col1<4> 0-spill fix (B-04, commit 07c38028e) & IlQ5KCol3R4Split
//   3. native_mmvq_il_v2 + ampere_q80_2048 / ampere_il_2048 + sm_89 wide/pf tables
//   4. Fused GR / Hyper-Connection AGX (SoA128 wide T=9..16, LOWREG, UP_3CTA, ZERO_ULP,
//      q8_ieee, fused_gr_hc_soa128_kind, fused_gr_prewarm_device_props)
//
// DROPPED per upgrade spec: STRATA_HC_BF16TC v3 & duplicate dense_q6k_cpasync.cuh.
// Every path is #ifdef STRATA_AGX_EXT and runtime default=0 (flash_next 0-symbol diff).
#include "strata/agx/dispatch_moe_iq_agx.hpp"

#ifdef STRATA_AGX_EXT
#if !defined(__HIPCC__)

#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/agx/cuda/dense_q5k_iq4xs_bm64.cuh"
#include "strata/agx/env_decode.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "../../kernels/cuda/q8_1_il.cuh"
#include "../../kernels/cuda/s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>

using strata::kernels::FusedGrArgs;
using strata::kernels::kFusedGrMaxT;
using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;
using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::s26ts::pow2_ceil;
using strata::kernels::s26ts::tsum;
using strata::kernels::s26ts::tsum_lane;
using strata::kernels::s26ts::tsum_token;

// ============================================================================
// 1. Q6_K BM=64 cp.async decode kernels (977aa8f6c:dense_q6k_cpasync.cuh)
// ============================================================================
namespace strata::agx::dense_bm64 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void q6k_mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

template <int NTILES>
__device__ __forceinline__ void eval_q6k_smem_nrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int n_lo, int n_hi, int g, int tig, float (&acc)[NTILES][4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll 1
    for (int n = n_lo; n < n_hi; ++n) {
#pragma unroll 1
        for (int half16 = 0; half16 < 2; ++half16) {
            const int l0 = half16 * 16;
            const uint32_t qh0 = v0 ? smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t qh1 = v1 ? smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_a = v0 ? smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
            const uint32_t ql1_a = v1 ? smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int b = 4 * n + qid;
                const int sub = 2 * b + half16;
                const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    q6k_mma_s8_m16n8k16(d, a0, a1, b0);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = __half2float(s_dx[t0 * 8 + b]);
                    const float dx1 = __half2float(s_dx[t1 * 8 + b]);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
    }
}
#endif

template <bool DB>
__global__ void __launch_bounds__(256, DB ? 3 : 4) dense_i8_tc_q6k_bm64_t16_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;
    constexpr int NBUF = DB ? 2 : 1;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tile: 0, 16, 32, 48)
    const int tw = warp & 1;       // 0..1 (tok tile: 0, 8)
    const int tok_base = tw * 8;

    const int m0 = (int) blockIdx.x * BM;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[NBUF][BM][224];
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ __half s_dx[BN * 8];

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..13 active
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 14) {
            const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool row_ok = row < n_out;
                const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
    const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    if constexpr (DB) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = DB ? (chunk & 1) : 0;
        if constexpr (!DB) {
            stage_w(chunk, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q81_chunk_to_smem<BN>(xq, s_xq, s_dx, nullptr, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
            const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                if (row < n_out) {
                    const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                        for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                            sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (DB) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if ((m0 + mw * 16 < n_out) && (tok_base < T)) {
            const int c2 = chunk << 1;
            eval_q6k_smem_nrange<1>(
                &sw[cur][lr0][(off0_base + c2) & 15],
                &sw[cur][lr1][(off1_base + c2) & 15],
                v0, v1, s_xq, s_dx, tok_base, 0, 2, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = tok_base + 2 * tig;
    const int t1 = t0 + 1;
    if (v0) {
        if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[0][0];
        if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r0] = acc[0][1];
    }
    if (v1) {
        if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[0][2];
        if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r1] = acc[0][3];
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

template <bool DB>
__global__ void __launch_bounds__(256, DB ? 3 : 4) dense_i8_tc_q6k_bm64_t8_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 8;
    constexpr int NBUF = DB ? 2 : 1;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tile: 0, 16, 32, 48)
    const int kw = warp & 1;       // 0..1 (n=0 or n=1: 4 sub-blocks each)

    const int m0 = (int) blockIdx.x * BM;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;
    const int r0 = m0 + lr0;
    const int r1 = m0 + lr1;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[NBUF][BM][224];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            __half dx[BN * 8];
        } x;
        float red[BM][BN];   // 2048 B: kw=1 writes here, kw=0 reduces directly to y
    } u;

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..13 active
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 14) {
            const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                const bool row_ok = row < n_out;
                const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
    const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

    float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    if constexpr (DB) {
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = DB ? (chunk & 1) : 0;
        if constexpr (!DB) {
            stage_w(chunk, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        load_q81_chunk_to_smem<BN>(xq, u.x.xq, u.x.dx, nullptr, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
            const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int lr = p * 16 + w_row0;
                const int row = m0 + lr;
                if (row < n_out) {
                    const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                        for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                            sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (DB) {
            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        if (m0 + mw * 16 < n_out) {
            const int c2 = chunk << 1;
            eval_q6k_smem_nrange<1>(
                &sw[cur][lr0][(off0_base + c2) & 15],
                &sw[cur][lr1][(off1_base + c2) & 15],
                v0, v1, u.x.xq, u.x.dx, 0, kw, kw + 1, g, tig, acc);
        }
        __syncthreads();
    }

    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    if (kw == 1) {
        u.red[lr0][t0] = acc[0][0];
        u.red[lr0][t1] = acc[0][1];
        u.red[lr1][t0] = acc[0][2];
        u.red[lr1][t1] = acc[0][3];
    }
    __syncthreads();
    if (kw == 0) {
        if (v0) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r0] = acc[0][0] + u.red[lr0][t0];
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r0] = acc[0][1] + u.red[lr0][t1];
        }
        if (v1) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + (size_t) r1] = acc[0][2] + u.red[lr1][t0];
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + (size_t) r1] = acc[0][3] + u.red[lr1][t1];
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

inline bool q6k_bm64_cpasync_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, dense_i8_tc_q6k_bm64_t8_cpasync_kernel<true>) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa1, dense_i8_tc_q6k_bm64_t16_cpasync_kernel<true>) == cudaSuccess &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

}  // namespace strata::agx::dense_bm64

// ============================================================================
// 2. Ampere sm_86 cp.async.cg SMEM staging + native_mmvq_il_v2 + sm_89 tables
// ============================================================================
namespace strata::agx::mmvq_agx {

template <int V>
__device__ __forceinline__ void ampere_sm86_stage_row_agx(uint4 (&dst)[V],
                                                          const uint4* __restrict__ src, int lane) {
#pragma unroll
    for (int i = lane; i < V; i += 32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src + i) : "memory");
#else
        dst[i] = src[i];
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
    __syncwarp();
}

inline unsigned ampere_sm86_stage_mask_agx() {
    static const unsigned req = [] {
        const char* p = std::getenv("STRATA_AMPERE_SM86_STAGE");
        return (p && p[0]) ? static_cast<unsigned>(std::strtoul(p, nullptr, 0)) : 0u;
    }();
    if (!req) return 0u;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0u; }
    static std::atomic<int> cap[64]{};
    int cur = cap[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        int major = 0, minor = 0, sms = 0;
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        cur = ok ? ((major == 8 && minor == 6 && sms >= 68) ? 2 : (major >= 8 ? 1 : -1)) : -1;
        cap[dev].store(cur, std::memory_order_release);
    }
    if (cur == 2 || ((req & 32u) && cur > 0)) return req & 31u;
    return 0u;
}

struct Q80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34, "Q80Block layout mismatch");

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block layout mismatch");

template <typename Block, int VDR> struct SmallTraits;
template <> struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1;
    struct W { int v[2]; float d0; };
    __device__ __forceinline__ static W load(const Block* b, int iq) {
        W r;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(b->qs) + 2 * iq;
        r.v[0] = int(p16[0]) | (int(p16[1]) << 16);
        r.v[1] = int(p16[2]) | (int(p16[3]) << 16);
        r.d0 = __half2float(b->d);
        return r;
    }
};

namespace s26ts = strata::kernels::s26ts;

template <int NC, int R>
__global__ void __launch_bounds__(128) ampere_q80_2048_kernel(
        const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
        float* __restrict__ y, int nout) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int NB = 64, P = s26ts::pow2_ceil(NC);
    constexpr int V = R * NB * sizeof(Q80Block) / 16;
    static_assert(NB * sizeof(Q80Block) == 2176 && (R == 1 || R == 2));
    __shared__ uint4 buf[4][V];

    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int row = (4 * int(blockIdx.x) + warp) * R;
    if (row + R > nout) return;
    ampere_sm86_stage_row_agx(buf[warp], reinterpret_cast<const uint4*>(w + size_t(row) * NB), lane);
    const auto* wr = reinterpret_cast<const Q80Block*>(buf[warp]);
    const int iq = 2 * (lane & 3);
    float total[R][P] = {};

#pragma unroll 1
    for (int v = 0; v < 4; ++v) {
        int b = 8 * v + (lane >> 2);
        typename F::W wa[R], wb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wa[r] = F::load(wr + r * NB + b, iq);
            wb[r] = F::load(wr + r * NB + b + 32, iq);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xa = x + c * NB + b;
            const Q81Block* xb = xa + 32;
            const int* qa = reinterpret_cast<const int*>(xa->qs) + iq;
            const int* qb = reinterpret_cast<const int*>(xb->qs) + iq;
            const int a0 = qa[0], a1 = qa[1], b0 = qb[0], b1 = qb[1];
            const float da = __low2float(xa->ds), db = __low2float(xb->ds);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int sa = STRATA_DP4A(wa[r].v[1], a1, STRATA_DP4A(wa[r].v[0], a0, 0));
                int sb = STRATA_DP4A(wb[r].v[1], b1, STRATA_DP4A(wb[r].v[0], b0, 0));
                float part = 0.0f;
                part += wa[r].d0 * da * float(sa);
                part += wb[r].d0 * db * float(sb);
                total[r][c] = v == 0 ? part : __fadd_rn(total[r][c], part);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float value = s26ts::tsum<P>(total[r], lane);
        int c = s26ts::tsum_token<P>(lane);
        if (c < NC && lane == s26ts::tsum_lane<P>(c))
            y[size_t(c) * nout + row + r] = value;
    }
}

struct IlRows58 { int type; int r[4][5]; };
struct IlPf     { int type; int v[3][5]; };
struct IlPf58   { int type; int v[4][5]; };

constexpr IlRows58 kIlRows58_89[] = {
    {23, {{0, 4, 2, 1, 4}, {0, 2, 4, 1, 4}, {0, 1, 4, 1, 4}, {0, 2, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 1, 1, 1, 1}, {0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 4, 4, 4, 4}}},   // Q4_K
    {13, {{0, 1, 1, 1, 4}, {0, 4, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 4, 4, 1, 4}}},   // Q5_K
    {14, {{0, 0, 0, 1, 1}, {0, 1, 1, 4, 2}, {0, 0, 1, 2, 1}, {0, 1, 2, 1, 1}}},   // Q6_K
    {11, {{0, 2, 2, 4, 2}, {0, 0, 4, 1, 4}, {0, 1, 4, 4, 4}, {0, 1, 4, 4, 4}}},   // Q3_K
};
// Ada (sm_89, RTX 4090) joint (pf, rows) tables for STRATA_MMVQ_IL_PF=1 (opt-in, default 0):
constexpr IlPf kIlPf_89[] = {
    {23, {{0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x01, 0x01, 0x01, 0x01}}},   // IQ4_XS
    {12, {{0x00, 0x01, 0x00, 0x02, 0x02}, {0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x01, 0x01, 0x01, 0x01}}},   // Q4_K
    {13, {{0x00, 0x00, 0x01, 0x01, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x02}}},   // Q5_K
    {14, {{0x41, 0x31, 0x00, 0x00, 0x41}, {0x00, 0x41, 0x31, 0x31, 0x41}, {0x00, 0x41, 0x31, 0x31, 0x31}}},   // Q6_K
    {11, {{0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x31, 0x32, 0x01, 0x01}, {0x00, 0x01, 0x42, 0x31, 0x01}}},   // Q3_K
};
constexpr IlPf58 kIlPf58_89[] = {
    {23, {{0x00, 0x02, 0x02, 0x01, 0x32}, {0x00, 0x02, 0x02, 0x01, 0x02}, {0x00, 0x01, 0x02, 0x01, 0x02}, {0x00, 0x41, 0x01, 0x01, 0x01}}},   // IQ4_XS
    {12, {{0x00, 0x41, 0x01, 0x01, 0x01}, {0x00, 0x41, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x41, 0x02, 0x02, 0x02}}},   // Q4_K
    {13, {{0x00, 0x01, 0x01, 0x01, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x01, 0x02}}},   // Q5_K
    {14, {{0x00, 0x00, 0x41, 0x31, 0x42}, {0x00, 0x01, 0x41, 0x42, 0x32}, {0x00, 0x00, 0x31, 0x42, 0x01}, {0x00, 0x41, 0x02, 0x01, 0x31}}},   // Q6_K
    {11, {{0x00, 0x02, 0x02, 0x32, 0x02}, {0x00, 0x00, 0x02, 0x31, 0x32}, {0x00, 0x01, 0x32, 0x02, 0x42}, {0x00, 0x31, 0x32, 0x02, 0x02}}},   // Q3_K
};

// B-04 (commit 07c38028e): 0-ULP single-chunk __syncwarp() IlQ5K kernel eliminating WR[4][4] (0 spills sm_89/sm_86).
struct IlQ5KAgxBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(IlQ5KAgxBlock) == 176 && alignof(IlQ5KAgxBlock) == 4, "Q5K block layout mismatch");

__device__ __forceinline__ float q5_q8_dot_col1_agx(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

template <int NC, int R>
__global__ void __launch_bounds__(128) agx_ilq5k_nospill_kernel(
    const IlQ5KAgxBlock* __restrict__ w, const int* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int n_in, int n_out) {
    constexpr int CP = (NC <= 2 ? 2 : NC <= 4 ? 4 : 8);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int bpr = n_in / 256;
    const int nb8 = n_in / 32;
    const int sub = lane >> 4;     // 0..1
    const int kqs = 2 * (lane & 15);
    const int bq8_off = 2 * ((kqs / 2) / 4);
    const int p0 = (kqs / 2) % 4;
    const int j = bq8_off / 2;
    const int jm = j & 1;
    const uint32_t hi = uint32_t(-int32_t(j >= 2));

    float acc[R][NC];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[i][c] = 0.0f;

    for (int kbx = sub; kbx < bpr; kbx += 2) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int r = row0 + i;
            if (r < n_out) {
                const IlQ5KAgxBlock* blk = w + (size_t) r * (size_t) bpr + (size_t) kbx;
                const int* ql = reinterpret_cast<const int*>(blk->qs + 16 * bq8_off + 4 * p0);
                const int* qh = reinterpret_cast<const int*>(blk->qh + 4 * p0);
                const int vl[2] = {ql[0], ql[4]};
                const int vh[2] = {qh[0] >> bq8_off, qh[4] >> bq8_off};
                const uint16_t* scales = reinterpret_cast<const uint16_t*>(blk->scales);
                const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
                const uint16_t aux[2] = {
                    uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi)),
                    uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi))
                };
                const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
                const int b0 = kbx * 8 + bq8_off;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int* q0 = xq + ((size_t) p0 * (size_t) nb8 + (size_t) b0) * CP + c;
                    const int* q1 = xq + ((size_t) (p0 + 4) * (size_t) nb8 + (size_t) b0) * CP + c;
                    const int uc[4] = {q0[0], q1[0], q0[CP], q1[CP]};
                    const float dc[2] = {xd[(size_t) b0 * CP + c], xd[(size_t) (b0 + 1) * CP + c]};
                    acc[i][c] += q5_q8_dot_col1_agx(vl, vh, uc, sc, sc + 2, blk->dm, dc);
                }
            }
        }
        __syncwarp(0xffffffffu);
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int r = row0 + i;
        if (r < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[i][c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) y[(size_t) c * (size_t) n_out + (size_t) r] = v;
            }
        }
    }
}

// Wrap native_mmvq_il_v2 cleanly in its own namespace.
namespace il_v2_impl {
using strata::kernels::native_q8_1_il_cp;
using strata::kernels::s26ts::pow2_ceil;
using strata::kernels::s26ts::tsum;
using strata::kernels::s26ts::tsum_lane;
using strata::kernels::s26ts::tsum_token;
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARP = 32;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
#ifdef STRATA_AGX_EXT
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
#endif
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __align__(4) int8_t iq4nl_values_v2[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values_v2);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
#ifdef STRATA_AGX_EXT
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}
#endif

__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                            const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ int ldg_nc_u16(const void* p) { unsigned v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s8(const void* p) { int v; asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_u8(const void* p) { unsigned v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }
__device__ __forceinline__ int ldg_nc_s32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldg_nc_b2(const void* p, int i32) {
    const auto* x = static_cast<const uint16_t*>(p) + 2 * i32;
    return ldg_nc_u16(x) | (ldg_nc_u16(x + 1) << 16);
}
__device__ __forceinline__ const void* madw(const void* base, int k, int stride) {
    const void* r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(k), "r"(stride), "l"(base));
    return r;
}
__device__ __forceinline__ float i2f_small(int p_plus_magic) { return __int_as_float(p_plus_magic) - 12582912.0f; }
constexpr int kI2fMagic = 0x4B400000;
__device__ __forceinline__ int sub32_bytes(int x) { return (x + 0x60606060) ^ 0x80808080; }
__device__ __forceinline__ float q6_q8_dot_fast(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = sub32_bytes(vil | vih);
        sumf += d8[i] * i2f_small(STRATA_DP4A(vi, u[i], 0) * scs[i] + kI2fMagic);
    }
    return d * sumf;
}

struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
};

struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh, sc0, sc1; float d; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.sc0 = w->scales[scale_offset];
        r.sc1 = w->scales[scale_offset + 4];
        r.d = w->d;
        return r;
    }
};

struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
};

struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int u0[4][NC], u1[4][NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x.u(b, j, u0[j]);
            x.u(b, j + 4, u1[j]);
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
            }
            sumi *= r.ls - 32;
            const float d = r.dw * d8[c];
            out[c] = d * sumi;
        }
    }
    struct RP { const uint8_t *qs, *sl, *blk; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        return {b + 8 + 4 * iqs, b + 4 + iqs / 8, b};
    }
    struct WR { int q[4]; int sl, sh, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sl, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* qs = reinterpret_cast<const int*>(rp.qs + dv * S);
        WR r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.q[j] = ldg_nc_s32(qs + j);
        r.sl = ldg_nc_u8(rp.sl + dv * S);
        r.sh = ldg_nc_u16(rp.blk + dv * S + 2);
        r.d = ldg_nc_u16(rp.blk + dv * S);
        return r;
    }
    __device__ static int xb(int) { return 0; }
    __device__ static int xp(int) { return 0; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& rr, const X& x, const int*, const float*, int kby, int iqs, float (&out)[NC]) {
        F::W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(rr.q[j]);
        r.ls = ((rr.sl >> (iqs & 0x04)) & 0x0f) | (((rr.sh >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(__ushort_as_half((unsigned short) rr.d));
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            const int b = kby + iqs / 4;
            int u0[4][NC], u1[4][NC];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x.u(b, j, u0[j]);
                x.u(b, j + 4, u1[j]);
            }
            float d8[NC];
            x.scales(b, d8);
            const float fls = float(r.ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                    sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
                }
                const float fsumi = i2f_small(sumi + kI2fMagic) * fls;
                const float d = r.dw * d8[c];
                out[c] = d * fsumi;
            }
        }
    }
};

#ifdef STRATA_AGX_EXT
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
};

struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    struct RP { const uint8_t *qs, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sc, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.v[0] = ldg_nc_s32(ql);
        r.v[1] = ldg_nc_s32(ql + 4);
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm4f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1][c], STRATA_DP4A(v0i, u[2 * i][c], 0));
                    const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1][c], STRATA_DP4A(0x01010101, u[2 * i][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm4f.x * sumf_d - dm4f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q4_q8_dot_impl(r.v, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
#endif
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    struct RP { const uint8_t *qs, *qh, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 16 + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* qh = reinterpret_cast<const int*>(rp.qh + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.vl[0] = ldg_nc_s32(ql);
        r.vl[1] = ldg_nc_s32(ql + 4);
        r.vh[0] = ldg_nc_s32(qh) >> r.bq8_offset;
        r.vh[1] = ldg_nc_s32(qh + 4) >> r.bq8_offset;
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vl0i = (r.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int vl1i = (r.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
                    const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
                    const int v0i = vl0i | vh0i;
                    const int v1i = vl1i | vh1i;
                    const int dot1 = STRATA_DP4A(v0i, u[2 * i][c], STRATA_DP4A(v1i, u[2 * i + 1][c], 0));
                    const int dot2 = STRATA_DP4A(0x01010101, u[2 * i][c], STRATA_DP4A(0x01010101, u[2 * i + 1][c], 0));
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q5_q8_dot_impl(r.vl, r.vh, uc, sc, sc + 2, r.dm, dc);
        }
    }
};

struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q6_q8_dot_sc(r.vl, r.vh, uc, r.sc0, r.sc1, r.d, dc);
        }
    }
    struct RP { const uint8_t *ql, *qh, *sc, *d; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        return {b + 4 * iqs, b + 128 + 4 * (8 * (iqs / 16) + iqs % 8), b + 192 + scale_offset, b + 208};
    }
    struct WR { int vl, vh, sc0, sc1, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.ql, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.d, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        WR r;
        r.vl = ldg_nc_b2(rp.ql + dv * S, 0);
        r.vh = ldg_nc_b2(rp.qh + dv * S, 0);
        r.sc0 = ldg_nc_s8(rp.sc + dv * S);
        r.sc1 = ldg_nc_s8(rp.sc + dv * S + 4);
        r.d = ldg_nc_u16(rp.d + dv * S);
        return r;
    }
    __device__ static int xb(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }
    __device__ static int xp(int iqs) { return iqs % 8; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        const int vh = r.vh >> (2 * ((iqs % 16) / 8));
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.qat(qb + 2 * i * X::QB, u[i]);
            x.dat(db + 2 * i * X::DB, d8[i]);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) r.d));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = FAST ? q6_q8_dot_fast(r.vl, vh, uc, r.sc0, r.sc1, d, dc) : q6_q8_dot_sc(r.vl, vh, uc, r.sc0, r.sc1, d, dc);
        }
    }
};

template <typename I, int NC, int R, int DB, int MINB, bool FAST, int NV = 2>
__launch_bounds__(4 * WARP, MINB)
__global__ void native_mmvq_il_pf_v2_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                            const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    using WR = typename I::WR;
    constexpr int SUB = WARP / F::T;
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = strata::kernels::q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    using X = std::remove_const_t<decltype(x)>;
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int sub = lane / F::T;
    const int nm = (bpr + SUB - 1) / SUB;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        typename I::RP wr[R];
#pragma unroll
        for (int i = 0; i < R; ++i) wr[i] = I::rowptrs(w + std::size_t(min(row0 + i, n_out - 1)) * bpr, kqs);
        float acc[NV][R][NC];
#pragma unroll
        for (int v = 0; v < NV; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        const int m_full = bpr / SUB;
        auto load_group = [&](int m0, bool clamp, WR (&wv)[NV][R]) {
            if (!clamp) {
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const typename I::RP p0 = I::at(wr[i], SUB * m0 + sub);
#pragma unroll
                    for (int v = 0; v < NV; ++v) wv[v][i] = I::loadr(p0, v * SUB);
                }
            } else {
#pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const int kbx = min(SUB * (m0 + v) + sub, bpr - 1);
#pragma unroll
                    for (int i = 0; i < R; ++i) wv[v][i] = I::loadr(I::at(wr[i], kbx), 0);
                }
            }
        };
        const int* xq0 = x.qbase(I::xb(kqs) + sub * F::KBY, I::xp(kqs));
        const float* xd0 = x.dbase(I::xb(kqs) + sub * F::KBY);
        auto dot_group = [&](int m0, bool pred, const WR (&wv)[NV][R]) {
            const int* qg = static_cast<const int*>(madw(xq0, SUB * m0 * F::KBY, X::QB * 4));
            const float* dg = static_cast<const float*>(madw(xd0, SUB * m0 * F::KBY, X::DB * 4));
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int kbx = SUB * (m0 + v) + sub;
                if (!pred || kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float o[NC];
                        I::template applyr<NC, FAST>(wv[v][i], x, qg + v * SUB * F::KBY * X::QB, dg + v * SUB * F::KBY * X::DB,
                                                     kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        };
        int m0 = 0;
        if constexpr (DB == 0) {
            for (; m0 + NV <= m_full; m0 += NV) {
                WR wv[NV][R];
                load_group(m0, false, wv);
                dot_group(m0, false, wv);
            }
        }
        if (m0 < nm) {
            WR wv[NV][R];
            load_group(m0, true, wv);
            dot_group(m0, true, wv);
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
#pragma unroll
                for (int v = 1; v < NV; ++v) s += acc[v][i][c];
                s = warp_sum(s);
                if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

template <typename I, int NC, int R, int NOUT = NC, int MINB = 4, int NV = 2>
__launch_bounds__(4 * WARP, MINB)
__global__ void native_mmvq_il_v2_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                         const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = WARP / F::T;
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = strata::kernels::q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float acc[NV][R][NC];
#pragma unroll
        for (int v = 0; v < NV; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        for (int m0 = 0; m0 < nm; m0 += NV) {
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int kbx = SUB * (m0 + v) + lane / F::T;
                if (kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const int row = min(row0 + i, n_out - 1);
                        const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                        float o[NC];
                        I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
#pragma unroll
                for (int v = 1; v < NV; ++v) s += acc[v][i][c];
                s = warp_sum(s);
                if (c < NOUT && lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

template <typename I, int NC, int R>
constexpr int v2_minb() {
    if constexpr (std::is_same_v<I, IlQ6K>) {
        if constexpr (R == 1 && (NC <= 2 || NC == 4 || NC == 5 || NC == 6 || NC == 8)) return 6;
        if constexpr (R == 2 && (NC == 1 || NC == 2 || NC == 4 || NC == 5)) return 6;
        if constexpr (R == 2 && (NC == 3 || NC == 6)) return 5;
        return 4;
    } else if constexpr (std::is_same_v<I, IlQ5K>) {
        if constexpr (R == 1 && NC <= 4) return 5;
        if constexpr (R == 2 && NC <= 2) return 5;
        return 4;
#ifdef STRATA_AGX_EXT
    } else if constexpr (std::is_same_v<I, IlQ4K>) {
        if constexpr (R == 1 && NC <= 4) return 5;
        if constexpr (R == 2 && NC <= 2) return 5;
        return 4;
#endif
    } else {
        if constexpr (R == 1 && NC <= 3) return 5;
        if constexpr (R == 2 && NC == 7) return 3;
        return 4;
    }
}

template <typename I, int NC, int R, int NOUT>
constexpr bool v2_has_pf() {
    if constexpr (NOUT != NC) return false;
    if constexpr (std::is_same_v<I, IlQ6K>) return R == 1 || (R == 2 && NC <= 6);
    if constexpr (std::is_same_v<I, IlQ5K>) return (R == 1 && NC != 7) || (R == 2 && NC <= 4);
#ifdef STRATA_AGX_EXT
    if constexpr (std::is_same_v<I, IlQ4K>) return (R == 1 && NC != 7) || (R == 2 && NC <= 4);
#endif
    return (R == 1 && NC != 7) || (R == 2 && NC <= 6);
}

template <typename I, int NC, int R, int NOUT = NC>
void launch_il_v2_one(unsigned blocks, const typename I::F::Block* w, const int* xq, const float* xd, float* y,
                      int n_in, int n_out, cudaStream_t s, int pf) {
    if constexpr (v2_has_pf<I, NC, R, NOUT>()) {
        if (pf == 6) { native_mmvq_il_pf_v2_kernel<I, NC, R, 0, 4, false, 2><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return; }
        if (pf == 3 || pf == 4) { native_mmvq_il_pf_v2_kernel<I, NC, R, 0, 4, true, 2><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return; }
    }
    constexpr int MINB = v2_minb<I, NC, R>();
    native_mmvq_il_v2_kernel<I, NC, R, NOUT, MINB, 2><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out);
}

template <typename I, int R>
void launch_il_v2(const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols,
                  cudaStream_t s, int pf, int pad) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {
        launch_il_v2_one<I, 1, R>(blocks, w, static_cast<const int*>(x_il), nullptr, y, n_in, n_out, s, pf);
        return;
    }
    const strata::kernels::Q81IlParts parts = strata::kernels::q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
#define STRATA_IL_V2_CASE(N) case N: launch_il_v2_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_V2_CASE(2) STRATA_IL_V2_CASE(3) STRATA_IL_V2_CASE(4)
#undef STRATA_IL_V2_CASE
#define STRATA_IL_V2_CASE(N) case N: if constexpr (R <= 2) launch_il_v2_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_V2_CASE(6) STRATA_IL_V2_CASE(7) STRATA_IL_V2_CASE(8)
#undef STRATA_IL_V2_CASE
    case 5:
        if constexpr (R <= 2) {
            if constexpr (std::is_same_v<I, IlIQ4XS>) {
                if ((pad & 1) != 0) { launch_il_v2_one<I, 6, R, 5>(blocks, w, xq, xd, y, n_in, n_out, s, 0); break; }
            }
            launch_il_v2_one<I, 5, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf);
        }
        break;
    default: throw std::invalid_argument("native_mmvq_il_v2 requires 1 <= ncols <= 8");
    }
}

template <typename I>
void launch_il_v2_rows(int r, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols,
                       cudaStream_t s, int pf, int pf_rows, bool tuned, int pad) {
    if (!tuned && pf_rows != 0) r = pf_rows;
    if (ncols > 4 && r == 4) r = 2;
    switch (r) {
    case 1: launch_il_v2<I, 1>(weights, x_il, y, n_in, n_out, ncols, s, pf, pad); break;
    case 4: launch_il_v2<I, 4>(weights, x_il, y, n_in, n_out, ncols, s, pf, pad); break;
    default: launch_il_v2<I, 2>(weights, x_il, y, n_in, n_out, ncols, s, pf, pad); break;
    }
}

struct IlPfV2 { int type; uint8_t v[3][5]; };
struct IlPf58V2 { int type; uint8_t v[4][5]; };
constexpr IlPfV2 kIlPfV2_89[] = {
    {23, {{0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x01, 0x01, 0x01, 0x01}}},
    {13, {{0x00, 0x00, 0x01, 0x01, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x00}, {0x00, 0x01, 0x01, 0x01, 0x02}}},
    {14, {{0x41, 0x31, 0x00, 0x00, 0x41}, {0x00, 0x41, 0x31, 0x31, 0x41}, {0x00, 0x41, 0x31, 0x31, 0x31}}},
#ifdef STRATA_AGX_EXT
    {12, {{0x00, 0x01, 0x00, 0x02, 0x02}, {0x00, 0x01, 0x01, 0x01, 0x01}, {0x00, 0x01, 0x01, 0x01, 0x01}}},
#endif
};
constexpr IlPf58V2 kIlPf58V2_89[] = {
    {23, {{0x00, 0x02, 0x02, 0x01, 0x32}, {0x00, 0x02, 0x02, 0x01, 0x02}, {0x00, 0x01, 0x02, 0x01, 0x02}, {0x00, 0x41, 0x01, 0x01, 0x01}}},
    {13, {{0x00, 0x01, 0x01, 0x01, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x01, 0x02}}},
    {14, {{0x00, 0x00, 0x41, 0x31, 0x42}, {0x00, 0x01, 0x41, 0x42, 0x32}, {0x00, 0x00, 0x31, 0x42, 0x01}, {0x00, 0x41, 0x02, 0x01, 0x31}}},
#ifdef STRATA_AGX_EXT
    {12, {{0x00, 0x41, 0x01, 0x01, 0x01}, {0x00, 0x41, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x41, 0x02, 0x02, 0x02}}},
#endif
};

int il_v2_cc() {
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = maj * 10 + mnr;
        cudaGetLastError();
    }
    return cc[dev];
}

int g_il_v2_mode = -1;
int g_il_v2_tune_rows = 0;
int g_il_v2_pf = -1;

bool il_v2_env_on() { return strata::agx::decode_env::mmvq_il_v2(); }
#ifdef STRATA_AGX_EXT
bool il_v2_env_not_zero() {
    const char* v = std::getenv("STRATA_MMVQ_IL_V2");
    return v == nullptr || !(v[0] == '0' && v[1] == '\0');
}
#endif

int il_v2_pf_env() {
    static const int env = [] { const char* v = std::getenv("STRATA_MMVQ_IL_PF"); return v ? std::atoi(v) : -1; }();
    return env;
}

bool il_v2_89_wide_on() { return strata::agx::decode_env::mmvq_il_89_wide(); }

int il_v2_pad() {
    static const int v = [] { const char* e = std::getenv("STRATA_IL_PAD"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}

int il_v2_pf_for(int cc, int type, int ncols, int n_out, int* rows) {
    *rows = 0;
    if (g_il_v2_pf >= 0) return g_il_v2_pf;
    const int env = il_v2_pf_env();
    if (env < 0) return 0;
    if (env != 1) return env;
    if (cc != 89 || ncols < 2 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
        for (const IlPfV2& t : kIlPfV2_89) {
            if (t.type == type) {
                const int code = t.v[ncols - 2][cls];
                *rows = code & 15;
                return code >> 4;
            }
        }
    } else if (il_v2_89_wide_on()) {
        for (const IlPf58V2& t : kIlPf58V2_89) {
            if (t.type == type) {
                const int code = t.v[ncols - 5][cls];
                *rows = code & 15;
                return code >> 4;
            }
        }
    }
    return 0;
}

}  // namespace
}  // namespace il_v2_impl

}  // namespace strata::agx::mmvq_agx

// ============================================================================
// 3. Fused GR / Hyper-Connection AGX (NO STRATA_HC_BF16TC v3!)
// ============================================================================
namespace strata::agx::gr_agx {

constexpr int N = strata::core::kCompiledGeometry.n_embd;
constexpr int HC = strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int Q8B = 34;
constexpr int Q8_RPW = 4;
constexpr int q8_chunk_cols(int n) { int best = 128; for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k; return best; }
constexpr int Q8_KC = q8_chunk_cols(N);
constexpr int Q8_NKC = D / Q8_KC;
constexpr int Q8_CPS = N / Q8_KC;
constexpr int Q8_SPB = Q8_KC / 128;
constexpr int PR = LR + HC;

struct GrMulti { FusedGrArgs a[kFusedGrMaxT]; };
struct GrQ81 { half2 ds; int8_t qs[32]; };

static bool per_dev_cuda_props_gr(int dev, const cudaDeviceProp*& out) {
    constexpr int kMaxDevs = 64;
    static std::atomic<int> state[kMaxDevs]{};
    static cudaDeviceProp props[kMaxDevs];
    if (dev < 0 || dev >= kMaxDevs) return false;
    int st = state[dev].load(std::memory_order_acquire);
    if (st == 2) { out = &props[dev]; return true; }
    int expected = 0;
    if (state[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        cudaDeviceProp tmp{};
        if (cudaGetDeviceProperties(&tmp, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            state[dev].store(0, std::memory_order_release);
            return false;
        }
        props[dev] = tmp;
        state[dev].store(2, std::memory_order_release);
        out = &props[dev];
        return true;
    }
    while ((st = state[dev].load(std::memory_order_acquire)) == 1) std::this_thread::yield();
    if (st != 2) return false;
    out = &props[dev];
    return true;
}

static std::mutex& hc_soa128_mu() { static std::mutex m; return m; }
static std::unordered_map<const void*, int>& hc_soa128_map() { static std::unordered_map<const void*, int> m; return m; }

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}
__device__ __forceinline__ float gr_ssp4_locked(float4 r) {
    return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))));
}
__device__ __forceinline__ float gr_ssp4_released(float4 r) {
    return r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
}
__device__ __forceinline__ float q81_div_sel(float a, float b, bool ieee) {
    if (ieee) return a / b;
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ int8_t q8_1_quant_sel(float xi, float d, float amax, bool ieee) {
    if (amax == 0.0f) return 0;
    const float q = roundf(q81_div_sel(xi, d, ieee));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}
__device__ __forceinline__ uint4 hc_soa_ld_u4_cs(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t hc_soa_ld_u16_cs(const uint16_t* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return (uint32_t) v;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(gmem) : "memory");
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void gr_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

static bool gr_q4_sm80_bin() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        int maj = 0;
        const bool good = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 8;
        if (!good) (void) cudaGetLastError();
        v = good ? 1 : -1;
        ok[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static int gr_down_lowreg_min_t() {
    const char* v = std::getenv("STRATA_GR_DOWN_LOWREG");
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end != v && *end == '\0' && parsed >= 2 && parsed <= 16) return (int) parsed;
    return 0;
}

template <int T, int RPW = Q8_RPW>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_lowreg_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    // Phase 1: 2-token streaming PFS staging before weight loads (disjoint register live ranges).
    // Reduces each 2-token wave's ssp immediately via tsum<2> (bitwise identical o=16,8,4,2,1 butterfly
    // to tsum<P>), cutting live ssp registers from up to 8 -> 2 on both sm_86 and sm_89!
    {
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        const int tk2 = tsum_token<2>(lane);
        const bool owner2 = (lane == tsum_lane<2>(tk2));
        const int col = kc * Q8_KC + 4 * t;
        float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < Q8_KC / 4) g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 2) {
            float ssp2[2] = {0.0f, 0.0f};
            if (t < Q8_KC / 4) {
                float4 rr[2], bb[2];
                float gwk[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = 0.0f;
                        if (a.apply) {
                            bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                            gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (rg == 0) {
#if 0
                            ssp2[j] = gr_ssp4_locked(r);
#else
                            if constexpr (T == 1) ssp2[j] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, __fmul_rn(r.x, r.x))));
                            else ssp2[j] = gr_ssp4_locked(r);
#endif
                        }
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
            if (rg == 0) {
                const float v = tsum<2>(ssp2, lane);
                if (owner2 && (k0 + tk2) < T) red[warp][k0 + tk2] = v;
            }
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    // Phase 2: Software-pipelined Q8_0 row loads (compile-time ping-pong q0/q1, zero local memory).
    auto load_row_q8 = [&](int r_idx, uint32_t* qr, float* dqr) {
        const uint8_t* row = wb + (size_t) (row0 + r_idx) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dqr[s] = q8_half(q8_ld16(blk));
            qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
        }
    };

    auto compute_row = [&](int r_idx, const uint32_t* qr, const float* dqr) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qr[s], dqr[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r_idx;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    };

    if constexpr (RPW == 1) {
        uint32_t q0[Q8_SPB];
        float dq0[Q8_SPB];
        if (!inj_bf16) load_row_q8(0, q0, dq0);
        compute_row(0, q0, dq0);
    } else {
        uint32_t q0[Q8_SPB], q1[Q8_SPB];
        float dq0[Q8_SPB], dq1[Q8_SPB];
        if (!inj_bf16) load_row_q8(0, q0, dq0);
#pragma unroll 1
        for (int r = 0; r < RPW; r += 2) {
            if (r >= nrows) break;
            const bool has_r1 = (r + 1) < nrows;
            if (!inj_bf16 && has_r1) load_row_q8(r + 1, q1, dq1);
            compute_row(r, q0, dq0);
            if (!has_r1) break;
            if (!inj_bf16 && (r + 2) < nrows) load_row_q8(r + 2, q0, dq0);
            compute_row(r + 1, q1, dq1);
        }
    }
}

struct GrDownWide16 {
    const float* w_norm;
    const uint8_t* q8_down;
    const uint8_t* q8_inject;
    const uint16_t* w_inject;
    const float* R[16];
    const float* bo_prev[16];
    const float* inj_prev[16];
    uint16_t apply_mask;
};
static_assert(sizeof(GrDownWide16) <= 512, "GrDownWide16 compact constant param block");

// Opt-in single-pass low-register 0-ULP Q8_0 hyper-connection down kernel for T = 9..16 (STRATA_GR_DOWN_LOWREG):
// Tiles Q8_KC (1024) into two 512-float halves so xs[T][512] <= 32 KiB (2 CTAs/SM = 33.3% occupancy on sm_89 & sm_86),
// reads q8_down ONCE across all T tokens (halving DRAM weight traffic vs 8+8 slicing), reduces ssp per 2-token wave via
// tsum<2> (2 regs), and writes slice-0 (t < 8) and slice-1 (t >= 8) ssg into disjoint 16B-aligned regions (ssg0 / ssg1)
// so mid kernels (gr_mid_q8_tc_q4{,_fast}_kernel) cannot overwrite slice-1 ssg. Uses RPW=1 (264 CTAs -> full SM fill on
// RTX 4090 & RTX 3090) with STACK:0 LOCAL:0 on sm_86 and sm_89 and exact 0-ULP parity vs gr_down_q8_fast_kernel.
template <int T>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_lowreg_wide_kernel(const GrDownWide16 m, float* __restrict__ part,
                              float* __restrict__ ssg0, float* __restrict__ ssg1) {
    if constexpr (Q8_KC == 1024 && Q8_SPB == 8 && (Q8_KC / 8) == (THREADS / 2)) {
        constexpr int P = pow2_ceil(T);
        constexpr int RG_ = LR / WARPS;
        constexpr int HALF_KC = Q8_KC / 2;       // 512
        constexpr int HALF_SPB = Q8_SPB / 2;     // 4
        __shared__ __align__(16) float xs[T][HALF_KC];
        __shared__ float red[WARPS][T];
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
        const bool inj = rg == RG_;
        const bool inj_bf16 = inj && m.q8_inject == nullptr;
        const int nrows = inj ? (((m.q8_inject != nullptr || m.w_inject != nullptr) && warp < HC) ? 1 : 0) : 1;
        const int row0 = inj ? warp : (rg * WARPS + warp);
        const uint8_t* wb = inj ? m.q8_inject : m.q8_down;
        const int sub = lane & 7, bl = lane >> 3;
        const int tk = tsum_token<P>(lane);
        const bool owner = lane == tsum_lane<P>(tk) && tk < T;
        const int tk2 = tsum_token<2>(lane);
        const bool owner2 = (lane == tsum_lane<2>(tk2));

        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;

#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const bool stage_active = (h == 0) ? (t < HALF_KC / 4) : (t >= HALF_KC / 4);
            const int t_loc = (h == 0) ? t : (t - HALF_KC / 4);
            const int col = kc * Q8_KC + 4 * t;
            float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (stage_active) g = __ldg(reinterpret_cast<const float4*>(m.w_norm + col));

#pragma unroll 1
            for (int k0 = 0; k0 < T; k0 += 2) {
                float ssp2[2] = {0.0f, 0.0f};
                if (stage_active) {
                    float4 rr[2], bb[2];
                    float gwk[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int k = k0 + j;
                        if (k < T) {
                            rr[j] = *reinterpret_cast<const float4*>(m.R[k] + col);
                            gwk[j] = 0.0f;
                            if ((m.apply_mask >> k) & 1u) {
                                bb[j] = *reinterpret_cast<const float4*>(m.bo_prev[k] + (col - c * N));
                                gwk[j] = 2.0f * sigmoidf_(m.inj_prev[k][c] / (float) HC);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int k = k0 + j;
                        if (k < T) {
                            float4 r = rr[j];
                            if ((m.apply_mask >> k) & 1u) {
                                const float4 b = bb[j];
                                r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                                r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                            }
                            if (rg == 0) {
#if 0
                                ssp2[j] = gr_ssp4_locked(r);
#else
                                if constexpr (T == 9) {
                                    if (k == 8) ssp2[j] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, __fmul_rn(r.x, r.x))));
                                    else ssp2[j] = gr_ssp4_locked(r);
                                } else {
                                    ssp2[j] = gr_ssp4_locked(r);
                                }
#endif
                            }
                            *reinterpret_cast<float4*>(&xs[k][4 * t_loc]) =
                                make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                        }
                    }
                }
                if (rg == 0 && stage_active) {
                    const float v = tsum<2>(ssp2, lane);
                    if (owner2 && (k0 + tk2) < T) red[warp][k0 + tk2] = v;
                }
            }
            __syncthreads();

            if (nrows > 0) {
                uint32_t qr[HALF_SPB];
                float dqr[HALF_SPB];
                if (!inj_bf16) {
                    const uint8_t* row = wb + (size_t) row0 * (D / 32) * Q8B +
                                         (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
                    for (int s = 0; s < HALF_SPB; ++s) {
                        const uint8_t* blk = row + (4 * (h * HALF_SPB + s) + bl) * Q8B;
                        dqr[s] = q8_half(q8_ld16(blk));
                        qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    }
                }
#pragma unroll
                for (int s = 0; s < HALF_SPB; ++s) {
                    const int v_loc = 32 * (4 * s + bl) + 4 * sub;
                    float4 w;
                    if (inj_bf16) {
                        const uint2 b = *reinterpret_cast<const uint2*>(
                            m.w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC +
                            h * HALF_KC + v_loc);
                        w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                        __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                    } else {
                        w = q8_four(qr[s], dqr[s]);
                    }
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 x = *reinterpret_cast<const float4*>(&xs[k][v_loc]);
                        acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            }
            if (h == 0) __syncthreads();
        }

        if (rg == 0 && t < T) {
            float s = 0.0f;
            for (int w = 0; w < WARPS; ++w) s += red[w][t];
            if (t < kFusedGrMaxT) ssg0[t * Q8_NKC + kc] = s;
            else ssg1[(t - kFusedGrMaxT) * Q8_NKC + kc] = s;
        }
        if (nrows == 0) return;

        const int prow = inj ? LR + warp : row0;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    } else {
        (void) m; (void) part; (void) ssg0; (void) ssg1;
    }
}

struct GrSoaWideContig {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint8_t* q8_up;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    unsigned* q8_cnt;
    float eps;
    int n_tok;
    uint8_t apply;
    uint8_t has_inj;
    uint8_t want_q8;
    uint8_t q8_ieee;
};

template <int BLOCKS_PER_Q8 = 2>
__device__ __forceinline__ void gr_q8_tail_n_4w_contig(const GrSoaWideContig& g, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = g.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    const bool ieee = g.q8_ieee != 0u;
    for (int tk = warp; tk < g.n_tok; tk += 4) {
        const float xi = *reinterpret_cast<const volatile float*>(g.mixed + (size_t) tk * N + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div_sel(amax, 127.0f, ieee));
        const int8_t q = q8_1_quant_sel(xi, d, amax, ieee);
        GrQ81* y = reinterpret_cast<GrQ81*>(g.q8_mixed + (size_t) tk * (N / 32) * 36u) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_soa128_wide_kernel(const GrDownWide16 m, float* __restrict__ part,
                              float* __restrict__ ssg0, float* __restrict__ ssg1) {
#if (!defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    if constexpr (Q8_KC == 1024 && Q8_SPB == 8 && (Q8_KC / 8) == (THREADS / 2)) {
        constexpr int P = pow2_ceil(T);
        constexpr int RG_ = LR / WARPS;
        constexpr int HALF_KC = Q8_KC / 2;   // 512
        constexpr int HALF_SPB = Q8_SPB / 2; // 4
        __shared__ __align__(16) float xs[T][HALF_KC];
        __shared__ float red[WARPS][T];
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
        const bool inj = rg == RG_;
        const bool inj_bf16 = inj && m.q8_inject == nullptr;
        const int nrows = inj ? (((m.q8_inject != nullptr || m.w_inject != nullptr) && warp < HC) ? 1 : 0) : 1;
        const int row0 = inj ? warp : (rg * WARPS + warp);
        const int sub = lane & 7, bl = lane >> 3;
        const int tk = tsum_token<P>(lane);
        const bool owner = lane == tsum_lane<P>(tk) && tk < T;
        const int tk2 = tsum_token<2>(lane);
        const bool owner2 = (lane == tsum_lane<2>(tk2));

        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;

#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const bool stage_active = (h == 0) ? (t < HALF_KC / 4) : (t >= HALF_KC / 4);
            const int t_loc = (h == 0) ? t : (t - HALF_KC / 4);
            const int col = kc * Q8_KC + 4 * t;
            float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (stage_active) g = __ldg(reinterpret_cast<const float4*>(m.w_norm + col));

#pragma unroll 1
            for (int k0 = 0; k0 < T; k0 += 2) {
                float ssp2[2] = {0.0f, 0.0f};
                if (stage_active) {
                    float4 rr[2], bb[2];
                    float gwk[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int k = k0 + j;
                        if (k < T) {
                            rr[j] = *reinterpret_cast<const float4*>(m.R[k] + col);
                            gwk[j] = 0.0f;
                            if ((m.apply_mask >> k) & 1u) {
                                bb[j] = *reinterpret_cast<const float4*>(m.bo_prev[k] + (col - c * N));
                                gwk[j] = 2.0f * sigmoidf_(m.inj_prev[k][c] / (float) HC);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int k = k0 + j;
                        if (k < T) {
                            float4 r = rr[j];
                            if ((m.apply_mask >> k) & 1u) {
                                const float4 b = bb[j];
                                r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                                r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                            }
                            if (rg == 0) {
#if 0
                                ssp2[j] = gr_ssp4_locked(r);
#else
                                if constexpr (T == 9) {
                                    if (k == 8) ssp2[j] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, __fmul_rn(r.x, r.x))));
                                    else ssp2[j] = gr_ssp4_released(r);
                                } else {
                                    ssp2[j] = gr_ssp4_released(r);
                                }
#endif
                            }
                            *reinterpret_cast<float4*>(&xs[k][4 * t_loc]) =
                                make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                        }
                    }
                }
                if (rg == 0 && stage_active) {
                    const float v = tsum<2>(ssp2, lane);
                    if (owner2 && (k0 + tk2) < T) red[warp][k0 + tk2] = v;
                }
            }
            __syncthreads();

            if (nrows > 0) {
                if (inj) {
                    const uint8_t* row = m.q8_inject + (size_t) row0 * (D / 32) * Q8B +
                                         (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll 1
                    for (int s = 0; s < HALF_SPB; ++s) {
                        const int v_loc = 32 * (4 * s + bl) + 4 * sub;
                        float4 w;
                        if (inj_bf16) {
                            const uint2 b = *reinterpret_cast<const uint2*>(
                                m.w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC +
                                h * HALF_KC + v_loc);
                            w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                            __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                        } else {
                            const uint8_t* blk = row + (4 * (h * HALF_SPB + s) + bl) * Q8B;
                            const float dqr = q8_half(q8_ld16(blk));
                            const uint32_t qr = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                            w = q8_four(qr, dqr);
                        }
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v_loc]);
                            acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                } else {
                    const uint4* q4_base = reinterpret_cast<const uint4*>(
                        m.q8_down + (size_t) row0 * D + (size_t) kc * Q8_KC);
                    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(m.q8_down + (size_t) LR * D) +
                        (size_t) row0 * (D / 32) + (size_t) kc * (Q8_KC / 32);
                    const float my_d = q8_half(hc_soa_ld_u16_cs(d_base + lane));
                    const uint4 c4 = hc_soa_ld_u4_cs(q4_base + h * 32 + lane);
#pragma unroll 1
                    for (int s0 = 0; s0 < 4; ++s0) {
                        const uint32_t qword = (s0 == 0) ? c4.x : (s0 == 1) ? c4.y : (s0 == 2) ? c4.z : c4.w;
                        const int bidx_h = 4 * s0 + bl;
                        const int bidx = h * 16 + bidx_h;
                        const float dw = __shfl_sync(0xffffffffu, my_d, bidx);
                        const float4 w = q8_four(qword, dw);
                        const int v_loc = 32 * bidx_h + 4 * sub;
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v_loc]);
                            acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
            }
            if (h == 0) __syncthreads();
        }

        if (rg == 0 && t < T) {
            float s = 0.0f;
            for (int w = 0; w < WARPS; ++w) s += red[w][t];
            if (t < kFusedGrMaxT) ssg0[t * Q8_NKC + kc] = s;
            else ssg1[(t - kFusedGrMaxT) * Q8_NKC + kc] = s;
        }
        if (nrows == 0) return;

        const int prow = inj ? LR + warp : row0;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    } else {
        (void) m; (void) part; (void) ssg0; (void) ssg1;
    }
#else
    (void) m; (void) part; (void) ssg0; (void) ssg1;
#endif
}

__global__ void __launch_bounds__(THREADS)
gr_mid_q8_soa128_wide_kernel(GrSoaWideContig g, const float* part, float* ssg) {
#if (!defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    pdl_wait();
    pdl_trigger();
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    const int n_tok = g.n_tok;
    float* mid_rs = ssg + (size_t) n_tok * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) n_tok * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) n_tok * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[(size_t) k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, g.eps));
        rsS[t] = r;
        g.rs[(size_t) k * HC + t] = r;
        mid_rs[(size_t) k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        if (g.lo != nullptr) g.lo[(size_t) k * LR + r] = xv;
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[(size_t) k * NB_UP + b] = dx;
    }
    if (g.has_inj != 0u && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        g.inject_out[(size_t) k * HC + t] = sum;
    }
#else
    (void) g; (void) part; (void) ssg;
#endif
}

__global__ void __launch_bounds__(128, 4)
gr_up_q8_soa4_wide_kernel(GrSoaWideContig gr, const float* part, const float* ssg) {
#if (!defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    (void) part;
    constexpr int NB_UP = LR / 32;  // 8
    __shared__ float p_acc[4][HC][8][4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * 4;
    const int kh = warp;
    const int b0 = kh * 2, b1 = b0 + 1;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    // 1. Issue 2x coalesced 16B LDG.128 + 1x warp-coalesced scale load ONCE BEFORE pdl_wait()!
    const size_t widx = ((size_t) blockIdx.x * 4 + warp) * 32 + lane;
    const uint4* qptr = reinterpret_cast<const uint4*>(gr.q8_up) + widx * 2;
    const uint16_t* dptr = reinterpret_cast<const uint16_t*>(gr.q8_up + (size_t) HC * N * LR) +
                           ((size_t) blockIdx.x * 4 + warp) * 32;
    const uint4 frag_b0 = hc_soa_ld_u4_cs(qptr);
    const uint4 frag_b1 = hc_soa_ld_u4_cs(qptr + 1);
    const float my_d = q8_half(hc_soa_ld_u16_cs(dptr + lane));

    pdl_wait();

    // 2. Direct L2 reads of mid_rs / mid_lod / mid_loq (non-__ldg so compiler never hoists above pdl_wait!).
    const int n_tok = gr.n_tok;
    const float* __restrict__ mid_rs = ssg + (size_t) n_tok * Q8_NKC;
    const float* __restrict__ mid_lod = mid_rs + (size_t) n_tok * HC;
    const int8_t* __restrict__ mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) n_tok * NB_UP);

    const float dw0_b0 = __shfl_sync(0xffffffffu, my_d, g);
    const float dw1_b0 = __shfl_sync(0xffffffffu, my_d, 8 + g);
    const float dw0_b1 = __shfl_sync(0xffffffffu, my_d, 16 + g);
    const float dw1_b1 = __shfl_sync(0xffffffffu, my_d, 24 + g);
    const int s0 = g >> 2;
    const int s1 = 2 + s0;
    const int dd_m = g & 3;

#pragma unroll 1
    for (int t_base = 0; t_base < n_tok; t_base += 8) {
        const int t_loc = (n_tok - t_base < 8) ? (n_tok - t_base) : 8;
        const int tg_tok = t_base + g;
        const int tok0 = t_base + t0;
        const int tok1 = t_base + t1;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t bv0 = (g < t_loc) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) tg_tok * LR + b0 * 32 + tig * 4) : 0u;
            const uint32_t bv1 = (g < t_loc) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) tg_tok * LR + b0 * 32 + 16 + tig * 4) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, frag_b0.x, frag_b0.y, frag_b0.z, frag_b0.w, bv0, bv1);
            if (t0 < t_loc) { const float dx0 = mid_lod[tok0 * NB_UP + b0]; acc[0] = fmaf(dw0_b0 * dx0, (float) d[0], acc[0]); acc[2] = fmaf(dw1_b0 * dx0, (float) d[2], acc[2]); }
            if (t1 < t_loc) { const float dx1 = mid_lod[tok1 * NB_UP + b0]; acc[1] = fmaf(dw0_b0 * dx1, (float) d[1], acc[1]); acc[3] = fmaf(dw1_b0 * dx1, (float) d[3], acc[3]); }
        }
        {
            const uint32_t bv0 = (g < t_loc) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) tg_tok * LR + b1 * 32 + tig * 4) : 0u;
            const uint32_t bv1 = (g < t_loc) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) tg_tok * LR + b1 * 32 + 16 + tig * 4) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, frag_b1.x, frag_b1.y, frag_b1.z, frag_b1.w, bv0, bv1);
            if (t0 < t_loc) { const float dx0 = mid_lod[tok0 * NB_UP + b1]; acc[0] = fmaf(dw0_b1 * dx0, (float) d[0], acc[0]); acc[2] = fmaf(dw1_b1 * dx0, (float) d[2], acc[2]); }
            if (t1 < t_loc) { const float dx1 = mid_lod[tok1 * NB_UP + b1]; acc[1] = fmaf(dw0_b1 * dx1, (float) d[1], acc[1]); acc[3] = fmaf(dw1_b1 * dx1, (float) d[3], acc[3]); }
        }

        if (t0 < t_loc) { p_acc[kh][s0][t0][dd_m] = acc[0]; p_acc[kh][s1][t0][dd_m] = acc[2]; }
        if (t1 < t_loc) { p_acc[kh][s0][t1][dd_m] = acc[1]; p_acc[kh][s1][t1][dd_m] = acc[3]; }
        __syncthreads();

        // 3. Epilogue: 1 half-warp (16 threads) per token (4 streams x 4 cols).
        const int tk_loc = t >> 4;
        if (tk_loc < t_loc) {
            const int tk = t_base + tk_loc;
            const int sc = (t >> 2) & 3;
            const int dd = t & 3;
            const int r_idx = sc * N + d0 + dd;
            const float dot = (p_acc[0][sc][tk_loc][dd] + p_acc[1][sc][tk_loc][dd]) +
                              (p_acc[2][sc][tk_loc][dd] + p_acc[3][sc][tk_loc][dd]);
            float rv = gr.R[(size_t) tk * D + r_idx];
            if (gr.apply != 0u) {
                const float gw = 2.0f * sigmoidf_(gr.inj_prev[(size_t) tk * HC + sc] / (float) HC);
                rv = fmaf(gr.bo_prev[(size_t) tk * N + d0 + dd], gw, rv);
                gr.R_out[(size_t) tk * D + r_idx] = rv;
            }
            const float wn = __ldg(gr.w_norm + r_idx);
            const float rs = mid_rs[(size_t) tk * HC + sc];
            const float g0 = (rv * wn * rs) * sigmoidf_(dot);
            const unsigned hm = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
            const float g1 = __shfl_down_sync(hm, g0, 4, 16);
            const float g2 = __shfl_down_sync(hm, g0, 8, 16);
            const float g3 = __shfl_down_sync(hm, g0, 12, 16);
            if (sc == 0) {
                float sum = 0.0f;
                sum += g0; sum += g1; sum += g2; sum += g3;
                gr.mixed[(size_t) tk * N + d0 + dd] = sum / (float) HC;
            }
        }
        if (t_base + 8 < n_tok) __syncthreads();
    }

    if (gr.want_q8 != 0u) gr_q8_tail_n_4w_contig<8>(gr, d0);
#else
    (void) gr; (void) part; (void) ssg;
#endif
}

template <int T, int RPW = 1>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_zero_ulp_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if (!defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        constexpr int P = pow2_ceil(T);
        constexpr int RG_ = LR / (WARPS * RPW);
        constexpr int ROW_BYTES = (Q8_KC / 32) * Q8B;   // 32 * 34 = 1088 B (% 16 == 0)
        constexpr int ROW_U4 = ROW_BYTES / 16;          // 68 uint4s per row
        __shared__ __align__(16) float xs[T][Q8_KC];
        __shared__ __align__(16) uint4 s_w[WARPS * RPW][ROW_U4];
        __shared__ float red[WARPS][T];

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
        const bool inj = (rg == RG_);
        const bool has_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
        const int nrows = inj ? ((has_inj && warp < HC) ? 1 : 0) : RPW;
        const int cta_rows = inj ? (has_inj ? HC : 0) : (WARPS * RPW);
        const int base_row = inj ? 0 : (rg * WARPS * RPW);
        const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
        const int sub = lane & 7, bl = lane >> 3;
        const int tk = tsum_token<P>(lane);
        const bool owner = (lane == tsum_lane<P>(tk)) && (tk < T);

        // 1. Issue 16-byte coalesced cp.async.cg weight DMA first (overlapped with xs staging).
        const bool do_dma = (!inj_bf16 && cta_rows > 0 && wb != nullptr);
        if (do_dma) {
            const int total_u4 = cta_rows * ROW_U4;
            for (int idx = t; idx < total_u4; idx += THREADS) {
                const int rl = idx / ROW_U4;
                const int u = idx - rl * ROW_U4;
                const uint8_t* src_row = wb + (size_t) (base_row + rl) * (D / 32) * Q8B + (size_t) kc * ROW_BYTES;
                cp_async16(&s_w[rl][u], reinterpret_cast<const uint4*>(src_row) + u);
            }
            cp_async_commit();
        }

        // 2. Stage xs[T][Q8_KC] in parallel with DMA; exact non-fmaf ssp order (only on rg == 0).
        float ssp[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
        static_assert(Q8_KC / 4 == THREADS, "q4_lite Q8_KC/4 == THREADS");
        {
            const int col = kc * Q8_KC + 4 * t;
            const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += 4) {
                constexpr int C_MAX = 4;
                float4 rr[C_MAX], bb[C_MAX];
                float gwk[C_MAX];
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = 0.0f;
                        if (a.apply) {
                            bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                            gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (rg == 0) {
                            // Match exact baseline gr_down_q8_fast_kernel SASS FMA contraction order:
                            // T==1 emits FMUL(r.x,r.x) -> FFMA(r.y,r.y) -> FFMA(r.z,r.z) -> FFMA(r.w,r.w);
                            // T>=2 commutes the first pair in nvcc -O3 (FMUL(r.y,r.y) -> FFMA(r.x,r.x) -> FFMA(r.z,r.z) -> FFMA(r.w,r.w)).
                            if constexpr (T == 1) {
                                const float s0 = __fmul_rn(r.x, r.x);
                                const float s1 = fmaf(r.y, r.y, s0);
                                const float s2 = fmaf(r.z, r.z, s1);
                                const float s3 = fmaf(r.w, r.w, s2);
                                ssp[k] = __fadd_rn(ssp[k], s3);
                            } else {
                                ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                            }
                        }
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) =
                            make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                }
            }
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
        if (do_dma) cp_async_wait0();
        __syncthreads();
        if (rg == 0 && t < T) {
            float s = 0.0f;
            for (int w = 0; w < WARPS; ++w) s += red[w][t];
            ssg[t * Q8_NKC + kc] = s;
        }
        if (nrows == 0) return;

        // 3. Exact 0-ULP Q8_0 dot product from SMEM s_w in identical (s, k) order.
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows) break;
            const uint8_t* srow = reinterpret_cast<const uint8_t*>(s_w[inj ? warp : (warp * RPW + r)]);
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                float4 w;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(
                        m.a[0].w_inject + (size_t) warp * D + (size_t) kc * Q8_KC + v);
                    w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                    __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = srow + (4 * s + bl) * Q8B;
                    const float dw = q8_half(q8_smem_ld16(blk));
                    const uint32_t qw = q8_smem_ld16(blk + 2 + 4 * sub) | (q8_smem_ld16(blk + 4 + 4 * sub) << 16);
                    w = q8_four(qw, dw);
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
            const int prow = inj ? (LR + warp) : (base_row + warp * RPW + r);
            const float v = tsum<P>(acc, lane);
            if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
        }
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool SPLIT_T>
__global__ void __launch_bounds__(THREADS, 2)
gr_up_q8_zero_ulp_kernel(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
#if (!defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        constexpr int UP32_COLS = 32;
        constexpr int NB_UP = LR / 32;                          // 8
        constexpr int STREAM_BYTES = UP32_COLS * NB_UP * Q8B;   // 8,704 B (% 16 == 0)
        constexpr int STREAM_U4 = STREAM_BYTES / 16;            // 544 uint4s per stream
        constexpr int MAX_TL = 4;

        union SwGout {
            uint4 s_w[HC][STREAM_U4];                           // 34,816 B
            float g_out[MAX_TL][HC][UP32_COLS];                 //  2,048 B
        };
        __shared__ alignas(16) SwGout swg;
        __shared__ alignas(16) int8_t lo_q[MAX_TL][LR];         //  1,024 B
        __shared__ float lo_d[MAX_TL][NB_UP];                   //    128 B
        __shared__ float rsS[MAX_TL][HC];                       //     64 B (total 36,032 B -> 2 CTAs/SM natively)

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP32_COLS;
        const int by = SPLIT_T ? (int) blockIdx.y : 0;
        const int k_base = by * 4;
        const int T_loc = SPLIT_T ? ((by == 0) ? 4 : (T - 4)) : T;

        // 1. Issue 16-byte coalesced cp.async.cg weight DMA for all 4 streams FIRST.
        {
            const int lc = warp & 3;
            const int lhalf = warp >> 2;
            const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
            for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) cp_async16(&swg.s_w[lc][u], src4 + u);
            cp_async_commit();
        }

        // 2. Compute rsS + reduce part -> SiLU(sum/HC) -> exact warp-level Q8 quant while DMA is in flight.
        if (t < T_loc * HC) {
            const int kl = t / HC, c = t - kl * HC;
            const int k = k_base + kl;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[kl][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();

        for (int kb = warp; kb < T_loc * NB_UP; kb += WARPS) {
            const int kl = kb / NB_UP;
            const int b = kb - kl * NB_UP;
            const int k = k_base + kl;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[kl][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[kl][r] = (int8_t) qv;
            if (lane == 0) lo_d[kl][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T_loc * HC) {
            const int kl = t / HC, ir = t - kl * HC;
            const int k = k_base + kl;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[kl][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
        cp_async_wait0();
        __syncthreads();

        // 3. 8 warps = 4 col-groups of 8 x 2 stream-pairs. Exact 4-pair K-split tree ((p0+p1)+(p2+p3)).
        const int cg = warp >> 1;
        const int pair = warp & 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int col = cg * 8 + g;
        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(swg.s_w[c0]) + (size_t) col * NB_UP * Q8B;
        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(swg.s_w[c1]) + (size_t) col * NB_UP * Q8B;

        float s01_0 = 0.0f, s01_1 = 0.0f, s01_2 = 0.0f, s01_3 = 0.0f;
        float s23_0 = 0.0f, s23_1 = 0.0f, s23_2 = 0.0f, s23_3 = 0.0f;
#pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int b = kh * 2 + j;
                const uint8_t* blk0 = w0 + b * Q8B;
                const uint8_t* blk1 = w1 + b * Q8B;
                const float dw0 = q8_half(q8_smem_ld16(blk0));
                const float dw1 = q8_half(q8_smem_ld16(blk1));
                const uint32_t ma0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
                const uint32_t ma2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
                const uint32_t ma1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
                const uint32_t ma3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
                const uint32_t mb0 = (g < T_loc) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
                const uint32_t mb1 = (g < T_loc) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                gr_mma_s8_m16n8k32(d, ma0, ma1, ma2, ma3, mb0, mb1);
                if (t0 < T_loc) {
                    const float dx0 = lo_d[t0][b];
                    a0 = fmaf(dw0 * dx0, (float) d[0], a0);
                    a2 = fmaf(dw1 * dx0, (float) d[2], a2);
                }
                if (t1 < T_loc) {
                    const float dx1 = lo_d[t1][b];
                    a1 = fmaf(dw0 * dx1, (float) d[1], a1);
                    a3 = fmaf(dw1 * dx1, (float) d[3], a3);
                }
            }
            if (kh == 0) { s01_0 = a0; s01_1 = a1; s01_2 = a2; s01_3 = a3; }
            else if (kh == 1) { s01_0 += a0; s01_1 += a1; s01_2 += a2; s01_3 += a3; }
            else if (kh == 2) { s23_0 = a0; s23_1 = a1; s23_2 = a2; s23_3 = a3; }
            else { s23_0 += a0; s23_1 += a1; s23_2 += a2; s23_3 += a3; }
        }
        // Sync before reusing swg (s_w -> g_out)
        __syncthreads();

        const int gcol = d0 + col;
        auto write_gout = [&](int kl, int sc, float dot) {
            const FusedGrArgs& a = m.a[k_base + kl];
            const int r_idx = sc * N + gcol;
            float rv = a.R[r_idx];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[gcol], gw, rv);
                a.R_out[r_idx] = rv;
            }
            swg.g_out[kl][sc][col] = (rv * a.w_norm[r_idx] * rsS[kl][sc]) * sigmoidf_(dot);
        };
        if (t0 < T_loc) {
            write_gout(t0, c0, s01_0 + s23_0);
            write_gout(t0, c1, s01_2 + s23_2);
        }
        if (t1 < T_loc) {
            write_gout(t1, c0, s01_1 + s23_1);
            write_gout(t1, c1, s01_3 + s23_3);
        }
        __syncthreads();

        // 4. In-warp 32-col mixed + zero-atomic Q8_1 quantization (bit-exact with gr_q8_tail_n<4>).
        if (warp < T_loc) {
            const int kl = warp;
            const int k = k_base + kl;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += swg.g_out[kl][sc][lane];
            const float xi = sum / (float) HC;
            m.a[k].mixed[d0 + lane] = xi;
            if (m.a[k].q8_mixed != nullptr) {
                float amax = fabsf(xi), qsum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const bool ieee = m.a[0].q8_ieee;
                const float d = q8_1_finite(q81_div_sel(amax, 127.0f, ieee));
                const int8_t q = q8_1_quant_sel(xi, d, amax, ieee);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + d0 / 32;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool SPLIT_T>
__global__ void __launch_bounds__(THREADS, 4)
gr_up_q8_3cta_kernel(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
#if (!defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        constexpr int UP32_COLS = 32;
        constexpr int NB_UP = LR / 32;                               // 8
        constexpr int STREAM_BYTES = UP32_COLS * NB_UP * Q8B;        // 8,704 B (% 16 == 0)
        constexpr int STREAM_U4 = STREAM_BYTES / 16;                 // 544 uint4s per stream
        constexpr int MAX_TL = 4;

        __shared__ alignas(16) uint4 s_w[2][STREAM_U4];              // 17,408 B (2 streams x 32 cols)
        __shared__ alignas(16) float g_out[MAX_TL][HC][UP32_COLS];   //  2,048 B
        __shared__ alignas(16) int8_t lo_q[MAX_TL][LR];              //  1,024 B
        __shared__ float lo_d[MAX_TL][NB_UP];                        //    128 B
        __shared__ float rsS[MAX_TL][HC];                            //     64 B
        // Total SMEM = 20,672 B (+ 1,024 B runtime reserve = 21,696 B -> 4 CTAs/SM on sm_89 & sm_86).

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP32_COLS;
        const int by = SPLIT_T ? (int) blockIdx.y : 0;
        const int k_base = by * 4;
        const int T_loc = SPLIT_T ? ((by == 0) ? 4 : (T - 4)) : T;

        auto issue_pair_dma = [&](int c_base) {
            const int lc = warp & 1;
            const int lq = warp >> 1;
            const uint4* src4 = reinterpret_cast<const uint4*>(
                m.a[0].q8_up + (size_t) ((c_base + lc) * N + d0) * NB_UP * Q8B);
            for (int u = lq * 32 + lane; u < STREAM_U4; u += 128) {
                cp_async16(&s_w[lc][u], src4 + u);
            }
            cp_async_commit();
        };

        // 1. Issue Pass 0 (streams 0..1, 17,408 B) 16-byte coalesced cp.async.cg DMA first.
        issue_pair_dma(0);

        // 2. Compute rsS + reduce part -> SiLU(sum/HC) -> exact warp-level Q8 quant while Pass 0 DMA is in flight.
        if (t < T_loc * HC) {
            const int kl = t / HC, c = t - kl * HC;
            const int k = k_base + kl;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[kl][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();

        for (int kb = warp; kb < T_loc * NB_UP; kb += WARPS) {
            const int kl = kb / NB_UP;
            const int b = kb - kl * NB_UP;
            const int k = k_base + kl;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[kl][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[kl][r] = (int8_t) qv;
            if (lane == 0) lo_d[kl][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T_loc * HC) {
            const int kl = t / HC, ir = t - kl * HC;
            const int k = k_base + kl;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[kl][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }

        // 8 warps = 4 col-groups (all 32 cols) x 2 kh-halves (s01 vs s23). All 8 warps active in BOTH MMA and write_gout!
        const int cg = warp >> 1;
        const int kh_half = warp & 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int col = cg * 8 + g;
        const int gcol = d0 + col;
        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[0]) + (size_t) col * NB_UP * Q8B;
        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[1]) + (size_t) col * NB_UP * Q8B;

        auto load_q8_u32 = [&](const uint8_t* blk, int byte_off, bool odd_blk) -> uint32_t {
            if (odd_blk) {
                return *reinterpret_cast<const uint32_t*>(blk + byte_off);
            }
            const uint32_t lo = *reinterpret_cast<const uint32_t*>(blk + byte_off - 2);
            const uint32_t hi = *reinterpret_cast<const uint32_t*>(blk + byte_off + 2);
            return __funnelshift_r(lo, hi, 16);
        };

        auto write_gout = [&](int kl, int sc, float dot) {
            const FusedGrArgs& a = m.a[k_base + kl];
            const int r_idx = sc * N + gcol;
            float rv = a.R[r_idx];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[gcol], gw, rv);
                a.R_out[r_idx] = rv;
            }
            g_out[kl][sc][col] = (rv * a.w_norm[r_idx] * rsS[kl][sc]) * sigmoidf_(dot);
        };

        // Two stream-pair passes: sp=0 -> streams (0, 1); sp=1 -> streams (2, 3).
#pragma unroll 1
        for (int sp = 0; sp < 2; ++sp) {
            cp_async_wait0();
            __syncthreads();

            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const int kh_start = kh_half * 2;
#pragma unroll
            for (int kh_i = 0; kh_i < 2; ++kh_i) {
                const int kh = kh_start + kh_i;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int b = kh * 2 + j;
                    const bool odd_b = (j == 1);
                    const uint8_t* blk0 = w0 + b * Q8B;
                    const uint8_t* blk1 = w1 + b * Q8B;
                    const float dw0 = q8_half(q8_smem_ld16(blk0));
                    const float dw1 = q8_half(q8_smem_ld16(blk1));
                    const uint32_t ma0 = load_q8_u32(blk0, 2 + tig * 4, odd_b);
                    const uint32_t ma2 = load_q8_u32(blk0, 18 + tig * 4, odd_b);
                    const uint32_t ma1 = load_q8_u32(blk1, 2 + tig * 4, odd_b);
                    const uint32_t ma3 = load_q8_u32(blk1, 18 + tig * 4, odd_b);
                    const uint32_t mb0 = (g < T_loc) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
                    const uint32_t mb1 = (g < T_loc) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
                    int32_t d[4] = {0, 0, 0, 0};
                    gr_mma_s8_m16n8k32(d, ma0, ma1, ma2, ma3, mb0, mb1);
                    if (t0 < T_loc) {
                        const float dx0 = lo_d[t0][b];
                        a0 = fmaf(dw0 * dx0, (float) d[0], a0);
                        a2 = fmaf(dw1 * dx0, (float) d[2], a2);
                    }
                    if (t1 < T_loc) {
                        const float dx1 = lo_d[t1][b];
                        a1 = fmaf(dw0 * dx1, (float) d[1], a1);
                        a3 = fmaf(dw1 * dx1, (float) d[3], a3);
                    }
                }
                if (kh_i == 0) { p0 = a0; p1 = a1; p2 = a2; p3 = a3; }
                else { p0 += a0; p1 += a1; p2 += a2; p3 += a3; }
            }

            const int c0 = sp * 2;
            const int c1 = c0 + 1;
            if (kh_half == 0) {
                if (t0 < T_loc) g_out[t0][c1][col] = p2;
                if (t1 < T_loc) g_out[t1][c1][col] = p3;
            } else {
                if (t0 < T_loc) g_out[t0][c0][col] = p0;
                if (t1 < T_loc) g_out[t1][c0][col] = p1;
            }
            __syncthreads();

            // All 8 warps finished reading s_w: immediately overlap Pass 1 DMA with all-8-warps Pass 0 write_gout.
            if (sp == 0) issue_pair_dma(2);

            if (kh_half == 0) {
                if (t0 < T_loc) write_gout(t0, c0, p0 + g_out[t0][c0][col]);
                if (t1 < T_loc) write_gout(t1, c0, p1 + g_out[t1][c0][col]);
            } else {
                if (t0 < T_loc) write_gout(t0, c1, g_out[t0][c1][col] + p2);
                if (t1 < T_loc) write_gout(t1, c1, g_out[t1][c1][col] + p3);
            }
        }
        __syncthreads();

        // 4. In-warp 32-col mixed + zero-atomic Q8_1 quantization (bit-exact with gr_up_q8_zero_ulp_kernel).
        if (warp < T_loc) {
            const int kl = warp;
            const int k = k_base + kl;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[kl][sc][lane];
            const float xi = sum / (float) HC;
            m.a[k].mixed[d0 + lane] = xi;
            if (m.a[k].q8_mixed != nullptr) {
                float amax = fabsf(xi), qsum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const bool ieee = m.a[0].q8_ieee;
                const float d = q8_1_finite(q81_div_sel(amax, 127.0f, ieee));
                const int8_t q = q8_1_quant_sel(xi, d, amax, ieee);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + d0 / 32;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

}  // namespace strata::agx::gr_agx

// ============================================================================
// 4. Exported Strata-AGX Dispatchers
// ============================================================================
namespace strata::agx::moe_iq {

static std::atomic<int> g_qwen4_dec_bm64_ext_override{-1};

bool dense_i8_tc_agx_q6k_bm64_dec_enabled() {
    const char* v = std::getenv("STRATA_Q6K_BM64_DEC");
    const bool enabled = (v != nullptr && v[0] != '\0')
        ? strata::agx::decode_env::q6k_bm64_dec()
        : strata::agx::decode_env::split_head_zero_dram();
    if (!enabled) return false;
    return strata::agx::dense_bm64::q6k_bm64_cpasync_ok();
}

bool dense_i8_tc_agx_q8_bm64_dec_enabled() {
    if (!strata::agx::decode_env::q8_bm64_dec()) return false;
    return strata::agx::dense_bm64::q8_bm64_cpasync_ok();
}

bool dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled() {
    const int ov = g_qwen4_dec_bm64_ext_override.load(std::memory_order_acquire);
    const bool on = (ov >= 0) ? (ov != 0) : strata::agx::decode_env::qwen4_dec_bm64_ext();
    if (!on) return false;
    return strata::agx::dense_bm64::q5k_iq4xs_bm64_cpasync_ok();
}

void dense_i8_tc_agx_set_qwen4_dec_bm64_ext(int mode) noexcept {
    g_qwen4_dec_bm64_ext_override.store(mode, std::memory_order_release);
}

bool dense_i8_tc_agx_bm64_allow(int ggml_type, int n_out, int ncols) {
    if (ncols > 16 || n_out < 256) return false;
    if (n_out >= 16384 && ncols >= 3) {
        if (ggml_type == 14 && dense_i8_tc_agx_q6k_bm64_dec_enabled()) return true;
        if (ggml_type == 8 && dense_i8_tc_agx_q8_bm64_dec_enabled()) return true;
    }
    if (ncols >= (n_out >= 16384 ? 3 : 4) && (ggml_type == 13 || ggml_type == 23)) {
        return dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled();
    }
    return false;
}

bool dense_i8_tc_agx_try_bm64_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                   int n_in, int n_out, int T, void* stream) {
    if (!weights || !x_q8_1 || !y || T < ((ggml_type == 13 && n_out >= 8192) ? 1 : (n_out >= 16384 ? 3 : 4)) || T > 16 || (n_in % 256) != 0) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const strata::agx::dense_bm64::Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned g64 = (unsigned) ((n_out + 63) / 64);
    if (ggml_type == 8 && n_out >= 16384 && (((uintptr_t) w & 15u) == 0) && (((uintptr_t) xq & 15u) == 0) &&
        dense_i8_tc_agx_q8_bm64_dec_enabled()) {
        if (T <= 8) strata::agx::dense_bm64::dense_i8_tc_q8_bm64_t8_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else strata::agx::dense_bm64::dense_i8_tc_q8_bm64_t16_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == 14 && n_out >= 16384 && (((uintptr_t) w & 1u) == 0) && (((uintptr_t) xq & 3u) == 0) &&
        dense_i8_tc_agx_q6k_bm64_dec_enabled()) {
        if (T <= 8) strata::agx::dense_bm64::dense_i8_tc_q6k_bm64_t8_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else strata::agx::dense_bm64::dense_i8_tc_q6k_bm64_t16_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == 13 && n_out >= 8192 && (((uintptr_t) w & 15u) == 0) && (((uintptr_t) xq & 3u) == 0) &&
        dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled()) {
        if (T <= 8) strata::agx::dense_bm64::dense_i8_tc_q5k_bm64_t8_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else strata::agx::dense_bm64::dense_i8_tc_q5k_bm64_t16_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == 23 && n_out >= 8192 && (((uintptr_t) w & 7u) == 0) && (((uintptr_t) xq & 3u) == 0) &&
        dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled()) {
        if (T <= 8) strata::agx::dense_bm64::dense_i8_tc_iq4xs_bm64_t8_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else strata::agx::dense_bm64::dense_i8_tc_iq4xs_bm64_t16_cpasync_kernel<true><<<g64, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

int native_mmvq_agx_small_rows_mode() noexcept {
    return strata::agx::decode_env::parse_flag_int("STRATA_MMVQ_SMALL_ROWS", 0);
}

bool native_mmvq_agx_try_ampere_q80_2048(const void* weights, const void* x_q8_1, float* y,
                                         int n_in, int n_out, int ncols, void* stream) {
    if (n_in != 2048 || (n_out != 2048 && n_out != 4096 && n_out != 8192) || ncols < 2 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    if ((strata::agx::mmvq_agx::ampere_sm86_stage_mask_agx() & 8u) == 0) return false;
    const auto* w = reinterpret_cast<const strata::agx::mmvq_agx::Q80Block*>(weights);
    const auto* x = reinterpret_cast<const strata::agx::mmvq_agx::Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    using strata::agx::mmvq_agx::ampere_q80_2048_kernel;
    switch (ncols) {
        case 2: if (n_out == 2048) ampere_q80_2048_kernel<2, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<2, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        case 3: if (n_out == 2048) ampere_q80_2048_kernel<3, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<3, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        case 4: if (n_out == 2048) ampere_q80_2048_kernel<4, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<4, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        case 5: if (n_out == 2048) ampere_q80_2048_kernel<5, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<5, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        case 6: if (n_out == 2048) ampere_q80_2048_kernel<6, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<6, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        case 7: if (n_out == 2048) ampere_q80_2048_kernel<7, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<7, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        case 8: if (n_out == 2048) ampere_q80_2048_kernel<8, 1><<<unsigned(n_out / 4), 128, 0, s>>>(w, x, y, n_out); else ampere_q80_2048_kernel<8, 2><<<unsigned(n_out / 8), 128, 0, s>>>(w, x, y, n_out); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <class I, int NC>
__global__ void __launch_bounds__(I::F::T == 32 ? 256 : 128) ampere_il_2048_kernel(
        const typename I::F::Block* __restrict__ w, const int* xq,
        const float* xd, float* __restrict__ y, int nout) {
    using F = typename I::F;
    using B = typename F::Block;
    constexpr int NB = 2048 / F::DIV, SUB = 32 / F::T;
    constexpr int P = strata::kernels::s26ts::pow2_ceil(NC), NW = F::T == 32 ? 8 : 4;
    static_assert(NB % (4 * SUB) == 0 && NB * sizeof(B) % 16 == 0);
    constexpr int V = NB * sizeof(B) / 16;
    __shared__ uint4 buf[NW][V];

    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int row = NW * int(blockIdx.x) + warp;
    if (row >= nout) return;
    strata::agx::mmvq_agx::ampere_sm86_stage_row_agx(buf[warp], reinterpret_cast<const uint4*>(w + size_t(row) * NB), lane);

    const B* wr = reinterpret_cast<const B*>(buf[warp]);
    const auto x = strata::kernels::q8_1_cols<NC, I::PM>(xq, xd, 64);
    const int iq = F::kqs(lane);
    float sum[P] = {};

#pragma unroll 1
    for (int v = 0; v < 4; ++v) {
        float part[NC] = {};
#pragma unroll
        for (int j = 0; j < NB / (4 * SUB); ++j) {
            int b = (4 * j + v) * SUB + lane / F::T;
            auto weight = F::load(wr + b, iq);
            float out[NC];
            I::template apply<NC>(weight, x, b * F::KBY, iq, out);
#pragma unroll
            for (int c = 0; c < NC; ++c) part[c] += out[c];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            sum[c] = v == 0 ? part[c] : __fadd_rn(sum[c], part[c]);
    }

    float value = strata::kernels::s26ts::tsum<P>(sum, lane);
    int c = strata::kernels::s26ts::tsum_token<P>(lane);
    if (c < NC && lane == strata::kernels::s26ts::tsum_lane<P>(c))
        y[size_t(c) * nout + row] = value;
}

bool native_mmvq_agx_try_ampere_il_2048(int ggml_type, const void* weights, const void* x_il, float* y,
                                        int n_in, int n_out, int ncols, void* stream) {
    if (n_in != 2048 || ncols < 2 || ncols > 8) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    if ((strata::agx::mmvq_agx::ampere_sm86_stage_mask_agx() & 1u) == 0) return false;
    const bool q6 = (ggml_type == 14 && n_out == 248320 && ncols >= 5);
    const bool q5 = (ggml_type == 13 && (n_out == 4096 || n_out == 8192));
    if (!q5 && !q6) return false;
    const int cp = strata::kernels::native_q8_1_il_cp(ncols);
    const int* xq = reinterpret_cast<const int*>(x_il);
    const float* xd = reinterpret_cast<const float*>(xq + (size_t) (n_in / 32) * 8 * cp);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    using namespace strata::agx::mmvq_agx;
    if (q5) {
        const auto* w = reinterpret_cast<const il_v2_impl::IlQ5K::F::Block*>(weights);
        const unsigned blk = unsigned((n_out + 3) / 4);
        switch (ncols) {
            case 2: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 2><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            case 3: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 3><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            case 4: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 4><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            case 5: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 5><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            case 6: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 6><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            case 7: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 7><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            case 8: ampere_il_2048_kernel<il_v2_impl::IlQ5K, 8><<<blk, 128, 0, s>>>(w, xq, xd, y, n_out); break;
            default: return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const auto* w = reinterpret_cast<const il_v2_impl::IlQ6K::F::Block*>(weights);
    const unsigned blk = unsigned((n_out + 7) / 8);
    switch (ncols) {
        case 5: ampere_il_2048_kernel<il_v2_impl::IlQ6K, 5><<<blk, 256, 0, s>>>(w, xq, xd, y, n_out); break;
        case 6: ampere_il_2048_kernel<il_v2_impl::IlQ6K, 6><<<blk, 256, 0, s>>>(w, xq, xd, y, n_out); break;
        case 7: ampere_il_2048_kernel<il_v2_impl::IlQ6K, 7><<<blk, 256, 0, s>>>(w, xq, xd, y, n_out); break;
        case 8: ampere_il_2048_kernel<il_v2_impl::IlQ6K, 8><<<blk, 256, 0, s>>>(w, xq, xd, y, n_out); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool native_mmvq_agx_try_ilq5k_nospill(int ggml_type, const void* weights, const void* x_il, float* y,
                                       int n_in, int n_out, int ncols, int rows, void* stream) {
    if (!strata::agx::decode_env::ilq5k_nospill()) return false;
    if (ggml_type != 13 || (ncols != 3 && ncols != 4) || (rows != 2 && rows != 4) || (n_in % 256) != 0) return false;
    const int cp = strata::kernels::native_q8_1_il_cp(ncols);
    const int* xq = reinterpret_cast<const int*>(x_il);
    const float* xd = reinterpret_cast<const float*>(xq + (size_t) (n_in / 32) * 8 * cp);
    const auto* w = reinterpret_cast<const strata::agx::mmvq_agx::IlQ5KAgxBlock*>(weights);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned blk = unsigned(((n_out + rows - 1) / rows + 3) / 4);
    if (ncols == 3 && rows == 4) strata::agx::mmvq_agx::agx_ilq5k_nospill_kernel<3, 4><<<blk, 128, 0, s>>>(w, xq, xd, y, n_in, n_out);
    else if (ncols == 3 && rows == 2) strata::agx::mmvq_agx::agx_ilq5k_nospill_kernel<3, 2><<<blk, 128, 0, s>>>(w, xq, xd, y, n_in, n_out);
    else if (ncols == 4 && rows == 2) strata::agx::mmvq_agx::agx_ilq5k_nospill_kernel<4, 2><<<blk, 128, 0, s>>>(w, xq, xd, y, n_in, n_out);
    else strata::agx::mmvq_agx::agx_ilq5k_nospill_kernel<4, 4><<<blk, 128, 0, s>>>(w, xq, xd, y, n_in, n_out);
    return cudaGetLastError() == cudaSuccess;
}

int native_mmvq_agx_il_89_rows(int ggml_type, int ncols, int n_out) noexcept {
    if (!strata::agx::decode_env::mmvq_il_89_wide() || ncols < 5 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    for (const auto& t : strata::agx::mmvq_agx::kIlRows58_89)
        if (t.type == ggml_type) return t.r[ncols - 5][cls];
    return 0;
}

int native_mmvq_agx_il_89_pf(int ggml_type, int ncols, int n_out) noexcept {
    if (ncols < 2 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
        for (const auto& t : strata::agx::mmvq_agx::kIlPf_89)
            if (t.type == ggml_type) return t.v[ncols - 2][cls];
    } else if (strata::agx::decode_env::mmvq_il_89_wide()) {
        for (const auto& t : strata::agx::mmvq_agx::kIlPf58_89)
            if (t.type == ggml_type) return t.v[ncols - 5][cls];
    }
    return 0;
}

bool native_mmvq_il_v2_agx_supported(int ggml_type, int ncols, int n_out) {
    if (!strata::agx::decode_env::mmvq_il_v2() && !strata::agx::decode_env::mmvq_il_v2_ext()) return false;
    const bool ext = strata::agx::decode_env::mmvq_il_v2_ext();
    const bool type_ok = (ggml_type == 23 || ggml_type == 13 || ggml_type == 14 || (ext && ggml_type == 12));
    return type_ok && strata::kernels::native_mmvq_il_supported(ggml_type, ncols, n_out);
}

bool native_mmvq_il_v2_agx_launch(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il,
                                  float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!native_mmvq_il_v2_agx_supported(ggml_type, ncols, n_out)) return false;
    const bool ext = strata::agx::decode_env::mmvq_il_v2_ext();
    const int max_n_in = ext ? 4096 : 2048;
    if (n_in <= 0 || n_in > max_n_in || (n_in % 256) != 0 || !weights || !y || !stream) return false;
    if (ncols == 1) x_il = x_q8_1;
    if (!x_il) return false;
    using namespace strata::agx::mmvq_agx::il_v2_impl;
    const int cc = il_v2_cc();
    const int r = g_il_v2_tune_rows ? g_il_v2_tune_rows : strata::kernels::native_mmvq_il_rows_for(cc, ggml_type, ncols, n_out);
    if (r == 0) return false;
    int pf_rows = 0;
    const int pf = il_v2_pf_for(cc, ggml_type, ncols, n_out, &pf_rows);
    const auto s = static_cast<cudaStream_t>(stream);
    const int pad = il_v2_pad();
    switch (ggml_type) {
        case 23: launch_il_v2_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
        case 13: launch_il_v2_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
        case 14: launch_il_v2_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
        case 12: launch_il_v2_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s, pf, pf_rows, g_il_v2_tune_rows != 0, pad); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

int fused_gr_agx_hc_soa128_kind(const void* q8_dev) {
    if (!q8_dev) return 0;
    std::lock_guard<std::mutex> lk(strata::agx::gr_agx::hc_soa128_mu());
    const auto it = strata::agx::gr_agx::hc_soa128_map().find(q8_dev);
    return it == strata::agx::gr_agx::hc_soa128_map().end() ? 0 : it->second;
}

void fused_gr_agx_hc_soa128_register(const void* q8_dev, int kind) {
    if (!q8_dev) return;
    std::lock_guard<std::mutex> lk(strata::agx::gr_agx::hc_soa128_mu());
    strata::agx::gr_agx::hc_soa128_map()[q8_dev] = kind;
}

void fused_gr_agx_hc_soa128_unregister(const void* q8_dev) {
    if (!q8_dev) return;
    std::lock_guard<std::mutex> lk(strata::agx::gr_agx::hc_soa128_mu());
    strata::agx::gr_agx::hc_soa128_map().erase(q8_dev);
}

void fused_gr_agx_prewarm_device_props(int dev) {
    const cudaDeviceProp* p = nullptr;
    (void) strata::agx::gr_agx::per_dev_cuda_props_gr(dev, p);
}

bool fused_gr_agx_try_q8_t(const FusedGrArgs* a, int n_tok,
                           float* part, float* ssg, void* stream, int soa_down_kind, int soa_up_kind) {
    using namespace strata::agx::gr_agx;
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!a || n_tok < 1 || n_tok > kFusedGrMaxT || !part || !ssg) return false;
    if (!gr_q4_sm80_bin()) return false;
    const bool hc_is_aos = (soa_down_kind == 0 && soa_up_kind == 0);
    const bool fuse_zero = strata::agx::decode_env::gr_fuse_zero_ulp();
    const bool up_zero = strata::agx::decode_env::gr_up_zero_ulp();
    const bool up_3cta = strata::agx::decode_env::gr_up_3cta();
    const int lowreg_min_t = gr_down_lowreg_min_t();
    const bool want_lowreg = hc_is_aos && lowreg_min_t > 0 && n_tok >= lowreg_min_t;
    const bool want_zero_dn = hc_is_aos && fuse_zero;
    const bool want_zero_up = hc_is_aos && (fuse_zero || up_zero || up_3cta);
    if (!want_lowreg && !want_zero_dn && !want_zero_up) return false;
    if ((reinterpret_cast<uintptr_t>(ssg) & 15u) != 0) return false;
    GrMulti m{};
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto dispatch = [&](auto t_tag) {
        constexpr int TT = decltype(t_tag)::value;
        if (want_zero_dn) {
            if constexpr (TT >= 5) gr_down_q8_zero_ulp_kernel<TT, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else gr_down_q8_zero_ulp_kernel<TT, 1><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            if constexpr (TT <= 2) gr_down_q8_lowreg_kernel<TT, 1><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else gr_down_q8_lowreg_kernel<TT, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        }
        if (want_zero_up) {
            if (up_3cta && !(fuse_zero && !up_zero)) {
                if constexpr (TT > 4) gr_up_q8_3cta_kernel<TT, true><<<dim3(N / 32, 2), THREADS, 0, st>>>(m, part, ssg);
                else gr_up_q8_3cta_kernel<TT, false><<<dim3(N / 32, 1), THREADS, 0, st>>>(m, part, ssg);
            } else {
                if constexpr (TT > 4) gr_up_q8_zero_ulp_kernel<TT, true><<<dim3(N / 32, 2), THREADS, 0, st>>>(m, part, ssg);
                else gr_up_q8_zero_ulp_kernel<TT, false><<<dim3(N / 32, 1), THREADS, 0, st>>>(m, part, ssg);
            }
            return true;
        }
        return false;
    };
    bool up_done = false;
    switch (n_tok) {
        case 1: up_done = dispatch(std::integral_constant<int, 1>{}); break;
        case 2: up_done = dispatch(std::integral_constant<int, 2>{}); break;
        case 3: up_done = dispatch(std::integral_constant<int, 3>{}); break;
        case 4: up_done = dispatch(std::integral_constant<int, 4>{}); break;
        case 5: up_done = dispatch(std::integral_constant<int, 5>{}); break;
        case 6: up_done = dispatch(std::integral_constant<int, 6>{}); break;
        case 7: up_done = dispatch(std::integral_constant<int, 7>{}); break;
        case 8: up_done = dispatch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    return up_done && (cudaGetLastError() == cudaSuccess);
}

bool fused_gr_agx_try_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch,
                           void* stream, unsigned long long*, int, bool* q8_written) {
    using namespace strata::agx::gr_agx;
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!a || n_tok <= kFusedGrMaxT || n_tok > 16 || !xn_scratch) return false;
    if (fused_gr_agx_hc_soa128_kind(a[0].q8_down) != 1 || fused_gr_agx_hc_soa128_kind(a[0].q8_up) != 2) return false;
    if (!gr_q4_sm80_bin()) return false;
    const bool want_q8 = (a[0].q8_mixed != nullptr && a[0].q8_cnt != nullptr);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    GrDownWide16 dw{};
    dw.w_norm = a[0].w_norm;
    dw.q8_down = a[0].q8_down;
    dw.q8_inject = a[0].q8_inject;
    dw.w_inject = a[0].w_inject;
    uint16_t mask = 0;
    for (int t = 0; t < n_tok; ++t) {
        dw.R[t] = a[t].R;
        dw.bo_prev[t] = a[t].bo_prev;
        dw.inj_prev[t] = a[t].inj_prev;
        if (a[t].apply) mask |= uint16_t(1u << t);
    }
    dw.apply_mask = mask;
    float* part = xn_scratch;
    float* ssg = part + (size_t) n_tok * Q8_NKC * PR;
    float* ssg1 = ssg + (size_t) kFusedGrMaxT * Q8_NKC;
    const dim3 grid_wide((unsigned) (LR / WARPS + 1), (unsigned) Q8_NKC);
    switch (n_tok) {
        case 9:  gr_down_q8_soa128_wide_kernel<9><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        case 10: gr_down_q8_soa128_wide_kernel<10><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        case 11: gr_down_q8_soa128_wide_kernel<11><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        case 12: gr_down_q8_soa128_wide_kernel<12><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        case 13: gr_down_q8_soa128_wide_kernel<13><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        case 14: gr_down_q8_soa128_wide_kernel<14><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        case 15: gr_down_q8_soa128_wide_kernel<15><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
        default: gr_down_q8_soa128_wide_kernel<16><<<grid_wide, THREADS, 0, st>>>(dw, part, ssg, ssg1); break;
    }
    GrSoaWideContig gc{};
    gc.R = a[0].R; gc.R_out = a[0].R_out; gc.bo_prev = a[0].bo_prev; gc.inj_prev = a[0].inj_prev;
    gc.w_norm = a[0].w_norm; gc.q8_up = a[0].q8_up; gc.lo = a[0].lo; gc.rs = a[0].rs;
    gc.inject_out = a[0].inject_out; gc.mixed = a[0].mixed; gc.q8_mixed = a[0].q8_mixed;
    gc.q8_cnt = a[0].q8_cnt; gc.eps = a[0].eps; gc.n_tok = n_tok;
    gc.apply = a[0].apply ? 1u : 0u;
    gc.has_inj = (a[0].w_inject != nullptr || a[0].q8_inject != nullptr) ? 1u : 0u;
    gc.want_q8 = want_q8 ? 1u : 0u;
    gc.q8_ieee = a[0].q8_ieee ? 1u : 0u;
    launch_pdl(gr_mid_q8_soa128_wide_kernel, dim3((unsigned) n_tok), dim3(THREADS), 0, st, gc, part, ssg);
    launch_pdl(gr_up_q8_soa4_wide_kernel, dim3((unsigned) (N / 4)), dim3(128), 0, st, gc, part, ssg);
    if (q8_written) *q8_written = want_q8;
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::moe_iq

namespace strata::kernels {

bool dense_i8_tc_q6k_bm64_dec_enabled() { return strata::agx::moe_iq::dense_i8_tc_agx_q6k_bm64_dec_enabled(); }
bool dense_i8_tc_q8_bm64_dec_enabled() { return strata::agx::moe_iq::dense_i8_tc_agx_q8_bm64_dec_enabled(); }
bool dense_i8_tc_qwen4_dec_bm64_ext_enabled() { return strata::agx::moe_iq::dense_i8_tc_agx_qwen4_dec_bm64_ext_enabled(); }
void dense_i8_tc_set_qwen4_dec_bm64_ext(int mode) noexcept { strata::agx::moe_iq::dense_i8_tc_agx_set_qwen4_dec_bm64_ext(mode); }
int fused_gr_hc_soa128_kind(const void* q8_dev) { return strata::agx::moe_iq::fused_gr_agx_hc_soa128_kind(q8_dev); }
void fused_gr_prewarm_device_props(int dev) { strata::agx::moe_iq::fused_gr_agx_prewarm_device_props(dev); }
bool native_mmvq_il_v2_supported(int ggml_type, int ncols, int n_out) { return strata::agx::moe_iq::native_mmvq_il_v2_agx_supported(ggml_type, ncols, n_out); }
void native_mmvq_il_v2(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il,
                       float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!strata::agx::moe_iq::native_mmvq_il_v2_agx_launch(ggml_type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream)) {
        strata::kernels::native_mmvq_il(ggml_type, weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream);
    }
}

}  // namespace strata::kernels

#endif  // !__HIPCC__
#endif  // STRATA_AGX_EXT
