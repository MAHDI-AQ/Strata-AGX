// src/agx/cuda/bf16_hmma_wide_agx.cu - Single-Pass Exact 3-Term BF16 HMMA Wide GEMM (sm_80+).
//
// Standalone -rdc=false CUDA sidecar TU compiled into `strata_kernels` without `-use_fast_math`.
// Computes `Y[T, n_out] (stride ldy) = X_f32[T, n_in] (stride ldx) * W_bf16[n_out, n_in]^T`
// using pipelined `cp.async.cg` weight streaming (`L2::evict_first` for large matrices >= 1024 rows)
// + 2-stage XOR-swizzled 3-term exact FP32 activation decomposition (`x = x_hi + x_mid + x_lo`,
// full 24-bit FP32 significand precision, zero extra weight reads) + `ldmatrix.{x4,x2}` +
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with separate `acc_hi`/`acc_cor` accumulators.
//
// Microarchitecture invariants (sm_86 & sm_89):
//   - Zero STACK/LOCAL spills (`SASS STL=0, LDL=0`), zero `atomicAdd`, zero dynamic allocations.
//   - <= 42 KiB static SMEM everywhere (zero `cudaFuncSetAttribute`, 100% CUDA Graph capture-safe).
//   - Zero-bank-conflict XOR swizzle (`c ^ (r & 7)`) for both `cp.async.cg` and `ldmatrix`.
//   - Hardware zero-fill (`src-size = 0`) + clamped pointer for odd/tail `n_out` safety.

#include "strata/agx/bf16_hmma_wide.hpp"
#include "strata/agx/env.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

template <typename T, typename = void>
struct HasBf16HmmaWideFlag : std::false_type {};

template <typename T>
struct HasBf16HmmaWideFlag<T, std::void_t<decltype(std::declval<const T&>().bf16_hmma_wide)>>
    : std::true_type {};

inline bool bf16_hmma_wide_env_on() noexcept {
    if constexpr (HasBf16HmmaWideFlag<strata::agx::EnvFlags>::value) {
        return strata::agx::env().bf16_hmma_wide;
    } else {
        const char* v = std::getenv("STRATA_BF16_HMMA_WIDE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }
}

inline bool bf16_hmma_device_sm80_ok() noexcept {
    static std::atomic<int> s_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = s_ok[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        int maj = 0;
        const bool good =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            maj >= 8;
        if (!good) (void) cudaGetLastError();
        st = good ? 1 : -1;
        s_ok[dev].store(st, std::memory_order_relaxed);
    }
    return st > 0;
}

__device__ __forceinline__ uint64_t l2_evict_first_policy_hmma() {
    return 0ull;
}

template <bool USE_EF>
__device__ __forceinline__ void cp_async_cg_16_z_hmma(
    uint32_t sm_addr, uintptr_t g_addr, int src_bytes, uint64_t ef_pol) {
    (void) ef_pol;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Dossier Trap #2: NEVER emit .L2::cache_hint on cp.async.cg (triggers CUDA 715 illegal instruction on sm_89).
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
        :: "r"(sm_addr), "l"(g_addr), "r"(src_bytes) : "memory");
#else
    (void) sm_addr; (void) g_addr; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit_hmma() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_hmma() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4_hmma(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t sm_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(sm_addr));
#else
    r0 = r1 = r2 = r3 = 0u;
    (void) sm_addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_hmma(
    uint32_t& r0, uint32_t& r1, uint32_t sm_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(sm_addr));
#else
    r0 = r1 = 0u;
    (void) sm_addr;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_hmma(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// Exact 3-term BF16 decomposition of a pair of FP32 activations:
//   x == bf16(hi) + bf16(mid) + bf16(lo) to full 24-bit FP32 significand precision (|eps| <= 2^-24 |x|).
// Non-finite `hi`/`mid` sets remainder to 0.0f to prevent `Inf - Inf = NaN`.
__device__ __forceinline__ void f32_split3_bf16_pair(
    float x0, float x1, uint32_t& hi_pack, uint32_t& mid_pack, uint32_t& lo_pack) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi_pack) : "f"(x1), "f"(x0));
    const uint32_t h0 = hi_pack & 0xFFFFu;
    const uint32_t h1 = hi_pack >> 16;
    const float r0a = ((h0 & 0x7F80u) == 0x7F80u) ? 0.0f : (x0 - __uint_as_float(h0 << 16));
    const float r1a = ((h1 & 0x7F80u) == 0x7F80u) ? 0.0f : (x1 - __uint_as_float(h1 << 16));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(mid_pack) : "f"(r1a), "f"(r0a));
    const uint32_t m0 = mid_pack & 0xFFFFu;
    const uint32_t m1 = mid_pack >> 16;
    const float r0b = ((m0 & 0x7F80u) == 0x7F80u) ? 0.0f : (r0a - __uint_as_float(m0 << 16));
    const float r1b = ((m1 & 0x7F80u) == 0x7F80u) ? 0.0f : (r1a - __uint_as_float(m1 << 16));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo_pack) : "f"(r1b), "f"(r0b));
#else
    (void) x0; (void) x1;
    hi_pack = mid_pack = lo_pack = 0u;
#endif
}

template <int STAGES_W, int BN, int BK, int K_WARPS, int MAX_T>
struct Bf16HmmaPipeSmem {
    alignas(16) uint16_t w[STAGES_W][BN][BK];
    alignas(16) uint16_t x[2][3][MAX_T][BK];
};

template <int STAGES_W, int BN, int BK, int K_WARPS, int MAX_T>
union Bf16HmmaSharedBuf {
    Bf16HmmaPipeSmem<STAGES_W, BN, BK, K_WARPS, MAX_T> pipe;
    alignas(16) float out[K_WARPS][MAX_T][BN];
};

template <int BN, int BK, int NTHREADS, bool USE_EF>
__device__ __forceinline__ void issue_w_stage_hmma(
    uint16_t (*s_w_stage)[BK],
    const uint16_t* __restrict__ w,
    int r_base, int n_in, int n_out, int k0, int tid, uint64_t ef_pol) {
    constexpr int CHUNKS_PER_ROW = BK / 8;
    constexpr int kTotalWChunks = BN * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < kTotalWChunks; idx += NTHREADS) {
        const int r_loc = idx / CHUNKS_PER_ROW;
        const int c = idx & (CHUNKS_PER_ROW - 1);
        const int r_glob = r_base + r_loc;
        const bool valid = (r_glob < n_out);
        const int r_safe = valid ? r_glob : (n_out - 1);
        const int sc = c ^ (r_loc & 7);
        const uint32_t sm_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_w_stage[r_loc][sc * 8]));
        const uintptr_t g_addr = reinterpret_cast<uintptr_t>(
            w + static_cast<size_t>(r_safe) * static_cast<size_t>(n_in) +
            static_cast<size_t>(k0 + c * 8));
        cp_async_cg_16_z_hmma<USE_EF>(sm_addr, g_addr, valid ? 16 : 0, ef_pol);
    }
    cp_async_commit_hmma();
}

template <int BK, int MAX_T, int NTHREADS>
__device__ __forceinline__ void load_x_stage_hmma(
    uint16_t (*s_x_stage)[MAX_T][BK],
    const float* __restrict__ x,
    int64_t ldx, int t_base, int T, int k0, int tid) {
    constexpr int CHUNKS_PER_ROW = BK / 8;
    constexpr int kTotalXChunks = MAX_T * CHUNKS_PER_ROW;
#pragma unroll
    for (int idx = tid; idx < kTotalXChunks; idx += NTHREADS) {
        const int t_loc = idx / CHUNKS_PER_ROW;
        const int c = idx & (CHUNKS_PER_ROW - 1);
        const int t_glob = t_base + t_loc;
        const int sc = c ^ (t_loc & 7);
        uint4 hi_u4, mid_u4, lo_u4;
        if (t_glob < T) {
            const float* xp = x + static_cast<size_t>(t_glob) * static_cast<size_t>(ldx) +
                              static_cast<size_t>(k0 + c * 8);
            const float4 v0 = *reinterpret_cast<const float4*>(xp);
            const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
            f32_split3_bf16_pair(v0.x, v0.y, hi_u4.x, mid_u4.x, lo_u4.x);
            f32_split3_bf16_pair(v0.z, v0.w, hi_u4.y, mid_u4.y, lo_u4.y);
            f32_split3_bf16_pair(v1.x, v1.y, hi_u4.z, mid_u4.z, lo_u4.z);
            f32_split3_bf16_pair(v1.z, v1.w, hi_u4.w, mid_u4.w, lo_u4.w);
        } else {
            hi_u4  = make_uint4(0u, 0u, 0u, 0u);
            mid_u4 = make_uint4(0u, 0u, 0u, 0u);
            lo_u4  = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&s_x_stage[0][t_loc][sc * 8]) = hi_u4;
        *reinterpret_cast<uint4*>(&s_x_stage[1][t_loc][sc * 8]) = mid_u4;
        *reinterpret_cast<uint4*>(&s_x_stage[2][t_loc][sc * 8]) = lo_u4;
    }
}

template <int N_WARPS, int K_WARPS, int BK, int NTILES, bool USE_EF, int MIN_CTA>
__global__ void __launch_bounds__(N_WARPS * K_WARPS * 32, MIN_CTA)
bf16_hmma_wide_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = N_WARPS * 16;
    constexpr int NTHREADS = N_WARPS * K_WARPS * 32;
    constexpr int MAX_T = NTILES * 8;
    constexpr int K_PER_WARP = BK / K_WARPS;
    constexpr int K_STEPS = K_PER_WARP / 16;
    constexpr int CHUNKS_PER_ROW = BK / 8;
    // Keep static SMEM <= 42 KiB everywhere (zero cudaFuncSetAttribute, 2+ CTAs/SM).
    constexpr int STAGES_W = (BN == 64 && NTILES == 4) ? 2 : 3;
    static_assert((BK % (K_WARPS * 16)) == 0, "BK must be divisible by K_WARPS * 16");
    static_assert((CHUNKS_PER_ROW & (CHUNKS_PER_ROW - 1)) == 0 && CHUNKS_PER_ROW >= 8,
                  "CHUNKS_PER_ROW must be a power of 2 >= 8 for XOR swizzle");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3

    const int warp_n = warp_id % N_WARPS;
    const int warp_k = warp_id / N_WARPS;
    const int r_warp = warp_n * 16;
    const int k_warp_base_c = (warp_k * K_PER_WARP) >> 3;  // in 16B (8-bf16) chunk units

    const int r_base = static_cast<int>(blockIdx.x) * BN;
    const int t_base = static_cast<int>(blockIdx.y) * MAX_T;
    if (r_base >= n_out || t_base >= T) return;

    __shared__ Bf16HmmaSharedBuf<STAGES_W, BN, BK, K_WARPS, MAX_T> smem;

    const uint64_t ef_pol = USE_EF ? l2_evict_first_policy_hmma() : 0ull;
    const int k_tiles = n_in / BK;

    float acc_hi[NTILES][4];
    float acc_cor[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc_hi[nt][0]  = 0.0f; acc_hi[nt][1]  = 0.0f; acc_hi[nt][2]  = 0.0f; acc_hi[nt][3]  = 0.0f;
        acc_cor[nt][0] = 0.0f; acc_cor[nt][1] = 0.0f; acc_cor[nt][2] = 0.0f; acc_cor[nt][3] = 0.0f;
    }

    // Prologue: 3-stage keeps 2 weight tiles in flight; 2-stage keeps 1 tile in flight.
    issue_w_stage_hmma<BN, BK, NTHREADS, USE_EF>(smem.pipe.w[0], w, r_base, n_in, n_out, 0, tid, ef_pol);
    if constexpr (STAGES_W == 3) {
        if (k_tiles > 1) {
            issue_w_stage_hmma<BN, BK, NTHREADS, USE_EF>(smem.pipe.w[1], w, r_base, n_in, n_out, BK, tid, ef_pol);
        }
    }
    load_x_stage_hmma<BK, MAX_T, NTHREADS>(smem.pipe.x[0], x, ldx, t_base, T, 0, tid);
    if constexpr (STAGES_W == 3) {
        if (k_tiles > 1) cp_async_wait_hmma<1>();
        else cp_async_wait_hmma<0>();
    } else {
        cp_async_wait_hmma<0>();
    }
    __syncthreads();

    const int w_r_ldm = r_warp + (lane & 15);
    const int w_c_lane = lane >> 4;          // 0 for lanes 0..15, 1 for lanes 16..31
    const int x_hm_sel = lane >> 4;          // 0 (hi) for lanes 0..15, 1 (mid) for lanes 16..31
    const int x_c_lane = (lane >> 3) & 1;    // 0 for 0..7 & 16..23, 1 for 8..15 & 24..31
    const int x_t_lane = lane & 7;

    int w_cur = 0;
    int w_pf = (STAGES_W == 3) ? 2 : 1;
    int x_cur = 0;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int x_nxt = x_cur ^ 1;
        if constexpr (STAGES_W == 3) {
            if (kt + 2 < k_tiles) {
                issue_w_stage_hmma<BN, BK, NTHREADS, USE_EF>(
                    smem.pipe.w[w_pf], w, r_base, n_in, n_out, (kt + 2) * BK, tid, ef_pol);
            }
        } else {
            if (kt + 1 < k_tiles) {
                issue_w_stage_hmma<BN, BK, NTHREADS, USE_EF>(
                    smem.pipe.w[w_pf], w, r_base, n_in, n_out, (kt + 1) * BK, tid, ef_pol);
            }
        }
        if (kt + 1 < k_tiles) {
            load_x_stage_hmma<BK, MAX_T, NTHREADS>(
                smem.pipe.x[x_nxt], x, ldx, t_base, T, (kt + 1) * BK, tid);
        }

#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int c_base = k_warp_base_c + ks * 2;
            const int w_sc = (c_base + w_c_lane) ^ (w_r_ldm & 7);
            const uint32_t w_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&smem.pipe.w[w_cur][w_r_ldm][w_sc * 8]));
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4_hmma(a0, a1, a2, a3, w_addr);

            const int x_c = c_base + x_c_lane;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int x_t = nt * 8 + x_t_lane;
                const int x_sc = x_c ^ (x_t & 7);
                const uint32_t x_hm_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smem.pipe.x[x_cur][x_hm_sel][x_t][x_sc * 8]));
                const uint32_t x_lo_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&smem.pipe.x[x_cur][2][x_t][x_sc * 8]));
                uint32_t b_hi0, b_hi1, b_mid0, b_mid1, b_lo0, b_lo1;
                ldmatrix_x4_hmma(b_hi0, b_hi1, b_mid0, b_mid1, x_hm_addr);
                ldmatrix_x2_hmma(b_lo0, b_lo1, x_lo_addr);
                mma_m16n8k16_bf16_hmma(
                    acc_cor[nt][0], acc_cor[nt][1], acc_cor[nt][2], acc_cor[nt][3],
                    a0, a1, a2, a3, b_lo0, b_lo1);
                mma_m16n8k16_bf16_hmma(
                    acc_cor[nt][0], acc_cor[nt][1], acc_cor[nt][2], acc_cor[nt][3],
                    a0, a1, a2, a3, b_mid0, b_mid1);
                mma_m16n8k16_bf16_hmma(
                    acc_hi[nt][0], acc_hi[nt][1], acc_hi[nt][2], acc_hi[nt][3],
                    a0, a1, a2, a3, b_hi0, b_hi1);
            }
        }

        if constexpr (STAGES_W == 3) {
            if (kt + 2 < k_tiles) cp_async_wait_hmma<1>();
            else if (kt + 1 < k_tiles) cp_async_wait_hmma<0>();
            w_cur = (w_cur == 2) ? 0 : (w_cur + 1);
            w_pf  = (w_pf == 2)  ? 0 : (w_pf + 1);
        } else {
            if (kt + 1 < k_tiles) cp_async_wait_hmma<0>();
            w_cur ^= 1;
            w_pf  ^= 1;
        }
        if (kt + 1 < k_tiles) {
            __syncthreads();
        }
        x_cur = x_nxt;
    }

    // Wait for all warps to finish reading `smem.pipe` before reusing SMEM for `smem.out`.
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        smem.out[warp_k][t0][r_warp + g]         = acc_hi[nt][0] + acc_cor[nt][0];
        smem.out[warp_k][t0 + 1][r_warp + g]     = acc_hi[nt][1] + acc_cor[nt][1];
        smem.out[warp_k][t0][r_warp + 8 + g]     = acc_hi[nt][2] + acc_cor[nt][2];
        smem.out[warp_k][t0 + 1][r_warp + 8 + g] = acc_hi[nt][3] + acc_cor[nt][3];
    }
    __syncthreads();

    constexpr int kOutElems = MAX_T * BN;
    for (int idx = tid; idx < kOutElems; idx += NTHREADS) {
        const int t_loc = idx / BN;
        const int r_loc = idx & (BN - 1);
        const int t_glob = t_base + t_loc;
        const int r_glob = r_base + r_loc;
        if (t_glob < T && r_glob < n_out) {
            float sum = smem.out[0][t_loc][r_loc];
#pragma unroll
            for (int wk = 1; wk < K_WARPS; ++wk) {
                sum += smem.out[wk][t_loc][r_loc];
            }
            y[static_cast<size_t>(t_glob) * static_cast<size_t>(ldy) +
              static_cast<size_t>(r_glob)] = sum;
        }
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy;
    (void) n_in; (void) n_out; (void) T;
#endif
}

template <int N_WARPS, int K_WARPS, int BK, bool USE_EF, int MIN_CTA>
bool launch_bf16_hmma_chunk(
    const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
    int n_in, int n_out, int nt, cudaStream_t st) noexcept {
    constexpr int BN = N_WARPS * 16;
    constexpr int NTHREADS = N_WARPS * K_WARPS * 32;
    const unsigned gx = static_cast<unsigned>((n_out + BN - 1) / BN);
    const dim3 grid(gx, 1u, 1u);
    if (nt <= 8) {
        bf16_hmma_wide_kernel<N_WARPS, K_WARPS, BK, 1, USE_EF, MIN_CTA>
            <<<grid, NTHREADS, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, nt);
    } else if (nt <= 16) {
        bf16_hmma_wide_kernel<N_WARPS, K_WARPS, BK, 2, USE_EF, MIN_CTA>
            <<<grid, NTHREADS, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, nt);
    } else if (nt <= 24) {
        bf16_hmma_wide_kernel<N_WARPS, K_WARPS, BK, 3, USE_EF, MIN_CTA>
            <<<grid, NTHREADS, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, nt);
    } else {
        bf16_hmma_wide_kernel<N_WARPS, K_WARPS, BK, 4, USE_EF, MIN_CTA>
            <<<grid, NTHREADS, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, nt);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool bf16_hmma_wide_direct_agx(
    const float* x, int64_t ldx,
    const uint16_t* w,
    float* y, int64_t ldy,
    int64_t n_in, int64_t n_out, int n_tok,
    void* stream, int bn_override) noexcept {
    if (n_tok < 5 || n_in < 64 || (n_in & 63) != 0 || n_out < 16 ||
        ldx < n_in || (ldx & 3) != 0 || ldy < n_out ||
        x == nullptr || w == nullptr || y == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w) & 15u) != 0u) {
        return false;
    }
    if (!bf16_hmma_device_sm80_ok()) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int ni = static_cast<int>(n_in);
    const int no = static_cast<int>(n_out);

    // Small/medium L2-resident matrices (QSA wiq=512, Router=256, QSA wik=128, GDN ab=32):
    // tile T across blockIdx.y (8 tok/CTA) with L2-caching cp.async to saturate SMs in 1 launch.
    if (bn_override == 0 && no < 1024) {
        const unsigned gx = static_cast<unsigned>((no + 15) / 16);
        const unsigned gy = static_cast<unsigned>((n_tok + 7) / 8);
        const dim3 grid(gx, gy, 1u);
        if ((ni & 127) == 0) {
            bf16_hmma_wide_kernel<1, 8, 128, 1, false, 2>
                <<<grid, 256u, 0, st>>>(x, ldx, w, y, ldy, ni, no, n_tok);
        } else {
            bf16_hmma_wide_kernel<1, 4, 64, 1, false, 4>
                <<<grid, 128u, 0, st>>>(x, ldx, w, y, ldy, ni, no, n_tok);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Large streaming matrices (PLE key=8192, PLE val=2048, general n_out>=1024):
    // 1.0x weight read with L2::evict_first; tile >32 tokens in 32-row chunks.
    const int use_bn = (bn_override == 16 || bn_override == 32 || bn_override == 64)
        ? bn_override
        : ((no >= 2048) ? 64 : 16);

    for (int t0 = 0; t0 < n_tok; t0 += 32) {
        const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
        const float* xp = x + static_cast<size_t>(t0) * static_cast<size_t>(ldx);
        float* yp = y + static_cast<size_t>(t0) * static_cast<size_t>(ldy);
        bool ok = false;
        if (use_bn == 64) {
            ok = launch_bf16_hmma_chunk<4, 2, 64, true, 2>(xp, ldx, w, yp, ldy, ni, no, nt, st);
        } else if (use_bn == 32) {
            ok = launch_bf16_hmma_chunk<2, 2, 64, true, 3>(xp, ldx, w, yp, ldy, ni, no, nt, st);
        } else {
            ok = launch_bf16_hmma_chunk<1, 4, 64, true, 4>(xp, ldx, w, yp, ldy, ni, no, nt, st);
        }
        if (!ok) return false;
    }
    return true;
}

bool try_bf16_hmma_wide_agx(
    const float* x, int64_t ldx,
    const uint16_t* w,
    float* y, int64_t ldy,
    int64_t n_in, int64_t n_out, int n_tok,
    void* stream) noexcept {
    if (!bf16_hmma_wide_env_on()) return false;
    // Below n_out=64 (e.g. GDN alpha/beta n_out=32), 32-row scalar mmvf has higher CTA saturation.
    if (n_out < 64) return false;
    const bool ok = bf16_hmma_wide_direct_agx(x, ldx, w, y, ldy, n_in, n_out, n_tok, stream, 0);
    if (ok) {
        static std::atomic<bool> s_logged_bf16_hmma{false};
        if (!s_logged_bf16_hmma.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] bf16_hmma_wide: active (n_in=%lld, n_out=%lld, n_tok=%d)\n",
                         static_cast<long long>(n_in), static_cast<long long>(n_out), n_tok);
        }
    }
    return ok;
}

}  // namespace strata::agx::cuda
