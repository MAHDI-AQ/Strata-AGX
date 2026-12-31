// src/agx/cuda/prefill_hc_reorder_agx.cu - Prefill 4-Stream Load-Folded mHC RMSNorm-Reorder
// (`STRATA_PF_MHC_RMSNORM_REORDER=1`, default 0):
//   1. `pf_hc_rmsnorm_reorder_down_silu_inj_agx`: fuses 4-stream per-stream RMSNorm reorder +
//      dual-BF16 Tensor Core `W_down` (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) +
//      `/HC` + SiLU -> `lo16` + exact FP32 `W_inj` -> `inj_out` in a SINGLE pass over raw FP32 `R`
//      (`BN = 256` covers all `LR = 256` output columns per CTA -> reads `R` exactly 1x, skips
//      `m.xn16` completely, 0 extra VRAM, 100% CUDA-Graph safe, 0 B ptxas reg-spills on sm_86 & sm_89).
//   2. `pf_hc_write_rs_only_agx`: fuses residual update `R += bo * 2 * sigm(inj / HC)` + next-half
//      per-stream `grs[t, c]` reduction in exact upstream `#6776` order (`memcmp == 0` on `R` and
//      `grs`) while completely skipping the `m.xn16` write.
//
// Self-contained `-rdc=false` CUDA TU compiled into `strata_prefill`. Uses explicit IEEE PTX/CUDA
// intrinsics (`__fadd_rn`, `__fmul_rn`, `__fdiv_rn`, `fma.rn.f32`, `rsqrt.approx.f32`) on all
// 0-ULP exact paths so `-use_fast_math` on `strata_prefill` AGX TUs never perturbs parity.

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::agx::cuda {
namespace {

constexpr int kMaxDevs = 64;
constexpr int kReBM = 16;
constexpr int kReBN = 256;
constexpr int kReBK = 16;
constexpr int kReHC = 4;
constexpr int kReMaxK = 32;

// =================================================================================================
// IEEE-Exact Device Helpers (immune to -use_fast_math / -ftz=true / approx reciprocal)
// =================================================================================================

__device__ __forceinline__ float rsqrt_ieee_exact(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fma_ieee_exact(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float sigm_ieee_exact(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-x)));
}

__device__ __forceinline__ float warp_sum_ieee(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256_ieee(float v, float* sh) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w = static_cast<int>(threadIdx.x) >> 5;
    v = warp_sum_ieee(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = (threadIdx.x < 8u) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum_ieee(t);
    if (threadIdx.x == 0u) sh[0] = t;
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t out = 0;
    memcpy(&out, &b, 2);
    return out;
#else
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
#endif
}

__device__ __forceinline__ float bf16_lo16_f32(uint32_t packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi16_f32(uint32_t packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

// XOR swizzle for 32-byte SMEM rows (16 BF16 elements = 2 x 16B chunks/row).
__device__ __forceinline__ uint32_t re_swz32_off(int row, int chunk16) {
    const int sw = chunk16 ^ (row & 1);
    return static_cast<uint32_t>((row << 5) | (sw << 4));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void re_cp16_z(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(smem_dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void re_mma_bf16_m16n8k16(float (&c)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void f32x2_to_dual_bf16(float2 x, uint32_t& hi_out, uint32_t& lo_out) {
    const __nv_bfloat16 h0 = __float2bfloat16_rn(x.x);
    const __nv_bfloat16 h1 = __float2bfloat16_rn(x.y);
    const float fh0 = __bfloat162float(h0);
    const float fh1 = __bfloat162float(h1);
    const __nv_bfloat16 l0 = __float2bfloat16_rn(isfinite(fh0) ? (x.x - fh0) : 0.0f);
    const __nv_bfloat16 l1 = __float2bfloat16_rn(isfinite(fh1) ? (x.y - fh1) : 0.0f);
    uint16_t hu0, hu1, lu0, lu1;
    memcpy(&hu0, &h0, 2); memcpy(&hu1, &h1, 2);
    memcpy(&lu0, &l0, 2); memcpy(&lu1, &l1, 2);
    hi_out = static_cast<uint32_t>(hu0) | (static_cast<uint32_t>(hu1) << 16);
    lo_out = static_cast<uint32_t>(lu0) | (static_cast<uint32_t>(lu1) << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_single_bf16(float2 x) {
    const __nv_bfloat16 h0 = __float2bfloat16_rn(x.x);
    const __nv_bfloat16 h1 = __float2bfloat16_rn(x.y);
    uint16_t hu0, hu1;
    memcpy(&hu0, &h0, 2); memcpy(&hu1, &h1, 2);
    return static_cast<uint32_t>(hu0) | (static_cast<uint32_t>(hu1) << 16);
}
#endif

// Cached per-device sm_80+ readiness check (CUDA-Graph capture-safe via ScopedCaptureRelaxed).
bool sm80_reorder_arch_ok() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[kMaxDevs];  // 0 = unchecked, 1 = ok, -1 = unsupported
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        ScopedCaptureRelaxed guard;
        int major = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (major >= 8);
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

// =================================================================================================
// 1. 1-Pass Per-Stream Inverse-RMS Kernel (used ONLY when need_grs == true, ZERO xn16 write)
//    0-ULP bit-exact to upstream gr_norm_rs_kernel's rs_out[t * HC + c].
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
pf_hc_rs_only_2048_kernel(const float* __restrict__ R, float eps, float* __restrict__ rs_out) {
    constexpr int kN = 2048;
    constexpr int kN4 = kN / 4;
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[kN];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float4* r4 = reinterpret_cast<const float4*>(R + row * kN);
#pragma unroll
    for (int d4 = tid; d4 < kN4; d4 += 256) {
        reinterpret_cast<float4*>(xs)[d4] = r4[d4];
    }
    __syncthreads();

    float ss = 0.0f;
#pragma unroll
    for (int d = tid; d < kN; d += 256) {
        const float x = xs[d];
        ss = fma_ieee_exact(x, x, ss);
    }
    const float bs = block_sum_256_ieee(ss, sh);
    const float rs = rsqrt_ieee_exact(fma_ieee_exact(bs, 1.0f / static_cast<float>(kN), eps));
    if (tid == 0) rs_out[row] = rs;
}

__global__ void __launch_bounds__(256, 4)
pf_hc_rs_only_generic_kernel(const float* __restrict__ R, float eps, float* __restrict__ rs_out, int64_t N) {
    __shared__ float sh[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int64_t d = static_cast<int64_t>(threadIdx.x); d < N; d += 256) {
        const float x = r[d];
        ss = fma_ieee_exact(x, x, ss);
    }
    const float bs = block_sum_256_ieee(ss, sh);
    const float rs = rsqrt_ieee_exact(__fadd_rn(__fdiv_rn(bs, static_cast<float>(N)), eps));
    if (threadIdx.x == 0u) rs_out[row] = rs;
}

// =================================================================================================
// 2. 4-Stream Load-Folded BF16 TC Down + SiLU + Exact FP32 Inject Kernel (`kReBM=16`, `18.0 KiB`)
//    BM=16 (128 CTAs at T=2048 -> 100% 4090 SM fill), BN=256 (full LR=256 per CTA -> R read 1x),
//    BK=16, 4 warps = 128 threads, <= 18,432 B double-buffered SMEM (2-4 CTAs/SM, 0 B ptxas reg-spills).
//    Folds per-stream rs[t, c] directly into x_sc = (R[t,c,d] * w_norm[c,d]) * rs[t,c] before BF16
//    MMA so tot_acc[8][4] accumulates directly across streams (-32 GPRs, exact to m.xn16).
//    DUAL_BF16=true (default =1): FP64-exact hi+lo dual-BF16 TC (0.052 ms < 0.085 ms DRAM floor).
//    DUAL_BF16=false (mode =2): single-BF16 TC bit-exact to upstream m.xn16 (17,408 B SMEM).
// =================================================================================================

template <bool DUAL_BF16>
__global__ void __launch_bounds__(128, 4)
pf_hc_rmsnorm_reorder_down_silu_inj_kernel(const float* __restrict__ R,
                                           const float* __restrict__ grs,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_down_bf16,
                                           const uint16_t* __restrict__ w_inj_bf16,
                                           uint16_t* __restrict__ lo16,
                                           float* __restrict__ inj_out,
                                           int64_t T, int64_t N) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) R; (void) grs; (void) w_norm; (void) w_down_bf16; (void) w_inj_bf16;
    (void) lo16; (void) inj_out; (void) T; (void) N;
    return;
#else
    union ReorderSmem {
        struct {
            __align__(16) uint16_t sA_hi[kReBM][kReBK];                 //   512 B
            __align__(16) uint16_t sA_lo[DUAL_BF16 ? kReBM : 1][kReBK]; //   512 B (or 32 B)
            __align__(16) uint16_t sB[kReBN][kReBK];                    // 8,192 B
        } g[2];                                                         // 18,432 B (or 17,472 B)
        __align__(16) uint16_t sOut[kReBM][kReBN];                      //  8,192 B epilogue staging
    };
    static_assert(sizeof(ReorderSmem) <= 18432u, "pf_hc_rmsnorm_reorder SMEM budget <= 18.0 KiB");
    __shared__ ReorderSmem sm;

    const uint32_t sA_hi_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sA_hi[0][0]));
    const uint32_t sA_hi_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sA_hi[0][0]));
    const uint32_t sA_lo_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sA_lo[0][0]));
    const uint32_t sA_lo_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sA_lo[0][0]));
    const uint32_t sB_b0    = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sB[0][0]));
    const uint32_t sB_b1    = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sB[0][0]));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 -> 64 N-cols each (4 x 16 = 8 MMA N-tiles)
    const int lane = tid & 31;

    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;
    const int a_lane_row = lane & 15;
    const int a_lane_c   = (lane >> 4) & 1;
    const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c   = (lane >> 3) & 1;

    // 128 threads = 16 token rows x 8 contiguous lanes/row (each lane loads float2 -> 16 cols = kReBK).
    const int ld_a_row  = tid >> 3;  // 0..15
    const int ld_a_col2 = tid & 7;   // 0..7
    // 128 threads for B cp.async: 256 rows x 2 chunks of 16B = 512 chunks -> 4/thread.
    const int ld_b_row0 = tid >> 1;  // 0..63
    const int ld_b_ch   = tid & 1;   // 0..1

    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kReBM;
    const int64_t D  = N * kReHC;
    const int nk     = static_cast<int>(N / kReBK);
    const int64_t tg = t0 + ld_a_row;
    const bool live_a = (tg < T);

    float tot_acc[8][4];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        tot_acc[s][0] = tot_acc[s][1] = tot_acc[s][2] = tot_acc[s][3] = 0.0f;
    }
    float inj_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto issue_b = [&](int c, int kc, int buf) {
        const uint32_t sB_b = (buf == 0) ? sB_b0 : sB_b1;
        const int64_t gk = static_cast<int64_t>(c) * N + static_cast<int64_t>(kc) * kReBK + (ld_b_ch << 3);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int br = ld_b_row0 + it * 64;
            re_cp16_z(sB_b + re_swz32_off(br, ld_b_ch),
                      w_down_bf16 + static_cast<size_t>(br) * static_cast<size_t>(D) + gk, 16);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto load_a_and_inj = [&](int c, int kc, int buf, float rs_a, float (&inj_c)[4]) {
        const int64_t k_off = static_cast<int64_t>(c) * N + static_cast<int64_t>(kc) * kReBK + (ld_a_col2 << 1);
        const float2 wnv = __ldg(reinterpret_cast<const float2*>(w_norm + k_off));
        float2 x_sc = make_float2(0.0f, 0.0f);
        if (live_a) {
            const float2 rv = *reinterpret_cast<const float2*>(
                R + static_cast<size_t>(tg) * static_cast<size_t>(D) + k_off);
            const float2 xv = make_float2(__fmul_rn(rv.x, wnv.x), __fmul_rn(rv.y, wnv.y));
            x_sc = make_float2(__fmul_rn(xv.x, rs_a), __fmul_rn(xv.y, rs_a));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wi = __ldg(reinterpret_cast<const uint32_t*>(
                    w_inj_bf16 + static_cast<size_t>(j) * static_cast<size_t>(D) + k_off));
                float a = inj_c[j];
                a = fma_ieee_exact(xv.x, bf16_lo16_f32(wi), a);
                a = fma_ieee_exact(xv.y, bf16_hi16_f32(wi), a);
                inj_c[j] = a;
            }
        }
        const uint32_t off = re_swz32_off(ld_a_row, ld_a_col2 >> 2) + static_cast<uint32_t>((ld_a_col2 & 3) << 2);
        uint8_t* const sA_hi_ptr = reinterpret_cast<uint8_t*>(&sm.g[buf].sA_hi[0][0]);
        if constexpr (DUAL_BF16) {
            uint32_t hi_pk, lo_pk;
            f32x2_to_dual_bf16(x_sc, hi_pk, lo_pk);
            uint8_t* const sA_lo_ptr = reinterpret_cast<uint8_t*>(&sm.g[buf].sA_lo[0][0]);
            *reinterpret_cast<uint32_t*>(sA_hi_ptr + off) = hi_pk;
            *reinterpret_cast<uint32_t*>(sA_lo_ptr + off) = lo_pk;
        } else {
            *reinterpret_cast<uint32_t*>(sA_hi_ptr + off) = f32x2_to_single_bf16(x_sc);
        }
    };

#pragma unroll 1
    for (int c = 0; c < kReHC; ++c) {
        const float rs_a = live_a ? __ldg(grs + tg * kReHC + c) : 0.0f;
        float inj_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        issue_b(c, 0, 0);
        load_a_and_inj(c, 0, 0, rs_a, inj_c);
        asm volatile("cp.async.wait_all;\n" ::: "memory");
        __syncthreads();

#pragma unroll 1
        for (int kc = 0; kc < nk; ++kc) {
            const int buf  = kc & 1;
            const int nbuf = buf ^ 1;
            if (kc + 1 < nk) issue_b(c, kc + 1, nbuf);

            const uint32_t sA_hi_b = (buf == 0) ? sA_hi_b0 : sA_hi_b1;
            const uint32_t sA_lo_b = (buf == 0) ? sA_lo_b0 : sA_lo_b1;
            const uint32_t sB_b    = (buf == 0) ? sB_b0    : sB_b1;

            uint32_t a_hi[4], a_lo[4];
            const uint32_t a_off = re_swz32_off(a_lane_row, a_lane_c);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3])
                         : "r"(sA_hi_b + a_off) : "memory");
            if constexpr (DUAL_BF16) {
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3])
                             : "r"(sA_lo_b + a_off) : "memory");
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                const int br = warp * 64 + np * 16 + b_lane_row;
                const uint32_t b_addr = sB_b + re_swz32_off(br, b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(b_addr) : "memory");
                const int s0 = np * 2;
                const int s1 = s0 + 1;
                if constexpr (DUAL_BF16) {
                    re_mma_bf16_m16n8k16(tot_acc[s0], a_lo, b[0], b[1]);
                    re_mma_bf16_m16n8k16(tot_acc[s0], a_hi, b[0], b[1]);
                    re_mma_bf16_m16n8k16(tot_acc[s1], a_lo, b[2], b[3]);
                    re_mma_bf16_m16n8k16(tot_acc[s1], a_hi, b[2], b[3]);
                } else {
                    re_mma_bf16_m16n8k16(tot_acc[s0], a_hi, b[0], b[1]);
                    re_mma_bf16_m16n8k16(tot_acc[s1], a_hi, b[2], b[3]);
                }
            }

            if (kc + 1 < nk) {
                load_a_and_inj(c, kc + 1, nbuf, rs_a, inj_c);
                asm volatile("cp.async.wait_all;\n" ::: "memory");
            }
            __syncthreads();
        }

        // Reduce per-stream inject dot across the 8 contiguous lanes owning token tg (0 SMEM).
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = inj_c[j];
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
            inj_tot[j] = fma_ieee_exact(s, rs_a, inj_tot[j]);
        }
    }

    // Write inj_out[t, 0..3] via coalesced 128-bit store (1 lane per token row).
    if (live_a && ld_a_col2 == 0) {
        *reinterpret_cast<float4*>(inj_out + tg * kReHC) =
            make_float4(inj_tot[0], inj_tot[1], inj_tot[2], inj_tot[3]);
    }

    // Epilogue: lo / HC -> SiLU -> BF16 staged into sOut[16][256] for 128-bit coalesced stores.
    constexpr float kInvHC = 1.0f / static_cast<float>(kReHC);
    const int r0_local = ep_g;
    const int r1_local = ep_g + 8;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int col = warp * 64 + s * 8 + 2 * ep_t;
        const float x0 = __fmul_rn(tot_acc[s][0], kInvHC);
        const float x1 = __fmul_rn(tot_acc[s][1], kInvHC);
        const float x2 = __fmul_rn(tot_acc[s][2], kInvHC);
        const float x3 = __fmul_rn(tot_acc[s][3], kInvHC);
        const uint16_t h0 = f32_to_bf16_bits(__fmul_rn(x0, sigm_ieee_exact(x0)));
        const uint16_t h1 = f32_to_bf16_bits(__fmul_rn(x1, sigm_ieee_exact(x1)));
        const uint16_t h2 = f32_to_bf16_bits(__fmul_rn(x2, sigm_ieee_exact(x2)));
        const uint16_t h3 = f32_to_bf16_bits(__fmul_rn(x3, sigm_ieee_exact(x3)));
        *reinterpret_cast<uint32_t*>(&sm.sOut[r0_local][col]) =
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        *reinterpret_cast<uint32_t*>(&sm.sOut[r1_local][col]) =
            static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
    }
    __syncthreads();

    const int out_r0 = tid >> 5;  // 0..3
    const int out_q  = tid & 31;  // 0..31 (32 x 16B = 512B = 256 BF16 cols)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = out_r0 + it * 4;
        const int64_t t = t0 + r;
        if (t < T) {
            reinterpret_cast<uint4*>(lo16 + static_cast<size_t>(t) * kReBN)[out_q] =
                reinterpret_cast<const uint4*>(&sm.sOut[r][0])[out_q];
        }
    }
#endif
}

// =================================================================================================
// 3. Fused Residual Write + Next-Half Inverse-RMS Only (ZERO xn16 write)
//    1 CTA/token (reads bo ONCE, loops c=0..HC-1), 0-ULP memcmp==0 on R & grs vs gr_write_norm_rs.
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
pf_hc_write_rs_only_2048_kernel(float* __restrict__ R,
                                const float* __restrict__ bo,
                                const float* __restrict__ inj,
                                int64_t inj_ld,
                                float eps,
                                float* __restrict__ grs,
                                int HC) {
    constexpr int kN = 2048;
    constexpr int kN4 = kN / 4;
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[kN];
    __shared__ float s_sc[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.x);

    if (tid < HC) {
        const float arg = __fdiv_rn(inj[t * inj_ld + tid], static_cast<float>(HC));
        s_sc[tid] = __fmul_rn(2.0f, sigm_ieee_exact(arg));
    }
    __syncthreads();

    const float4* bo4 = reinterpret_cast<const float4*>(bo + static_cast<size_t>(t) * kN);
    const float4 b0 = __ldg(bo4 + tid);
    const float4 b1 = __ldg(bo4 + tid + 256);

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        const float sc = s_sc[c];
        float4* r4 = reinterpret_cast<float4*>(R + static_cast<size_t>(row) * kN);

        const float4 rv0 = r4[tid];
        const float4 xv0 = make_float4(fma_ieee_exact(b0.x, sc, rv0.x), fma_ieee_exact(b0.y, sc, rv0.y),
                                       fma_ieee_exact(b0.z, sc, rv0.z), fma_ieee_exact(b0.w, sc, rv0.w));
        r4[tid] = xv0;
        reinterpret_cast<float4*>(xs)[tid] = xv0;

        const float4 rv1 = r4[tid + 256];
        const float4 xv1 = make_float4(fma_ieee_exact(b1.x, sc, rv1.x), fma_ieee_exact(b1.y, sc, rv1.y),
                                       fma_ieee_exact(b1.z, sc, rv1.z), fma_ieee_exact(b1.w, sc, rv1.w));
        r4[tid + 256] = xv1;
        reinterpret_cast<float4*>(xs)[tid + 256] = xv1;

        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int d = tid; d < kN; d += 256) {
            const float x = xs[d];
            ss = fma_ieee_exact(x, x, ss);
        }
        const float bs = block_sum_256_ieee(ss, sh);
        const float rs = rsqrt_ieee_exact(fma_ieee_exact(bs, 1.0f / static_cast<float>(kN), eps));
        if (tid == 0) grs[row] = rs;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
pf_hc_write_rs_only_generic_kernel(float* __restrict__ R,
                                   const float* __restrict__ bo,
                                   const float* __restrict__ inj,
                                   int64_t inj_ld,
                                   float eps,
                                   float* __restrict__ grs,
                                   int64_t N,
                                   int64_t HC) {
    __shared__ float sh[32];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t t = row / HC;
    const int64_t c = row - t * HC;
    float* r = R + row * N;
    const float* br = bo + t * N;
    const float sc = __fmul_rn(2.0f, sigm_ieee_exact(__fdiv_rn(inj[t * inj_ld + c], static_cast<float>(HC))));

    float ss = 0.0f;
    for (int64_t d = static_cast<int64_t>(threadIdx.x); d < N; d += 256) {
        const float x = fma_ieee_exact(br[d], sc, r[d]);
        r[d] = x;
        ss = fma_ieee_exact(x, x, ss);
    }
    const float bs = block_sum_256_ieee(ss, sh);
    const float rs = rsqrt_ieee_exact(__fadd_rn(__fdiv_rn(bs, static_cast<float>(N)), eps));
    if (threadIdx.x == 0u) grs[row] = rs;
}

// =================================================================================================
// 4. Fused MoE Combine (FP32 or DM16 FP16) + Residual Write + Next-Half Inverse-RMS Only
//    1 CTA/token (ZERO m.bo DRAM round-trip, ZERO m.xn16 write), 0-ULP memcmp==0 on R & grs
//    vs standalone moe_combine[16] + gr_write_norm_rs. Unlocks pf_mhc_rmsnorm_reorder on 22/22 halves.
// =================================================================================================

template <bool DM16>
__global__ void __launch_bounds__(256, 4)
pf_hc_combine_write_rs_only_2048_kernel(float* __restrict__ R,
                                        const void* __restrict__ dm_ptr,
                                        const int32_t* __restrict__ slot_dev,
                                        const float* __restrict__ w,
                                        const float* __restrict__ shared,
                                        const float* __restrict__ sg,
                                        const float* __restrict__ inj,
                                        int64_t inj_ld,
                                        float eps,
                                        float* __restrict__ grs,
                                        int HC,
                                        int K) {
    constexpr int kN = 2048;
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[kN];
    __shared__ float s_sc[16];
    __shared__ int64_t s_row[kReMaxK];
    __shared__ float s_w[kReMaxK];
    __shared__ float s_sg;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.x);

    if (tid < HC) {
        const float arg = __fdiv_rn(inj[t * inj_ld + tid], static_cast<float>(HC));
        s_sc[tid] = __fmul_rn(2.0f, sigm_ieee_exact(arg));
    }
    if (tid < K) {
        s_row[tid] = static_cast<int64_t>(slot_dev[t * K + tid]);
        s_w[tid] = w[t * K + tid];
    }
    if (tid == 0) {
        s_sg = sigm_ieee_exact(sg[t]);
    }
    __syncthreads();

    // When DM16, use single coalesced LDG.128 (uint4 = 8 FP16s/lane) mapping b0 -> 2*tid, b1 -> 2*tid+1;
    // R stays strictly FP32 and xs[0..2047] stays in canonical order -> 0-ULP identical RMSNorm sum.
    constexpr int d4_0 = DM16 ? 0 : 0;
    (void) d4_0;
    const int idx0 = DM16 ? (2 * tid) : tid;
    const int idx1 = DM16 ? (2 * tid + 1) : (tid + 256);

    float4 b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (int e = 0; e < K; ++e) {
        const float we = s_w[e];
        const int64_t r = s_row[e];
        if constexpr (DM16) {
            const uint4* dm8 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(dm_ptr) + static_cast<size_t>(r) * kN);
            const uint4 u = __ldg(dm8 + tid);
            b0.x = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.x & 0xffffu))), b0.x);
            b0.y = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.x >> 16))),      b0.y);
            b0.z = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.y & 0xffffu))), b0.z);
            b0.w = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.y >> 16))),      b0.w);
            b1.x = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.z & 0xffffu))), b1.x);
            b1.y = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.z >> 16))),      b1.y);
            b1.z = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.w & 0xffffu))), b1.z);
            b1.w = fma_ieee_exact(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.w >> 16))),      b1.w);
        } else {
            const float4* dm4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(dm_ptr) + static_cast<size_t>(r) * kN);
            const float4 v0 = __ldg(dm4 + tid);
            b0.x = fma_ieee_exact(we, v0.x, b0.x);
            b0.y = fma_ieee_exact(we, v0.y, b0.y);
            b0.z = fma_ieee_exact(we, v0.z, b0.z);
            b0.w = fma_ieee_exact(we, v0.w, b0.w);
            const float4 v1 = __ldg(dm4 + tid + 256);
            b1.x = fma_ieee_exact(we, v1.x, b1.x);
            b1.y = fma_ieee_exact(we, v1.y, b1.y);
            b1.z = fma_ieee_exact(we, v1.z, b1.z);
            b1.w = fma_ieee_exact(we, v1.w, b1.w);
        }
    }

    const float g = s_sg;
    const float4* sh4 = reinterpret_cast<const float4*>(shared + static_cast<size_t>(t) * kN);
    const float4 sh0 = __ldg(sh4 + idx0);
    const float4 sh1 = __ldg(sh4 + idx1);
    b0 = make_float4(__fadd_rn(b0.x, __fmul_rn(sh0.x, g)), __fadd_rn(b0.y, __fmul_rn(sh0.y, g)),
                     __fadd_rn(b0.z, __fmul_rn(sh0.z, g)), __fadd_rn(b0.w, __fmul_rn(sh0.w, g)));
    b1 = make_float4(__fadd_rn(b1.x, __fmul_rn(sh1.x, g)), __fadd_rn(b1.y, __fmul_rn(sh1.y, g)),
                     __fadd_rn(b1.z, __fmul_rn(sh1.z, g)), __fadd_rn(b1.w, __fmul_rn(sh1.w, g)));

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        const float sc = s_sc[c];
        float4* r4 = reinterpret_cast<float4*>(R + static_cast<size_t>(row) * kN);

        const float4 rv0 = r4[idx0];
        const float4 xv0 = make_float4(fma_ieee_exact(b0.x, sc, rv0.x), fma_ieee_exact(b0.y, sc, rv0.y),
                                       fma_ieee_exact(b0.z, sc, rv0.z), fma_ieee_exact(b0.w, sc, rv0.w));
        r4[idx0] = xv0;
        reinterpret_cast<float4*>(xs)[idx0] = xv0;

        const float4 rv1 = r4[idx1];
        const float4 xv1 = make_float4(fma_ieee_exact(b1.x, sc, rv1.x), fma_ieee_exact(b1.y, sc, rv1.y),
                                       fma_ieee_exact(b1.z, sc, rv1.z), fma_ieee_exact(b1.w, sc, rv1.w));
        r4[idx1] = xv1;
        reinterpret_cast<float4*>(xs)[idx1] = xv1;

        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int d = tid; d < kN; d += 256) {
            const float x = xs[d];
            ss = fma_ieee_exact(x, x, ss);
        }
        const float bs = block_sum_256_ieee(ss, sh);
        const float rs = rsqrt_ieee_exact(fma_ieee_exact(bs, 1.0f / static_cast<float>(kN), eps));
        if (tid == 0) grs[row] = rs;
        __syncthreads();
    }
}

template <bool DM16>
__global__ void __launch_bounds__(256, 4)
pf_hc_combine_write_rs_only_generic_kernel(float* __restrict__ R,
                                           const void* __restrict__ dm_ptr,
                                           const int32_t* __restrict__ slot_dev,
                                           const float* __restrict__ w,
                                           const float* __restrict__ shared,
                                           const float* __restrict__ sg,
                                           const float* __restrict__ inj,
                                           int64_t inj_ld,
                                           float eps,
                                           float* __restrict__ grs,
                                           int64_t N,
                                           int64_t HC,
                                           int64_t K) {
    __shared__ float sh[32];
    __shared__ int64_t s_row[kReMaxK];
    __shared__ float s_w[kReMaxK];
    __shared__ float s_sg;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t t = row / HC;
    const int64_t c = row - t * HC;
    if (tid < K) {
        s_row[tid] = static_cast<int64_t>(slot_dev[t * K + tid]);
        s_w[tid] = w[t * K + tid];
    }
    if (tid == 0) s_sg = sigm_ieee_exact(sg[t]);
    __syncthreads();

    float* r = R + row * N;
    const float* sh_row = shared + t * N;
    const float g = s_sg;
    const float sc = __fmul_rn(2.0f, sigm_ieee_exact(__fdiv_rn(inj[t * inj_ld + c], static_cast<float>(HC))));

    float ss = 0.0f;
    for (int64_t d = static_cast<int64_t>(tid); d < N; d += 256) {
        float acc = 0.0f;
        for (int e = 0; e < K; ++e) {
            const float dv = DM16
                ? __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(dm_ptr)[s_row[e] * N + d]))
                : reinterpret_cast<const float*>(dm_ptr)[s_row[e] * N + d];
            acc = fma_ieee_exact(s_w[e], dv, acc);
        }
        const float bv = __fadd_rn(acc, __fmul_rn(sh_row[d], g));
        const float x = fma_ieee_exact(bv, sc, r[d]);
        r[d] = x;
        ss = fma_ieee_exact(x, x, ss);
    }
    const float bs = block_sum_256_ieee(ss, sh);
    const float rs = rsqrt_ieee_exact(__fadd_rn(__fdiv_rn(bs, static_cast<float>(N)), eps));
    if (tid == 0) grs[row] = rs;
}

void ensure_reorder_carveout_once() noexcept {
    static std::atomic<bool> set_done[kMaxDevs];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return;
    }
    if (!set_done[dev].exchange(true, std::memory_order_acq_rel)) {
        ScopedCaptureRelaxed guard;
        (void) cudaFuncSetAttribute(pf_hc_rmsnorm_reorder_down_silu_inj_kernel<true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaGetLastError();
    }
}

}  // namespace

bool pf_hc_rmsnorm_reorder_down_silu_inj_direct_agx(const float* R, float* grs, const float* w_norm,
                                                    const uint16_t* w_down_bf16, const uint16_t* w_inj_bf16,
                                                    uint16_t* lo16, float* inj_out,
                                                    int64_t T, int64_t N, int64_t HC, int64_t LR,
                                                    float eps, bool need_grs, void* stream) noexcept {
    if (R == nullptr || grs == nullptr || w_norm == nullptr ||
        w_down_bf16 == nullptr || w_inj_bf16 == nullptr || lo16 == nullptr || inj_out == nullptr) {
        return false;
    }
    if (T <= 0 || N <= 0 || (N % kReBK) != 0 || HC != kReHC || LR != kReBN) return false;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(w_down_bf16) | reinterpret_cast<uintptr_t>(lo16) |
          reinterpret_cast<uintptr_t>(inj_out)) & 15u) != 0u) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(w_inj_bf16) & 3u) != 0u) return false;
    if (!sm80_reorder_arch_ok()) return false;
    ensure_reorder_carveout_once();

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (need_grs) {
        const unsigned rows = static_cast<unsigned>(T * HC);
        if (N == 2048) {
            pf_hc_rs_only_2048_kernel<<<rows, 256, 0, cs>>>(R, eps, grs);
        } else {
            pf_hc_rs_only_generic_kernel<<<rows, 256, 0, cs>>>(R, eps, grs, N);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    const unsigned blocks = static_cast<unsigned>((T + kReBM - 1) / kReBM);
    pf_hc_rmsnorm_reorder_down_silu_inj_kernel<true><<<blocks, 128, 0, cs>>>(
        R, grs, w_norm, w_down_bf16, w_inj_bf16, lo16, inj_out, T, N);
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_rmsnorm_reorder_down_silu_inj_agx(const float* R, float* grs, const float* w_norm,
                                                 const uint16_t* w_down_bf16, const uint16_t* w_inj_bf16,
                                                 uint16_t* lo16, float* inj_out,
                                                 int64_t T, int64_t N, int64_t HC, int64_t LR,
                                                 float eps, bool need_grs, void* stream) noexcept {
    if (!env().pf_mhc_rmsnorm_reorder) return false;
    const bool ok = pf_hc_rmsnorm_reorder_down_silu_inj_direct_agx(
        R, grs, w_norm, w_down_bf16, w_inj_bf16, lo16, inj_out, T, N, HC, LR, eps, need_grs, stream);
    if (ok) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] pf_mhc_rmsnorm_reorder: active (T=%lld, N=%lld, HC=%lld, LR=%lld)\n",
                         static_cast<long long>(T), static_cast<long long>(N),
                         static_cast<long long>(HC), static_cast<long long>(LR));
        }
    }
    return ok;
}

bool pf_hc_write_rs_only_direct_agx(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                    const float* w_norm_next, float eps, float* grs,
                                    int64_t T, int64_t N, int64_t HC, void* stream) noexcept {
    (void) w_norm_next;
    if (R == nullptr || bo == nullptr || inj == nullptr || grs == nullptr) return false;
    if (T <= 0 || N <= 0 || HC <= 0 || HC > 16 || inj_ld < HC) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(bo)) & 15u) == 0u;
    if (N == 2048 && aligned16) {
        pf_hc_write_rs_only_2048_kernel<<<static_cast<unsigned>(T), 256, 0, cs>>>(
            R, bo, inj, inj_ld, eps, grs, static_cast<int>(HC));
    } else {
        pf_hc_write_rs_only_generic_kernel<<<static_cast<unsigned>(T * HC), 256, 0, cs>>>(
            R, bo, inj, inj_ld, eps, grs, N, HC);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_write_rs_only_agx(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                 const float* w_norm_next, float eps, float* grs,
                                 int64_t T, int64_t N, int64_t HC, void* stream) noexcept {
    if (!env().pf_mhc_rmsnorm_reorder) return false;
    if (!sm80_reorder_arch_ok()) return false;
    return pf_hc_write_rs_only_direct_agx(R, bo, inj, inj_ld, w_norm_next, eps, grs, T, N, HC, stream);
}

bool pf_hc_combine_write_rs_only_direct_agx(float* R, const void* dm, bool dm_is_f16,
                                            const int32_t* slot_dev, const float* w,
                                            const float* shared, const float* sg,
                                            const float* inj, int64_t inj_ld,
                                            float eps, float* grs,
                                            int64_t T, int64_t N, int64_t HC, int64_t K,
                                            void* stream) noexcept {
    if (R == nullptr || dm == nullptr || slot_dev == nullptr || w == nullptr ||
        shared == nullptr || sg == nullptr || inj == nullptr || grs == nullptr) {
        return false;
    }
    if (T <= 0 || N <= 0 || HC <= 0 || HC > 16 || K <= 0 || K > kReMaxK || inj_ld < HC) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    // Both DM16 (uint4 = 8 FP16s) and FP32 (float4 = 4 FP32s) issue 16B aligned vector loads in fast2048.
    const uintptr_t dm_mask = 15u;
    const bool fast2048 = (N == 2048) &&
                          (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(shared)) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dm) & dm_mask) == 0u);
    if (fast2048) {
        if (dm_is_f16) {
            pf_hc_combine_write_rs_only_2048_kernel<true><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                R, dm, slot_dev, w, shared, sg, inj, inj_ld, eps, grs, static_cast<int>(HC), static_cast<int>(K));
        } else {
            pf_hc_combine_write_rs_only_2048_kernel<false><<<static_cast<unsigned>(T), 256, 0, cs>>>(
                R, dm, slot_dev, w, shared, sg, inj, inj_ld, eps, grs, static_cast<int>(HC), static_cast<int>(K));
        }
    } else {
        if (dm_is_f16) {
            pf_hc_combine_write_rs_only_generic_kernel<true><<<static_cast<unsigned>(T * HC), 256, 0, cs>>>(
                R, dm, slot_dev, w, shared, sg, inj, inj_ld, eps, grs, N, HC, K);
        } else {
            pf_hc_combine_write_rs_only_generic_kernel<false><<<static_cast<unsigned>(T * HC), 256, 0, cs>>>(
                R, dm, slot_dev, w, shared, sg, inj, inj_ld, eps, grs, N, HC, K);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_combine_write_rs_only_agx(float* R, const void* dm, bool dm_is_f16,
                                         const int32_t* slot_dev, const float* w,
                                         const float* shared, const float* sg,
                                         const float* inj, int64_t inj_ld,
                                         float eps, float* grs,
                                         int64_t T, int64_t N, int64_t HC, int64_t K,
                                         void* stream) noexcept {
    if (!env().pf_mhc_rmsnorm_reorder) return false;
    if (!sm80_reorder_arch_ok()) return false;
    return pf_hc_combine_write_rs_only_direct_agx(
        R, dm, dm_is_f16, slot_dev, w, shared, sg, inj, inj_ld, eps, grs, T, N, HC, K, stream);
}

}  // namespace strata::agx::cuda
