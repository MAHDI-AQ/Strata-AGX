// src/agx/cuda/hc_upmix_v2_agx.cu - Direct-L2 float2 R + 16B XOR-Swizzled cp.async BF16 Upmix
//
// Opt-in (`STRATA_PF_HC_UPMIX_V2=1` or `=2`, default OFF -> returns false with 0 GPU work):
//   =1 : 3-stage BM=128, BD=32, LD=32 (16B XOR-swizzled, exact 49,152 B static SMEM, 2 CTAs/SM)
//   =2 : 2-stage BM=64,  BD=32, LD=32 (16B XOR-swizzled, exact 24,576 B static SMEM, 4 CTAs/SM)
//
// Improvements over stock `gr_upmix_cuda_kernel` while preserving strict 0-ULP parity:
//   1. Direct-L2 `__ldg(const float2*)` reads of R (exact 32B L2 sector per 4 lanes, 100%
//      coalesced), hoisting all 4 streams c=0..3 before `sigm()`/`fmaf()` for MLP on both
//      sm_89 and sm_86, eliminating R[c] SMEM staging and 4x epilogue `__syncthreads()`.
//   2. Replaces +8 SMEM padding (LD=40) with conflict-free 16B XOR-swizzled LD=32 so a 3-stage
//      `cp.async.wait_group 1` ring fits in 49,152 B (2 CTAs/SM with MaxShared carveout) and
//      a 2-stage BM=64 tile fits in 24,576 B (4 CTAs/SM). Plain `cp.async.cg` only (no L2 hint).
//   3. Hardware `cvt.rn.bf16x2.f32` guarded by `!act_f16` and finite-value check so NaN payloads,
//      subnormals, infinities, and FP16 `hf_sat` remain bit-identical to `gr_upmix_cuda_kernel`.
//   4. Preserves `mixed`, `mixed16`, and `mixed_h` outputs identically.
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills on sm_86 & sm_89).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::agx::cuda {
namespace {

constexpr int kN  = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kHC = static_cast<int>(strata::core::kCompiledGeometry.hc);
constexpr int kD  = kN * kHC;
constexpr int kLR = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);

constexpr int kUcBD = 32;
constexpr int kUcKC = 32;
constexpr int kUcLD = 32;   // 64 B/row, 16B XOR-swizzled (zero +8 padding)

constexpr int kMaxDevices = 32;
constexpr int kSwzL2ThresholdBytes = 16 * 1024 * 1024;  // <16 MiB (sm_86 6 MiB) -> Swz=8; >=16 MiB (sm_89 72 MiB) -> Swz=0
constexpr int kSmallL2Swz = 8;

__device__ __forceinline__ float upmix_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t upmix_bf_fallback(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint16_t upmix_hf(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ uint16_t upmix_hf_sat(float f) {
    return upmix_hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

template <bool ActF16>
__device__ __forceinline__ uint32_t upmix_pack_act16x2(float v0, float v1) {
    if constexpr (ActF16) {
        return static_cast<uint32_t>(upmix_hf_sat(v0)) |
               (static_cast<uint32_t>(upmix_hf_sat(v1)) << 16);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t u0 = __float_as_uint(v0);
        const uint32_t u1 = __float_as_uint(v1);
        // Hardware cvt.rn.bf16x2.f32 is bit-identical to upmix_bf_fallback for all finite
        // values (normals, subnormals, +/-0.0f); fall back on NaN/Inf to preserve NaN payloads.
        if (((u0 & 0x7f800000u) != 0x7f800000u) && ((u1 & 0x7f800000u) != 0x7f800000u)) {
            uint32_t packed;
            // PTX cvt.rn.bf16x2.f32 dst, a_hi, b_lo -> dst[31:16]=bf16(v1), dst[15:0]=bf16(v0).
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(v1), "f"(v0));
            return packed;
        }
#endif
        return static_cast<uint32_t>(upmix_bf_fallback(v0)) |
               (static_cast<uint32_t>(upmix_bf_fallback(v1)) << 16);
    }
}

// 16B XOR swizzle for 64B (32 x uint16_t) SMEM rows: conflict-free for both 16B cp.async stores
// and ldmatrix.m8n8.x4 loads across all 8 consecutive rows of every phase.
__device__ __forceinline__ int upmix_swz_col(int r, int q) {
    return (q ^ ((r >> 1) & 3)) << 3;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void upmix_pf_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];\n" : : "l"(p));
}

__device__ __forceinline__ void upmix_cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(s))), "l"(g));
}

__device__ __forceinline__ void upmix_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int NWait>
__device__ __forceinline__ void upmix_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(NWait));
}

__device__ __forceinline__ void upmix_ldm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
}

__device__ __forceinline__ void upmix_mma(float (&d)[4], const unsigned (&a)[4],
                                          unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Shared core device body parameterized by (BM, Stages, NT, R16, ActF16, Swz).
//   BM=128, Stages=3, NT=256 -> sizeof(UpSmem) == 49,152 B (2 CTAs/SM)
//   BM=64,  Stages=2, NT=128 -> sizeof(UpSmem) == 24,576 B (4 CTAs/SM)
//   Swz=0   -> row-major CTA order + upfront L2 prefetch of R (L2 >= 16 MiB, e.g. sm_89)
//   Swz=8   -> grouped CTA order + no upfront R L2 prefetch (L2 < 16 MiB, e.g. sm_86)
template <int BM, int Stages, int NT, bool R16, bool ActF16, int Swz>
__device__ __forceinline__ void hc_upmix_direct_l2_impl(
    const uint16_t* __restrict__ lo16,
    const uint16_t* __restrict__ wu,
    const void* __restrict__ R_raw,
    const float* __restrict__ rs,
    const float* __restrict__ w,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(kHC == 4 && (kN % kUcBD) == 0 && (kLR % kUcKC) == 0 && kLR >= 64,
                  "hc_upmix_direct_l2 geometry");
    static_assert((BM == 128 && Stages == 3 && NT == 256) ||
                  (BM == 64  && Stages == 2 && NT == 128),
                  "hc_upmix_direct_l2 tile/stage configuration");

    union UpSmem {
        struct {
            __align__(16) uint16_t sA[BM][kUcLD];
            __align__(16) uint16_t sB[kHC * kUcBD][kUcLD];
        } g[Stages];
        struct {
            __align__(16) float    sF[BM][kUcBD];       // XOR-swizzled float4: q ^ (r & 7)
            __align__(16) uint16_t sO[2][BM][kUcBD];    // XOR-swizzled uint4:  q ^ (r & 3)
        } out;
    };
    static_assert(sizeof(UpSmem) == sizeof(uint16_t) * Stages * (BM + kHC * kUcBD) * kUcLD,
                  "out must fit inside g[Stages] with zero extra SMEM");
    static_assert(sizeof(UpSmem) <= 49152u, "UpSmem must fit <= 48 KiB static SMEM");
    static_assert((BM == 128 && Stages == 3) ? (sizeof(UpSmem) == 49152u) : (sizeof(UpSmem) == 24576u),
                  "exact SMEM budget check for 2/4 CTAs/SM");

    __shared__ UpSmem sm;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;

    int t0_blk = static_cast<int>(blockIdx.y);
    int d0     = static_cast<int>(blockIdx.x) * kUcBD;
    if constexpr (Swz > 0) {
        constexpr int nC = kN / kUcBD;
        const int nT  = static_cast<int>(gridDim.y);
        const int l   = static_cast<int>(blockIdx.y) * nC + static_cast<int>(blockIdx.x);
        const int grp = l / (Swz * nT);
        const int q   = l - grp * Swz * nT;
        if constexpr ((nC % Swz) == 0) {
            t0_blk = q / Swz;
            d0     = (grp * Swz + (q % Swz)) * kUcBD;
        } else {
            const int gc = min(Swz, nC - grp * Swz);
            t0_blk = q / gc;
            d0     = (grp * Swz + q % gc) * kUcBD;
        }
    }
    auto row_tok = [&](int r) -> int64_t {
        return static_cast<int64_t>(t0_blk) * BM + r;
    };

    // Ask epilogue R rows into L2 up front when L2 is large enough to hold them across the GEMM;
    // omit in grouped Swz > 0 order on small-L2 GPUs so R prefetches do not thrash shared tiles.
    if constexpr (Swz == 0) {
        for (int i = tid; i < BM * kHC; i += NT) {
            const int64_t t = row_tok(i >> 2);
            if (t < T) {
                if constexpr (R16) {
                    upmix_pf_l2(reinterpret_cast<const uint16_t*>(R_raw) +
                                t * static_cast<int64_t>(kD) + (i & 3) * kN + d0);
                } else {
                    upmix_pf_l2(reinterpret_cast<const float*>(R_raw) +
                                t * static_cast<int64_t>(kD) + (i & 3) * kN + d0);
                }
            }
        }
    }

    const int q_st = tid & 3;
    const uint16_t* const wu_st_base =
        wu + (static_cast<int64_t>(tid >> 7) * kN + d0 + ((tid >> 2) & 31)) * static_cast<int64_t>(kLR) +
        (q_st << 3);
    constexpr int64_t kWuChunkStride = static_cast<int64_t>(NT >> 7) * kN * kLR;

    auto stage = [&](int kc, int buf) {
        constexpr int kAChunks = (BM * (kUcKC / 8)) / NT;          // 2 for both (128,256) and (64,128)
        constexpr int kBChunks = (kHC * kUcBD * (kUcKC / 8)) / NT; // 2 for NT=256, 4 for NT=128
#pragma unroll
        for (int k = 0; k < kAChunks; ++k) {
            const int i = tid + k * NT;
            const int r = i >> 2;
            const int64_t tr = row_tok(r);
            const int64_t t = (tr < T) ? tr : (T - 1);
            upmix_cp16(&sm.g[buf].sA[r][upmix_swz_col(r, q_st)],
                       lo16 + t * static_cast<int64_t>(kLR) + kc * kUcKC + (q_st << 3));
        }
#pragma unroll
        for (int k = 0; k < kBChunks; ++k) {
            const int i = tid + k * NT;
            const int r = i >> 2;
            upmix_cp16(&sm.g[buf].sB[r][upmix_swz_col(r, q_st)],
                       wu_st_base + static_cast<int64_t>(k) * kWuChunkStride + kc * kUcKC);
        }
    };

    float acc[2][kHC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < kHC; ++c)
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][c][s][i] = 0.0f;

    constexpr int kNK = kLR / kUcKC;

    auto compute_slice = [&](int cur) {
#pragma unroll
        for (int ks = 0; ks < kUcKC / 16; ++ks) {
            unsigned a[2][4];
            const int q_a = (ks << 1) + (lane >> 4);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int row_a = wm * 32 + mt * 16 + (lane & 15);
                upmix_ldm4(a[mt], &sm.g[cur].sA[row_a][upmix_swz_col(row_a, q_a)]);
            }
            const int q_b = (ks << 1) + ((lane >> 3) & 1);
#pragma unroll
            for (int c = 0; c < kHC; ++c) {
                unsigned b[4];
                const int row_b = c * kUcBD + wn * 16 + (lane & 7) + ((lane >> 4) << 3);
                upmix_ldm4(b, &sm.g[cur].sB[row_b][upmix_swz_col(row_b, q_b)]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    upmix_mma(acc[mt][c][0], a[mt], b[0], b[1]);
                    upmix_mma(acc[mt][c][1], a[mt], b[2], b[3]);
                }
            }
        }
    };

    if constexpr (Stages == 3) {
        // 3-stage ring: prime stages 0 and 1, then wait_group 1 + unconditional commit_group.
        stage(0, 0);
        upmix_cp_commit();
        stage(1, 1);
        upmix_cp_commit();

        int cur = 0;
        for (int kc = 0; kc < kNK; ++kc) {
            upmix_cp_wait<1>();
            __syncthreads();
            if (kc + 2 < kNK) {
                const int nxt = (cur == 0) ? 2 : (cur - 1);
                stage(kc + 2, nxt);
            }
            upmix_cp_commit();   // unconditional commit preserves FIFO group depth for wait_group 1
            compute_slice(cur);
            cur = (cur == 2) ? 0 : (cur + 1);
        }
        upmix_cp_wait<0>();
    } else {
        // 2-stage ring (BM=64, 24,576 B -> 4 CTAs/SM).
        stage(0, 0);
        upmix_cp_commit();
        for (int kc = 0; kc < kNK; ++kc) {
            const int cur = kc & 1;
            upmix_cp_wait<0>();
            __syncthreads();
            if (kc + 1 < kNK) {
                stage(kc + 1, cur ^ 1);
                upmix_cp_commit();
            }
            compute_slice(cur);
        }
    }

    // Ensure all warps have finished reading sm.g[] before reusing union storage for sm.out.
    __syncthreads();

    // Direct-L2 epilogue: zero R[c] SMEM staging, zero per-stream __syncthreads().
    // Hoist all 4 streams (c=0..3) __ldg loads per (mt, h) row before sigm()/fmaf() for MLP
    // on both sm_89 (L2-hot HC_STRIP=512) and sm_86 (DRAM-streaming R).
    const int col0 = wn * 16 + (lane & 3) * 2;
    const int col1 = col0 + 8;

    float2 w0[kHC];
    float2 w1[kHC];
#pragma unroll
    for (int c = 0; c < kHC; ++c) {
        w0[c] = __ldg(reinterpret_cast<const float2*>(w + static_cast<int64_t>(c) * kN + d0 + col0));
        w1[c] = __ldg(reinterpret_cast<const float2*>(w + static_cast<int64_t>(c) * kN + d0 + col1));
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
            const int64_t t = row_tok(r);
            if (t < T) {
                const float4 rs4 = __ldg(reinterpret_cast<const float4*>(rs + t * static_cast<int64_t>(kHC)));
                const float rsc_arr[kHC] = {rs4.x, rs4.y, rs4.z, rs4.w};

                float2 r_val[kHC][2];
                const int64_t r_tok_base = t * static_cast<int64_t>(kD) + d0 + col0;
                if constexpr (R16) {
                    const uint16_t* R16p = reinterpret_cast<const uint16_t*>(R_raw) + r_tok_base;
                    uint32_t h2_raw[kHC][2];
#pragma unroll
                    for (int c = 0; c < kHC; ++c) {
                        const uint16_t* p = R16p + static_cast<int64_t>(c) * kN;
                        h2_raw[c][0] = __ldg(reinterpret_cast<const uint32_t*>(p));
                        h2_raw[c][1] = __ldg(reinterpret_cast<const uint32_t*>(p + 8));
                    }
#pragma unroll
                    for (int c = 0; c < kHC; ++c) {
                        r_val[c][0] = __half22float2(*reinterpret_cast<const __half2*>(&h2_raw[c][0]));
                        r_val[c][1] = __half22float2(*reinterpret_cast<const __half2*>(&h2_raw[c][1]));
                    }
                } else {
                    const float* Rf = reinterpret_cast<const float*>(R_raw) + r_tok_base;
#pragma unroll
                    for (int c = 0; c < kHC; ++c) {
                        const float* p = Rf + static_cast<int64_t>(c) * kN;
                        r_val[c][0] = __ldg(reinterpret_cast<const float2*>(p));
                        r_val[c][1] = __ldg(reinterpret_cast<const float2*>(p + 8));
                    }
                }

                float sum0_0 = 0.0f, sum0_1 = 0.0f;
                float sum1_0 = 0.0f, sum1_1 = 0.0f;
#pragma unroll
                for (int c = 0; c < kHC; ++c) {
                    const float rsc_eff = R16 ? (rsc_arr[c] * 4.0f) : rsc_arr[c];

                    const float x00 = r_val[c][0].x * rsc_eff * w0[c].x;
                    const float x01 = r_val[c][0].y * rsc_eff * w0[c].y;
                    sum0_0 = fmaf(x00, upmix_sigm(acc[mt][c][0][h * 2 + 0]), sum0_0);
                    sum0_1 = fmaf(x01, upmix_sigm(acc[mt][c][0][h * 2 + 1]), sum0_1);

                    const float x10 = r_val[c][1].x * rsc_eff * w1[c].x;
                    const float x11 = r_val[c][1].y * rsc_eff * w1[c].y;
                    sum1_0 = fmaf(x10, upmix_sigm(acc[mt][c][1][h * 2 + 0]), sum1_0);
                    sum1_1 = fmaf(x11, upmix_sigm(acc[mt][c][1][h * 2 + 1]), sum1_1);
                }

                const float v00 = sum0_0 / static_cast<float>(kHC);
                const float v01 = sum0_1 / static_cast<float>(kHC);
                const float v10 = sum1_0 / static_cast<float>(kHC);
                const float v11 = sum1_1 / static_cast<float>(kHC);

                if (mixed) {
                    const int sw_f0 = (((col0 >> 2) ^ (r & 7)) << 2) | (col0 & 3);
                    const int sw_f1 = (((col1 >> 2) ^ (r & 7)) << 2) | (col1 & 3);
                    *reinterpret_cast<float2*>(&sm.out.sF[r][sw_f0]) = make_float2(v00, v01);
                    *reinterpret_cast<float2*>(&sm.out.sF[r][sw_f1]) = make_float2(v10, v11);
                }
                if (mixed16) {
                    const int sw_o0 = (((col0 >> 3) ^ (r & 3)) << 3) | (col0 & 7);
                    const int sw_o1 = (((col1 >> 3) ^ (r & 3)) << 3) | (col1 & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[0][r][sw_o0]) =
                        upmix_pack_act16x2<ActF16>(v00, v01);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[0][r][sw_o1]) =
                        upmix_pack_act16x2<ActF16>(v10, v11);
                }
                if (mixed_h) {
                    const int sw_o0 = (((col0 >> 3) ^ (r & 3)) << 3) | (col0 & 7);
                    const int sw_o1 = (((col1 >> 3) ^ (r & 3)) << 3) | (col1 & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[1][r][sw_o0]) =
                        static_cast<uint32_t>(upmix_hf(v00)) |
                        (static_cast<uint32_t>(upmix_hf(v01)) << 16);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[1][r][sw_o1]) =
                        static_cast<uint32_t>(upmix_hf(v10)) |
                        (static_cast<uint32_t>(upmix_hf(v11)) << 16);
                }
            }
        }
    }

    __syncthreads();

    if (mixed) {
        constexpr int kF4Chunks = (BM * (kUcBD / 4)) / NT;   // 4 for both (128,256) and (64,128)
        const float4* const sF4 = reinterpret_cast<const float4*>(&sm.out.sF[0][0]);
#pragma unroll
        for (int k = 0; k < kF4Chunks; ++k) {
            const int i = tid + k * NT;
            const int r = i >> 3;
            const int q = i & 7;
            const int64_t t = row_tok(r);
            if (t < T) {
                *reinterpret_cast<float4*>(mixed + t * static_cast<int64_t>(kN) + d0 + (q << 2)) =
                    sF4[i ^ (r & 7)];
            }
        }
    }
    if (mixed16 || mixed_h) {
        constexpr int kU4Chunks = (BM * (kUcBD / 8)) / NT;   // 2 for both (128,256) and (64,128)
        const uint4* const sO0 = reinterpret_cast<const uint4*>(&sm.out.sO[0][0][0]);
        const uint4* const sO1 = reinterpret_cast<const uint4*>(&sm.out.sO[1][0][0]);
#pragma unroll
        for (int k = 0; k < kU4Chunks; ++k) {
            const int i = tid + k * NT;
            const int r = i >> 2;
            const int q = i & 3;
            const int64_t t = row_tok(r);
            if (t < T) {
                const int sw_idx = i ^ (r & 3);
                if (mixed16) {
                    *reinterpret_cast<uint4*>(mixed16 + t * static_cast<int64_t>(kN) + d0 + (q << 3)) =
                        sO0[sw_idx];
                }
                if (mixed_h) {
                    *reinterpret_cast<uint4*>(mixed_h + t * static_cast<int64_t>(kN) + d0 + (q << 3)) =
                        sO1[sw_idx];
                }
            }
        }
    }
#else
    (void) lo16; (void) wu; (void) R_raw; (void) rs; (void) w;
    (void) mixed; (void) mixed16; (void) mixed_h; (void) T;
#endif
}

template <bool R16, bool ActF16, int Swz>
__global__ void __launch_bounds__(256, 2)
hc_upmix_bf16_3stage_cpasync_direct_l2_kernel(
    const uint16_t* __restrict__ lo16,
    const uint16_t* __restrict__ wu,
    const void* __restrict__ R_raw,
    const float* __restrict__ rs,
    const float* __restrict__ w,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int64_t T) {
    hc_upmix_direct_l2_impl<128, 3, 256, R16, ActF16, Swz>(
        lo16, wu, R_raw, rs, w, mixed, mixed16, mixed_h, T);
}

template <bool R16, bool ActF16, int Swz>
__global__ void __launch_bounds__(128, 4)
hc_upmix_bf16_2stage_cpasync_bm64_direct_l2_kernel(
    const uint16_t* __restrict__ lo16,
    const uint16_t* __restrict__ wu,
    const void* __restrict__ R_raw,
    const float* __restrict__ rs,
    const float* __restrict__ w,
    float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16,
    uint16_t* __restrict__ mixed_h,
    int64_t T) {
    hc_upmix_direct_l2_impl<64, 2, 128, R16, ActF16, Swz>(
        lo16, wu, R_raw, rs, w, mixed, mixed16, mixed_h, T);
}

int hc_upmix_v2_env_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("STRATA_PF_HC_UPMIX_V2");
        if (!v || !v[0] || v[0] == '0') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '1' && v[1] == '\0') return 1;
        return 0;
    }();
    return mode;
}

template <typename KernelFn>
bool ensure_kernel_ready(std::atomic<int> (&ready)[kMaxDevices],
                         int dev,
                         KernelFn fn,
                         int threads,
                         int min_occ,
                         cudaStream_t cs) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return false;
    const int st = ready[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;

    // Never call cudaFuncSetAttribute during CUDA graph capture (fail closed on query error).
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    int major = 0;
    cudaFuncAttributes fa{};
    bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                strata::cc_major_of(major) >= 8 &&
                cudaFuncGetAttributes(&fa, fn) == cudaSuccess &&
                fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                fa.sharedSizeBytes <= 49152u;
    if (good) {
        (void) cudaFuncSetAttribute(fn,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0) != cudaSuccess ||
            occ < min_occ) {
            good = false;
        }
    }
    (void) cudaGetLastError();
    ready[dev].store(good ? 1 : -1, std::memory_order_release);
    return good;
}

bool device_uses_grouped_swz(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return false;
    static std::atomic<int> cached[kMaxDevices]{};
    const int st = cached[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    int l2_bytes = 0;
    bool use_swz = false;
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) == cudaSuccess) {
        use_swz = (l2_bytes > 0 && l2_bytes < kSwzL2ThresholdBytes);
        cached[dev].store(use_swz ? 1 : -1, std::memory_order_release);
    } else {
        (void) cudaGetLastError();
    }
    return use_swz;
}

template <bool R16, bool ActF16, int Swz>
bool launch_selected_mode(int mode,
                          int dev,
                          const uint16_t* lo16,
                          const uint16_t* w_up,
                          const void* R_raw,
                          const float* rs,
                          const float* w_norm,
                          float* mixed,
                          uint16_t* mixed16,
                          uint16_t* mixed_h,
                          int64_t T,
                          cudaStream_t cs) noexcept {
    if (mode == 2) {
        static std::atomic<int> ready_bm64[kMaxDevices]{};
        auto fn = hc_upmix_bf16_2stage_cpasync_bm64_direct_l2_kernel<R16, ActF16, Swz>;
        if (!ensure_kernel_ready(ready_bm64, dev, fn, 128, 2, cs)) return false;
        const dim3 grid(kN / kUcBD, static_cast<unsigned>((T + 63) / 64));
        fn<<<grid, 128, 0, cs>>>(lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T);
        return cudaGetLastError() == cudaSuccess;
    }
    static std::atomic<int> ready_3stg[kMaxDevices]{};
    auto fn = hc_upmix_bf16_3stage_cpasync_direct_l2_kernel<R16, ActF16, Swz>;
    if (!ensure_kernel_ready(ready_3stg, dev, fn, 256, 2, cs)) return false;
    const dim3 grid(kN / kUcBD, static_cast<unsigned>((T + 127) / 128));
    fn<<<grid, 256, 0, cs>>>(lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T);
    return cudaGetLastError() == cudaSuccess;
}

template <bool R16, bool ActF16>
bool dispatch_l2_swz(int mode,
                     int dev,
                     bool use_swz,
                     const uint16_t* lo16,
                     const uint16_t* w_up,
                     const void* R_raw,
                     const float* rs,
                     const float* w_norm,
                     float* mixed,
                     uint16_t* mixed16,
                     uint16_t* mixed_h,
                     int64_t T,
                     cudaStream_t cs) noexcept {
    return use_swz
               ? launch_selected_mode<R16, ActF16, kSmallL2Swz>(
                     mode, dev, lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T, cs)
               : launch_selected_mode<R16, ActF16, 0>(
                     mode, dev, lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T, cs);
}

}  // namespace

bool try_hc_upmix_direct_l2_agx(const uint16_t* lo16,
                                const uint16_t* w_up,
                                const void* R_raw,
                                const float* rs,
                                const float* w_norm,
                                float* mixed,
                                uint16_t* mixed16,
                                uint16_t* mixed_h,
                                int64_t T,
                                void* stream,
                                bool r16,
                                bool act_f16) noexcept {
    const int mode = hc_upmix_v2_env_mode();
    if (mode == 0) return false;
    if (lo16 == nullptr || w_up == nullptr || R_raw == nullptr ||
        rs == nullptr || w_norm == nullptr) {
        return false;
    }
    if (mixed == nullptr && mixed16 == nullptr && mixed_h == nullptr) return false;
    if (T <= 0 || kHC != 4 || (kN % kUcBD) != 0 || (kLR % kUcKC) != 0 || kLR < 64) return false;
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(lo16) |
        reinterpret_cast<uintptr_t>(w_up) |
        reinterpret_cast<uintptr_t>(R_raw) |
        reinterpret_cast<uintptr_t>(rs) |
        reinterpret_cast<uintptr_t>(w_norm) |
        reinterpret_cast<uintptr_t>(mixed) |
        reinterpret_cast<uintptr_t>(mixed16) |
        reinterpret_cast<uintptr_t>(mixed_h);
    if ((ptr_bits & 15u) != 0u) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool use_swz = device_uses_grouped_swz(dev);
    auto cs = static_cast<cudaStream_t>(stream);
    if (r16) {
        return act_f16
                   ? dispatch_l2_swz<true, true>(
                         mode, dev, use_swz, lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T, cs)
                   : dispatch_l2_swz<true, false>(
                         mode, dev, use_swz, lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T, cs);
    }
    return act_f16
               ? dispatch_l2_swz<false, true>(
                     mode, dev, use_swz, lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T, cs)
               : dispatch_l2_swz<false, false>(
                     mode, dev, use_swz, lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, T, cs);
}

}  // namespace strata::agx::cuda
