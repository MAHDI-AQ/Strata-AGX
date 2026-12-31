// src/agx/cuda/qsa_decode_vec128_agx.cu - 0-reg-spill vectorized Q4_0 QSA decode chunk kernels
// (9x LDG.E.128 + lop3.b32 unpack + double-buffered cp.async.cg V-stage) and single-launch
// fused QSA decode post-QKV RMSNorm + RoPE + FWHT256 kernels.
//
// Strictly opt-in via STRATA_QSA_DEC_Q4_VEC128=1 and STRATA_QSA_FUSE_POST_QKV=1 (default 0).
// Compiles WITHOUT -use_fast_math (matching qsa_decode_attn.cu and kv_q4.cu).
// Exact 0-ULP (memcmp == 0) parity with upstream attn_chunk_kernel<2> and with
// native_qsa_rms_norm_rope (matching its fast-math intrinsics) + fwht256_inplace_cuda.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace strata::agx::cuda {
namespace {

using strata::kernels::block_q4_0;
using strata::kernels::kAttnRowsMax;
using strata::kernels::kQsaAttnMaxSlots;
using strata::kernels::kStepCount;
using strata::kernels::kStepWidth;
using strata::kernels::QK4_0;
using strata::kernels::QsaAttnPools;
using strata::kernels::QsaAttnPoolsRows;
using strata::kernels::QsaAttnSlotPools;
using strata::kernels::QsaShapes;
using strata::kernels::RopeKernelArgs;
using strata::kernels::RopeScaling;
using strata::kernels::RopeTab;
using strata::kernels::mrope_pos;
using strata::kernels::mrope_table;
using strata::kernels::qsa_decode_attn_scratch_floats;
using strata::kernels::qsa_pools_fp8;
using strata::kernels::rope_scaling_invalid;
using strata::kernels::rope_tab_cs;
using strata::kernels::rope_table_for;

constexpr int kHD = 256;
constexpr int kG = static_cast<int>(strata::core::kCompiledGeometry.n_head /
                                    strata::core::kCompiledGeometry.n_head_kv);
static_assert(kG % 4 == 0 && kG <= 16, "qsa_decode_vec128: G must be 4, 8, 12, or 16");
static_assert(kHD == strata::core::kCompiledGeometry.head_dim,
              "qsa_decode_vec128: head_dim must match kCompiledGeometry");
constexpr int kChunk = 64;
constexpr int kThreads = 256;
constexpr int kBytesPerHeadQ4 = (kHD / QK4_0) * static_cast<int>(sizeof(block_q4_0));
static_assert(kBytesPerHeadQ4 == 144, "Q4_0 head row must be exactly 144 bytes (9 x uint4)");

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_VEC_GRID_CONST const __grid_constant__
#else
#define STRATA_AGX_VEC_GRID_CONST const
#endif

struct QsaQ4SlotDescAgx {
    const uint8_t* k_q4;
    const uint8_t* v_q4;
    const int32_t* page_table;
};
static_assert(sizeof(QsaQ4SlotDescAgx) == 24, "QsaQ4SlotDescAgx must be 24 bytes");

struct alignas(16) QsaQ4Slots64Agx {
    QsaQ4SlotDescAgx p[kQsaAttnMaxSlots];
};
static_assert(sizeof(QsaQ4Slots64Agx) == 1536, "QsaQ4Slots64Agx must fit comfortably in 4 KiB param bank");

__device__ __forceinline__ float vec_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float vec_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void vec_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void vec_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void vec_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Exact-intent score reduce-scatter: bit-identical butterfly pairs to warp_sum across up to 16 heads.
template <int N>
__device__ __forceinline__ float reduce16_agx(const float (&part)[N], int lane) {
    static_assert(N >= 1 && N <= 16, "reduce16_agx supports 1..16 channels");
    float p16[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) p16[i] = (i < N) ? part[i] : 0.0f;

    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? p16[i + 8] : p16[i]) + __shfl_xor_sync(0xffffffffu, hi ? p16[i] : p16[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

// Broadcast-load GG cell probabilities via float4 and FMA into GG accumulators (bit-exact order).
template <int GG>
__device__ __forceinline__ void fold_cell_agx(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// Branchless 0-ULP Q4_0 4-nibble unpack via lop3.b32 + fma.rn.f16x2 + FP32 scale multiply (__fmul_rn).
__device__ __forceinline__ void q4_unpack4_f32_agx(uint32_t qw, uint32_t q_mask, uint32_t q_mul,
                                                   uint32_t q_add, float d_f32,
                                                   float& o0, float& o1, float& o2, float& o3) {
    uint32_t t02, t13, h02, h13;
    const uint32_t qw_s8 = qw >> 8;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t02) : "r"(qw),    "r"(q_mask), "r"(0x64006400u));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t13) : "r"(qw_s8), "r"(q_mask), "r"(0x64006400u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;"   : "=r"(h02) : "r"(t02),   "r"(q_mul),  "r"(q_add));
    asm("fma.rn.f16x2 %0, %1, %2, %3;"   : "=r"(h13) : "r"(t13),   "r"(q_mul),  "r"(q_add));
#else
    t02 = (qw & q_mask) | 0x64006400u;
    t13 = (qw_s8 & q_mask) | 0x64006400u;
    __half2 a02, a13, hm, ha;
    memcpy(&a02, &t02, 4);
    memcpy(&a13, &t13, 4);
    memcpy(&hm,  &q_mul, 4);
    memcpy(&ha,  &q_add, 4);
    const __half2 r02 = __hfma2(a02, hm, ha);
    const __half2 r13 = __hfma2(a13, hm, ha);
    memcpy(&h02, &r02, 4);
    memcpy(&h13, &r13, 4);
#endif
    __half2 p02, p13;
    memcpy(&p02, &h02, 4);
    memcpy(&p13, &h13, 4);
    const float2 f02 = __half22float2(p02);
    const float2 f13 = __half22float2(p13);
    o0 = __fmul_rn(f02.x, d_f32);
    o1 = __fmul_rn(f13.x, d_f32);
    o2 = __fmul_rn(f02.y, d_f32);
    o3 = __fmul_rn(f13.y, d_f32);
}

// Even/odd block_q4_0 word extraction from 16B-aligned SMEM sw[36] (144 B = 8 x 18 B = 9 x uint4).
__device__ __forceinline__ void q4_unpack8_from_smem_agx(const uint32_t* sw, int base_w, int odd,
                                                         int j_half, uint32_t q_mask, uint32_t q_mul,
                                                         uint32_t q_add, float (&k8)[8]) {
    const uint32_t dw = sw[base_w + (odd << 2)];
    const uint16_t d16 = static_cast<uint16_t>(odd ? (dw >> 16) : (dw & 0xFFFFu));
    const float d_f32 = __half2float(__ushort_as_half(d16));
    uint32_t qw0, qw1;
    if (!odd) {
        const int w0 = base_w + (j_half << 1);
        const uint32_t u0 = sw[w0];
        const uint32_t u1 = sw[w0 + 1];
        const uint32_t u2 = sw[w0 + 2];
        qw0 = __byte_perm(u0, u1, 0x5432u);
        qw1 = __byte_perm(u1, u2, 0x5432u);
    } else {
        const int w0 = base_w + 5 + (j_half << 1);
        qw0 = sw[w0];
        qw1 = sw[w0 + 1];
    }
    q4_unpack4_f32_agx(qw0, q_mask, q_mul, q_add, d_f32, k8[0], k8[1], k8[2], k8[3]);
    q4_unpack4_f32_agx(qw1, q_mask, q_mul, q_add, d_f32, k8[4], k8[5], k8[6], k8[7]);
}

__device__ __forceinline__ void qsa_decode_chunk_q4_vec128_body(
    const float* __restrict__ q, const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    const int qi_b = static_cast<int>(blockIdx.z);
    q        += static_cast<size_t>(qi_b) * static_cast<size_t>(n_kv_heads * kG) * kHD;
    ids      += static_cast<size_t>(qi_b) * static_cast<size_t>(cap);
    step     += static_cast<size_t>(qi_b) * kStepCount;
    part_acc += static_cast<size_t>(qi_b) * static_cast<size_t>(scratch_stride);
    part_m   += static_cast<size_t>(qi_b) * static_cast<size_t>(scratch_stride);
    part_l   += static_cast<size_t>(qi_b) * static_cast<size_t>(scratch_stride);

    __shared__ __align__(16) float    sq[kG][kHD];
    __shared__ __align__(16) float    sp[kG][kChunk];
    __shared__ long long              srow[kChunk];
    __shared__ __align__(16) uint32_t sk_raw[8][36];
    static_assert(kChunk * kG * sizeof(float) + 2u * 8u * 36u * sizeof(uint32_t) <=
                      static_cast<size_t>(kG) * kHD * sizeof(float),
                  "spt + sv_raw[2][8][36] must fit inside sq without overflow");

    const int n_ids  = __ldg(step + kStepWidth);
    const int chunk  = static_cast<int>(blockIdx.x);
    const int kvh    = static_cast<int>(blockIdx.y);
    const int t      = static_cast<int>(threadIdx.x);
    const int lane   = t & 31;
    const int warp   = t >> 5;
    const int c0_blk = chunk * kChunk;
    const int n_here = min(kChunk, n_ids - c0_blk);
    const int slot   = kvh * n_chunks + chunk;

    if (n_here <= 0) {
        if (t < kG) {
            part_m[slot * kG + t] = -FLT_MAX;
            part_l[slot * kG + t] = 0.0f;
        }
        return;
    }

    for (int i = t; i < kG * kHD; i += kThreads) {
        sq[i >> 8][i & 255] = q[static_cast<size_t>(kvh * kG) * kHD + i];
    }
    if (t < kChunk) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0_blk + t];
            if (cell >= 0) {
                const long long page = static_cast<long long>(page_table[cell / page_size]);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
        }
        srow[t] = r;
    }
    __syncthreads();

    const int b      = lane >> 2;
    const int base_w = (b >> 1) * 9;
    const int odd    = b & 1;
    const int j_half = lane & 1;
    const int hi_nib = (lane >> 1) & 1;
    const uint32_t q_mask = hi_nib ? 0x00f000f0u : 0x000f000fu;
    const uint32_t q_mul  = hi_nib ? 0x2c002c00u : 0x3c003c00u;
    const uint32_t q_add  = hi_nib ? 0xd480d480u : 0xe408e408u;
    const int hd = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 +
                   ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);

    uint32_t* sw  = &sk_raw[warp][0];
    uint4*    sw4 = reinterpret_cast<uint4*>(sw);

    auto score_single = [&](int c) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < kG) sp[lane][c] = -FLT_MAX;
            return;
        }
        if (lane < 9) {
            sw4[lane] = __ldg(reinterpret_cast<const uint4*>(k_q4 + srow[c] * 144ll) + lane);
        }
        __syncwarp();
        float k8[8];
        q4_unpack8_from_smem_agx(sw, base_w, odd, j_half, q_mask, q_mul, q_add, k8);
        __syncwarp();
        float part[kG];
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
        }
        const float s = reduce16_agx<kG>(part, lane);
        if ((lane & 1) == 0 && hd < kG) sp[hd][c] = s * scale;
    };

    if constexpr (kG == 8) {
        // Dual-cell fast path: 2x MLP (lanes 0..8 load c0, lanes 16..24 load c1) and 16-shuffle reduce for both.
        for (int i = 0; i < 8; i += 2) {
            const int c0 = warp + 8 * i;
            const int c1 = warp + 8 * (i + 1);
            const long long r0 = (c0 < n_here) ? srow[c0] : -1ll;
            const long long r1 = (c1 < n_here) ? srow[c1] : -1ll;
            if (r0 >= 0 && r1 >= 0) {
                uint4 v_tmp = make_uint4(0u, 0u, 0u, 0u);
                const int sq_i = lane & 15;
                if (sq_i < 9) {
                    const long long rl = (lane < 16) ? r0 : r1;
                    v_tmp = __ldg(reinterpret_cast<const uint4*>(k_q4 + rl * 144ll) + sq_i);
                }
                if (lane < 9) sw4[lane] = v_tmp;
                __syncwarp();
                float k0[8];
                q4_unpack8_from_smem_agx(sw, base_w, odd, j_half, q_mask, q_mul, q_add, k0);
                __syncwarp();
                if (lane >= 16 && lane < 25) sw4[lane - 16] = v_tmp;
                __syncwarp();
                float k1[8];
                q4_unpack8_from_smem_agx(sw, base_w, odd, j_half, q_mask, q_mul, q_add, k1);
                __syncwarp();
                float part[16];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h]     = k0[0] * qa.x + k0[1] * qa.y + k0[2] * qa.z + k0[3] * qa.w +
                                  k0[4] * qb.x + k0[5] * qb.y + k0[6] * qb.z + k0[7] * qb.w;
                    part[h + 8] = k1[0] * qa.x + k1[1] * qa.y + k1[2] * qa.z + k1[3] * qa.w +
                                  k1[4] * qb.x + k1[5] * qb.y + k1[6] * qb.z + k1[7] * qb.w;
                }
                const float s = reduce16_agx<16>(part, lane);
                if ((lane & 1) == 0) {
                    if (hd < 8) sp[hd][c0]     = s * scale;
                    else        sp[hd - 8][c1] = s * scale;
                }
            } else {
                score_single(c0);
                score_single(c1);
            }
        }
    } else {
        for (int c = warp; c < kChunk; c += 8) score_single(c);
    }
    __syncthreads();

    // Softmax: reuses sq[0..kChunk*kG) as cell-major spt[64][kG] (matches upstream __expf bit-for-bit).
    float (*const spt)[kG] = reinterpret_cast<float (*)[kG]>(&sq[0][0]);
    for (int h = warp; h < kG; h += 8) {
        const float a   = sp[h][lane];
        const float b_s = sp[h][lane + 32];
        const float m   = vec_warp_max(fmaxf(a, b_s));
        const float ea  = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb  = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b_s - m) : 0.0f;
        spt[lane][h]      = ea;
        spt[lane + 32][h] = eb;
        const float l = vec_warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot * kG + h] = m;
            part_l[slot * kG + h] = l;
        }
    }
    __syncthreads();

    // V-stage: double-buffered cp.async.cg (8 cells x 9 uint4 = 72 LDGSTS.128) in sq's dead tail.
    uint32_t (*const sv_raw)[8][36] = reinterpret_cast<uint32_t (*)[8][36]>(
        reinterpret_cast<uint8_t*>(&sq[0][0]) + static_cast<size_t>(kChunk) * kG * sizeof(float));

    auto stage_v8 = [&](int buf, int c_base) {
        if (t < 128) {
            const int ci = t >> 4;
            const int qi = t & 15;
            if (qi < 9) {
                const int c_idx = c_base + ci;
                if (c_idx < n_here) {
                    const long long r = srow[c_idx];
                    if (r >= 0) {
                        vec_cp_async16(&sv_raw[buf][ci][qi * 4], v_q4 + r * 144ll + qi * 16);
                    }
                }
            }
        }
        vec_cp_commit();
    };

    float acc[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) acc[h] = 0.0f;

    const int vb               = t >> 5;
    const int vrem             = t & 31;
    const int v_byte_off       = vb * 18 + 2 + (vrem & 15);
    const int v_word           = v_byte_off >> 2;
    const uint32_t v_nib_shift = static_cast<uint32_t>(((v_byte_off & 3) << 3) | ((vrem >> 4) << 2));
    const int v_d_word         = (vb >> 1) * 9 + ((vb & 1) << 2);
    const int v_d_shift        = (vb & 1) << 4;

    stage_v8(0, 0);
    int v_cur = 0;
    for (int c_base = 0; c_base < n_here; c_base += 8) {
        const int v_nxt = v_cur ^ 1;
        if (c_base + 8 < n_here) {
            stage_v8(v_nxt, c_base + 8);
            vec_cp_wait<1>();
        } else {
            vec_cp_wait<0>();
        }
        __syncthreads();
        const int lim = min(8, n_here - c_base);
        for (int ci = 0; ci < lim; ++ci) {
            const int c = c_base + ci;
            if (srow[c] < 0) continue;
            const uint32_t* rw = &sv_raw[v_cur][ci][0];
            const uint16_t d16 = static_cast<uint16_t>(rw[v_d_word] >> v_d_shift);
            const float dd     = __half2float(__ushort_as_half(d16));
            // Aligned LDS.32 + unsigned-nibble IEEE-754 bias trick (0-ULP, zero quarter-rate I2F):
            // 0x4B400000u | u == 12582912.0f + u for u in 0..15; subtracting 12582920.0f yields
            // exact float(u) - 8.0f in [-8.0f, +7.0f] (including +0.0f for u == 8).
            const uint32_t w_sh = rw[v_word] >> v_nib_shift;
            uint32_t fbits;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(fbits) : "r"(w_sh), "r"(0x0000000Fu), "r"(0x4B400000u));
#else
            fbits = (w_sh & 0x0000000Fu) | 0x4B400000u;
#endif
            const float v = __fmul_rn(__fsub_rn(__uint_as_float(fbits), 12582920.0f), dd);
            fold_cell_agx<kG>(acc, spt[c], v);
        }
        __syncthreads();
        v_cur = v_nxt;
    }

#pragma unroll
    for (int h = 0; h < kG; ++h) {
        part_acc[(static_cast<size_t>(slot) * kG + h) * kHD + t] = acc[h];
    }
}

__global__ void __launch_bounds__(kThreads, 2)
qsa_decode_chunk_q4_vec128_single_agx_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_q4,
    const uint8_t* __restrict__ v_q4, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    qsa_decode_chunk_q4_vec128_body(q, k_q4, v_q4, page_table, ids, step, n_kv_heads, page_size,
                                    scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(kThreads, 2)
qsa_decode_chunk_q4_vec128_rows_agx_kernel(
    const float* __restrict__ q, STRATA_AGX_VEC_GRID_CONST QsaQ4Slots64Agx rows,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    const QsaQ4SlotDescAgx d = rows.p[blockIdx.z];
    qsa_decode_chunk_q4_vec128_body(q, d.k_q4, d.v_q4, d.page_table, ids, step, n_kv_heads, page_size,
                                    scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(kThreads, 2)
qsa_decode_chunk_q4_vec128_slots_agx_kernel(
    const float* __restrict__ q, STRATA_AGX_VEC_GRID_CONST QsaQ4Slots64Agx slots,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    const QsaQ4SlotDescAgx d = slots.p[blockIdx.z];
    qsa_decode_chunk_q4_vec128_body(q, d.k_q4, d.v_q4, d.page_table, ids, step, n_kv_heads, page_size,
                                    scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

__global__ void __launch_bounds__(kThreads, 2)
qsa_decode_chunk_q4_vec128_indirect_agx_kernel(
    const float* __restrict__ q, const QsaAttnPools* __restrict__ pools_d,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    const QsaAttnPools p = pools_d[blockIdx.z];
    qsa_decode_chunk_q4_vec128_body(q, p.k_q4, p.v_q4, p.page_table, ids, step, n_kv_heads, page_size,
                                    scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

bool vec128_common_valid(const float* q, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* scratch, int64_t n_q) noexcept {
    if (q == nullptr || ids == nullptr || steps == nullptr || scratch == nullptr) return false;
    if (n_q <= 0 || cap <= 0 || cap > 0x3fffffffLL) return false;
    if (s.head_dim != kHD || s.n_head_kv <= 0 || s.page_size <= 0) return false;
    if (s.n_head != static_cast<int64_t>(kG) * s.n_head_kv) return false;
    return true;
}

bool vec128_pool_q4_aligned(const QsaAttnPools& p) noexcept {
    if (qsa_pools_fp8(p)) return false;
    if (p.k_q4 == nullptr || p.v_q4 == nullptr || p.page_table == nullptr) return false;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(p.k_q4) | reinterpret_cast<uintptr_t>(p.v_q4);
    return (bits & 15u) == 0u;
}

// =================================================================================================
// Part B: Single-Launch Fused QSA Post-QKV RMSNorm + RoPE + FWHT256 (0-ULP, 0 SMEM, 0 B ptxas reg-spills)
// =================================================================================================
//
// Upstream native_rope.cu is compiled with --use_fast_math (approximate quotient/rsqrt, ftz, fmad;
// powf->__powf, cosf->__cosf, sinf->__sinf, logf->__logf), while kv_q4.cu is compiled without
// --use_fast_math. Explicit fast-math PTX primitives in the norm/RoPE half plus strict IEEE
// butterflies in the FWHT256 half reproduce both stages with 0-ULP (memcmp == 0).

__device__ __forceinline__ float fm_quot_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ float fm_rcp_ftz(float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
    return r;
#else
    return 1.0f / b;
#endif
}

__device__ __forceinline__ float fm_rsqrt_ftz(float x) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return rsqrtf(x);
#endif
}

__device__ __forceinline__ void rope_scaled_angle_fm(float theta_extrap, float freq_scale,
                                                     float corr_low, float corr_high,
                                                     float ext_factor, float mscale_in, int pair,
                                                     float& cos_out, float& sin_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mag = mscale_in;
    if (ext_factor != 0.0f) {
        const float span = corr_high - corr_low;
        const float denom = span > 0.001f ? span : 0.001f;
        const float y = fm_quot_ftz(static_cast<float>(pair) - corr_low, denom);
        const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
        const float mix = (1.0f - clamped) * ext_factor;
        theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
        mag = mag * (1.0f + 0.1f * __logf(fm_rcp_ftz(freq_scale)));
    }
    cos_out = __cosf(theta) * mag;
    sin_out = __sinf(theta) * mag;
}

// In-register 1-warp FWHT256 matching kv_q4.cu:fwht256_kernel bit-for-bit (scale = 1/16 = 0.0625f).
__device__ __forceinline__ void fwht256_warp_inplace_reg(float (&reg)[8], int lane) {
    constexpr float kScale = 0.0625f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = __fmul_rn(reg[i], kScale);
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        asm volatile("" : "+f"(v));
#endif
        reg[i] = v;
    }
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, 32);
            reg[j] = (lane & h) == 0 ? __fadd_rn(val, val2) : __fsub_rn(val2, val);
        }
    }
#pragma unroll
    for (int h = 32; h < 256; h <<= 1) {
        const int step = h >> 5;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = __fadd_rn(x, y);
                reg[j + k + step] = __fsub_rn(x, y);
            }
        }
    }
}

// 1-warp-per-row RMSNorm(256) + RoPE(n_rot=64) + optional FWHT256 (0 SMEM, 0 __syncthreads()).
template <bool TAB, bool DO_FWHT>
__device__ __forceinline__ void norm_rope_fwht256_row_warp(
    const float* __restrict__ in_row, const float* __restrict__ gamma, float* __restrict__ out_row,
    float eps, float theta_scale, float freq_scale, float corr_low, float corr_high,
    float ext_factor, float mscale, int pos_row, const int32_t* __restrict__ mtab, RopeTab rt,
    int lane) {
    float reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        reg[i] = in_row[i * 32 + lane];
    }

    // Exact 2-stage warp reduction matching native_rope.cu:norm_rope_kernel (8 warps -> XOR 4,2,1).
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float s;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(reg[i]), "f"(reg[i]));
#else
        s = __fmul_rn(reg[i], reg[i]);
#endif
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float peer = __shfl_xor_sync(0xffffffffu, s, off, 32);
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(s), "f"(peer));
#else
            s = __fadd_rn(s, peer);
#endif
        }
        p[i] = s;
    }
    const float partial = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
    const float mean    = fm_quot_ftz(partial, 256.0f);
    const float scale   = fm_rsqrt_ftz(mean + eps);

    // Rotated pairs [0..31] <-> [32..63] (n_rot == 64): all 32 lanes active, zero divergence.
    float a = (scale * reg[0]) * gamma[lane];
    float b = (scale * reg[1]) * gamma[32 + lane];
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    asm volatile("mov.f32 %0, %1;" : "=f"(a) : "f"(a));
    asm volatile("mov.f32 %0, %1;" : "=f"(b) : "f"(b));
#endif
    float c, s;
    const int p_eff = mrope_pos(mtab, pos_row, lane);
    if (!(TAB && rope_tab_cs(rt, p_eff, lane, c, s))) {
        const float theta_extrap = static_cast<float>(p_eff) * __powf(theta_scale, static_cast<float>(lane));
        rope_scaled_angle_fm(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, lane, c, s);
    }
    float bs = b * s;
    float bc = b * c;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    asm volatile("mov.f32 %0, %1;" : "=f"(bs) : "f"(bs));
    asm volatile("mov.f32 %0, %1;" : "=f"(bc) : "f"(bc));
#endif
    reg[0] = fmaf(a, c, -bs);
    reg[1] = fmaf(a, s, bc);

    // Unrotated channels [64..255]: exact `(scale * x) * gamma` order.
#pragma unroll
    for (int i = 2; i < 8; ++i) {
        reg[i] = (scale * reg[i]) * gamma[i * 32 + lane];
    }

    if constexpr (DO_FWHT) {
        fwht256_warp_inplace_reg(reg, lane);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_row[i * 32 + lane] = reg[i];
    }
}

template <bool TAB, bool DO_FWHT>
__global__ void __launch_bounds__(128, 4)
qsa_fused_q_norm_rope_fwht_agx_kernel(const float* __restrict__ qfull, int src_stride,
                                      const float* __restrict__ gamma, float* __restrict__ qout,
                                      int n_rows, float eps, float theta_scale, float freq_scale,
                                      float corr_low, float corr_high, float ext_factor, float mscale,
                                      const int32_t* __restrict__ positions,
                                      const int32_t* __restrict__ mtab, RopeTab rt) {
    const int row = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) +
                    static_cast<int>(threadIdx.y);
    if (row >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x);
    const float* in_row = qfull + static_cast<size_t>(row) * static_cast<size_t>(src_stride);
    float* out_row      = qout  + static_cast<size_t>(row) * kHD;
    norm_rope_fwht256_row_warp<TAB, DO_FWHT>(in_row, gamma, out_row, eps, theta_scale, freq_scale,
                                             corr_low, corr_high, ext_factor, mscale,
                                             positions[row], mtab, rt, lane);
}

template <bool TAB, bool K_FWHT, bool V_FWHT>
__global__ void __launch_bounds__(128, 4)
qsa_fused_kv_norm_rope_fwht_agx_kernel(float* __restrict__ kcur, float* __restrict__ vcur,
                                       const float* __restrict__ gamma, int n_rows, float eps,
                                       float theta_scale, float freq_scale, float corr_low,
                                       float corr_high, float ext_factor, float mscale,
                                       const int32_t* __restrict__ positions,
                                       const int32_t* __restrict__ mtab, RopeTab rt) {
    const int wid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) +
                    static_cast<int>(threadIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (wid < n_rows) {
        float* k_row = kcur + static_cast<size_t>(wid) * kHD;
        norm_rope_fwht256_row_warp<TAB, K_FWHT>(k_row, gamma, k_row, eps, theta_scale, freq_scale,
                                                corr_low, corr_high, ext_factor, mscale,
                                                positions[wid], mtab, rt, lane);
    } else if constexpr (V_FWHT) {
        const int vr = wid - n_rows;
        if (vr >= n_rows) return;
        float* v_row = vcur + static_cast<size_t>(vr) * kHD;
        float reg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) reg[i] = v_row[i * 32 + lane];
        fwht256_warp_inplace_reg(reg, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) v_row[i * 32 + lane] = reg[i];
    }
}

template <bool TAB_V>
void launch_kv_fused_agx(unsigned blocks, dim3 block, cudaStream_t st,
                         float* kcur, float* vcur, const float* w_knorm, int n_rows, float eps,
                         float theta_scale, const RopeKernelArgs& ka, const int32_t* pos_k,
                         const int32_t* mtab, RopeTab rt, bool kv_rot, bool kv_hybrid) noexcept {
    if (kv_rot) {
        qsa_fused_kv_norm_rope_fwht_agx_kernel<TAB_V, true, true><<<blocks, block, 0, st>>>(
            kcur, vcur, w_knorm, n_rows, eps, theta_scale, ka.freq_scale,
            ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos_k, mtab, rt);
    } else if (kv_hybrid) {
        qsa_fused_kv_norm_rope_fwht_agx_kernel<TAB_V, false, true><<<blocks, block, 0, st>>>(
            kcur, vcur, w_knorm, n_rows, eps, theta_scale, ka.freq_scale,
            ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos_k, mtab, rt);
    } else {
        qsa_fused_kv_norm_rope_fwht_agx_kernel<TAB_V, false, false><<<blocks, block, 0, st>>>(
            kcur, vcur, w_knorm, n_rows, eps, theta_scale, ka.freq_scale,
            ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos_k, mtab, rt);
    }
}

}  // namespace

// =================================================================================================
// Public Section 9 Entrypoints — Q4_0 Vec128 Decode Chunks
// =================================================================================================

bool qsa_decode_chunk_q4_vec128_single_direct_agx(const float* q, const QsaAttnPools& pools,
                                                  const int32_t* ids, const int32_t* steps,
                                                  int64_t cap, const QsaShapes& s, float* scratch,
                                                  int64_t n_q, void* stream) noexcept {
    if (!vec128_common_valid(q, ids, steps, cap, s, scratch, n_q) || n_q > 65535) return false;
    if (!vec128_pool_q4_aligned(pools)) return false;

    const int n_chunks = static_cast<int>((cap + kChunk - 1) / kChunk);
    const long long stride = static_cast<long long>(qsa_decode_attn_scratch_floats(cap, s));
    float* part_acc = scratch;
    float* part_m   = scratch + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head) * kHD;
    float* part_l   = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head);
    const float scale = 1.0f / sqrtf(static_cast<float>(kHD));
    const dim3 grid(static_cast<unsigned>(n_chunks),
                    static_cast<unsigned>(s.n_head_kv),
                    static_cast<unsigned>(n_q));
    qsa_decode_chunk_q4_vec128_single_agx_kernel<<<grid, static_cast<unsigned>(kThreads), 0,
                                                   static_cast<cudaStream_t>(stream)>>>(
        q, pools.k_q4, pools.v_q4, pools.page_table, ids, steps, static_cast<int>(s.n_head_kv),
        static_cast<int>(s.page_size), scale, part_acc, part_m, part_l, n_chunks,
        static_cast<int>(cap), stride);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_decode_chunk_q4_vec128_rows_direct_agx(const float* q, const QsaAttnPoolsRows& rows,
                                                const int32_t* ids, const int32_t* steps,
                                                int64_t cap, const QsaShapes& s, float* scratch,
                                                int64_t n_q, void* stream) noexcept {
    if (!vec128_common_valid(q, ids, steps, cap, s, scratch, n_q)) return false;
    if (rows.n != n_q || n_q > kAttnRowsMax || n_q > kQsaAttnMaxSlots) return false;

    QsaQ4Slots64Agx desc{};
    for (int64_t z = 0; z < n_q; ++z) {
        if (!vec128_pool_q4_aligned(rows.p[z])) return false;
        desc.p[z] = QsaQ4SlotDescAgx{rows.p[z].k_q4, rows.p[z].v_q4, rows.p[z].page_table};
    }

    const int n_chunks = static_cast<int>((cap + kChunk - 1) / kChunk);
    const long long stride = static_cast<long long>(qsa_decode_attn_scratch_floats(cap, s));
    float* part_acc = scratch;
    float* part_m   = scratch + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head) * kHD;
    float* part_l   = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head);
    const float scale = 1.0f / sqrtf(static_cast<float>(kHD));
    const dim3 grid(static_cast<unsigned>(n_chunks),
                    static_cast<unsigned>(s.n_head_kv),
                    static_cast<unsigned>(n_q));
    qsa_decode_chunk_q4_vec128_rows_agx_kernel<<<grid, static_cast<unsigned>(kThreads), 0,
                                                 static_cast<cudaStream_t>(stream)>>>(
        q, desc, ids, steps, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
        scale, part_acc, part_m, part_l, n_chunks, static_cast<int>(cap), stride);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_decode_chunk_q4_vec128_slots_direct_agx(const float* q, const QsaAttnSlotPools& pools,
                                                 const int32_t* ids, const int32_t* steps,
                                                 int64_t cap, const QsaShapes& s, float* scratch,
                                                 int64_t n_q, void* stream) noexcept {
    if (!vec128_common_valid(q, ids, steps, cap, s, scratch, n_q) || n_q > kQsaAttnMaxSlots) {
        return false;
    }

    QsaQ4Slots64Agx desc{};
    for (int64_t z = 0; z < n_q; ++z) {
        if (!vec128_pool_q4_aligned(pools.p[z])) return false;
        desc.p[z] = QsaQ4SlotDescAgx{pools.p[z].k_q4, pools.p[z].v_q4, pools.p[z].page_table};
    }

    const int n_chunks = static_cast<int>((cap + kChunk - 1) / kChunk);
    const long long stride = static_cast<long long>(qsa_decode_attn_scratch_floats(cap, s));
    float* part_acc = scratch;
    float* part_m   = scratch + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head) * kHD;
    float* part_l   = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head);
    const float scale = 1.0f / sqrtf(static_cast<float>(kHD));
    const dim3 grid(static_cast<unsigned>(n_chunks),
                    static_cast<unsigned>(s.n_head_kv),
                    static_cast<unsigned>(n_q));
    qsa_decode_chunk_q4_vec128_slots_agx_kernel<<<grid, static_cast<unsigned>(kThreads), 0,
                                                  static_cast<cudaStream_t>(stream)>>>(
        q, desc, ids, steps, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
        scale, part_acc, part_m, part_l, n_chunks, static_cast<int>(cap), stride);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_decode_chunk_q4_vec128_indirect_direct_agx(const float* q, const QsaAttnPools* pools_d,
                                                    int kv_mode, bool fp8, const int32_t* ids,
                                                    const int32_t* steps, int64_t cap,
                                                    const QsaShapes& s, float* scratch,
                                                    int64_t n_q, void* stream) noexcept {
    if (pools_d == nullptr || kv_mode != 2 || fp8) return false;
    if (!vec128_common_valid(q, ids, steps, cap, s, scratch, n_q) || n_q > kQsaAttnMaxSlots) {
        return false;
    }

    const int n_chunks = static_cast<int>((cap + kChunk - 1) / kChunk);
    const long long stride = static_cast<long long>(qsa_decode_attn_scratch_floats(cap, s));
    float* part_acc = scratch;
    float* part_m   = scratch + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head) * kHD;
    float* part_l   = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(s.n_head);
    const float scale = 1.0f / sqrtf(static_cast<float>(kHD));
    const dim3 grid(static_cast<unsigned>(n_chunks),
                    static_cast<unsigned>(s.n_head_kv),
                    static_cast<unsigned>(n_q));
    qsa_decode_chunk_q4_vec128_indirect_agx_kernel<<<grid, static_cast<unsigned>(kThreads), 0,
                                                     static_cast<cudaStream_t>(stream)>>>(
        q, pools_d, ids, steps, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
        scale, part_acc, part_m, part_l, n_chunks, static_cast<int>(cap), stride);
    return cudaGetLastError() == cudaSuccess;
}

namespace {

void log_qsa_dec_q4_vec128_once(const char* path, int64_t n_q, int64_t cap) noexcept {
    static std::atomic<bool> s_logged{false};
    if (!s_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] qsa_dec_q4_vec128: active (path=%s, n_q=%lld, cap=%lld)\n",
                     path, static_cast<long long>(n_q), static_cast<long long>(cap));
    }
}

void log_qsa_fuse_post_qkv_once(const char* kind, int n_rows, int head_dim, bool rot) noexcept {
    static std::atomic<bool> s_logged{false};
    if (!s_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] qsa_fuse_post_qkv: active (kind=%s, n_rows=%d, head_dim=%d, rot=%d)\n",
                     kind, n_rows, head_dim, rot ? 1 : 0);
    }
}

}  // namespace

bool try_qsa_decode_chunk_q4_vec128_single_agx(const float* q, const QsaAttnPools& pools,
                                               const int32_t* ids, const int32_t* steps,
                                               int64_t cap, const QsaShapes& s, float* scratch,
                                               int64_t n_q, void* stream) noexcept {
    if (!env().qsa_dec_q4_vec128) return false;
    const bool ok = qsa_decode_chunk_q4_vec128_single_direct_agx(q, pools, ids, steps, cap, s, scratch, n_q, stream);
    if (ok) log_qsa_dec_q4_vec128_once("single", n_q, cap);
    return ok;
}

bool try_qsa_decode_chunk_q4_vec128_rows_agx(const float* q, const QsaAttnPoolsRows& rows,
                                             const int32_t* ids, const int32_t* steps,
                                             int64_t cap, const QsaShapes& s, float* scratch,
                                             int64_t n_q, void* stream) noexcept {
    if (!env().qsa_dec_q4_vec128) return false;
    const bool ok = qsa_decode_chunk_q4_vec128_rows_direct_agx(q, rows, ids, steps, cap, s, scratch, n_q, stream);
    if (ok) log_qsa_dec_q4_vec128_once("rows", n_q, cap);
    return ok;
}

bool try_qsa_decode_chunk_q4_vec128_slots_agx(const float* q, const QsaAttnSlotPools& pools,
                                              const int32_t* ids, const int32_t* steps,
                                              int64_t cap, const QsaShapes& s, float* scratch,
                                              int64_t n_q, void* stream) noexcept {
    if (!env().qsa_dec_q4_vec128) return false;
    const bool ok = qsa_decode_chunk_q4_vec128_slots_direct_agx(q, pools, ids, steps, cap, s, scratch, n_q, stream);
    if (ok) log_qsa_dec_q4_vec128_once("slots", n_q, cap);
    return ok;
}

bool try_qsa_decode_chunk_q4_vec128_indirect_agx(const float* q, const QsaAttnPools* pools_d,
                                                 int kv_mode, bool fp8, const int32_t* ids,
                                                 const int32_t* steps, int64_t cap,
                                                 const QsaShapes& s, float* scratch,
                                                 int64_t n_q, void* stream) noexcept {
    if (!env().qsa_dec_q4_vec128) return false;
    const bool ok = qsa_decode_chunk_q4_vec128_indirect_direct_agx(
        q, pools_d, kv_mode, fp8, ids, steps, cap, s, scratch, n_q, stream);
    if (ok) log_qsa_dec_q4_vec128_once("indirect", n_q, cap);
    return ok;
}

// =================================================================================================
// Public Section 9 Entrypoints — Fused Post-QKV Norm + RoPE + FWHT256
// =================================================================================================

bool qsa_fused_q_norm_rope_fwht_direct_agx(const float* qfull, int src_stride, const float* w_norm,
                                           float* qout, int n_rows, int head_dim, int n_rot,
                                           float eps, const RopeScaling& rs, const int32_t* pos,
                                           bool kv_rot, void* stream) noexcept {
    if (qfull == nullptr || w_norm == nullptr || qout == nullptr || pos == nullptr || stream == nullptr) {
        return false;
    }
    if (n_rows < 1 || n_rows > 65535 || head_dim != kHD || src_stride < head_dim || n_rot != 64) {
        return false;
    }
    if (!std::isfinite(eps) || eps < 0.0f || rope_scaling_invalid(rs) != nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(qfull) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_norm) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(qout) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(pos) & 3u) != 0u) {
        return false;
    }

    const float theta_scale = powf(static_cast<float>(rs.freq_base), -2.0f / static_cast<float>(n_rot));
    const RopeKernelArgs ka = rs.kernel_args(n_rot);
    const RopeTab rt        = rope_table_for(rs);
    const int32_t* mtab     = mrope_table();
    constexpr int kRowsPerBlk = 4;
    const unsigned blocks   = static_cast<unsigned>((n_rows + kRowsPerBlk - 1) / kRowsPerBlk);
    const dim3 block(32u, static_cast<unsigned>(kRowsPerBlk));
    cudaStream_t st         = static_cast<cudaStream_t>(stream);

    if (rt.cos != nullptr) {
        if (kv_rot) {
            qsa_fused_q_norm_rope_fwht_agx_kernel<true, true><<<blocks, block, 0, st>>>(
                qfull, src_stride, w_norm, qout, n_rows, eps, theta_scale, ka.freq_scale,
                ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos, mtab, rt);
        } else {
            qsa_fused_q_norm_rope_fwht_agx_kernel<true, false><<<blocks, block, 0, st>>>(
                qfull, src_stride, w_norm, qout, n_rows, eps, theta_scale, ka.freq_scale,
                ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos, mtab, rt);
        }
    } else {
        if (kv_rot) {
            qsa_fused_q_norm_rope_fwht_agx_kernel<false, true><<<blocks, block, 0, st>>>(
                qfull, src_stride, w_norm, qout, n_rows, eps, theta_scale, ka.freq_scale,
                ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos, mtab, rt);
        } else {
            qsa_fused_q_norm_rope_fwht_agx_kernel<false, false><<<blocks, block, 0, st>>>(
                qfull, src_stride, w_norm, qout, n_rows, eps, theta_scale, ka.freq_scale,
                ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, pos, mtab, rt);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_fused_kv_norm_rope_fwht_direct_agx(float* kcur, float* vcur, const float* w_knorm,
                                            int n_rows, int head_dim, int n_rot, float eps,
                                            const RopeScaling& rs, const int32_t* pos_k,
                                            bool kv_rot, bool kv_hybrid, void* stream) noexcept {
    const bool do_v_fwht = kv_rot || kv_hybrid;
    if (kcur == nullptr || w_knorm == nullptr || pos_k == nullptr || stream == nullptr) return false;
    if (do_v_fwht && vcur == nullptr) return false;
    if (n_rows < 1 || n_rows > 65535 || head_dim != kHD || n_rot != 64) return false;
    if (!std::isfinite(eps) || eps < 0.0f || rope_scaling_invalid(rs) != nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(kcur) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_knorm) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(pos_k) & 3u) != 0u ||
        (do_v_fwht && (reinterpret_cast<uintptr_t>(vcur) & 3u) != 0u)) {
        return false;
    }

    const float theta_scale = powf(static_cast<float>(rs.freq_base), -2.0f / static_cast<float>(n_rot));
    const RopeKernelArgs ka = rs.kernel_args(n_rot);
    const RopeTab rt        = rope_table_for(rs);
    const int32_t* mtab     = mrope_table();
    constexpr int kWarpsPerBlk = 4;
    const int total_warps   = do_v_fwht ? (2 * n_rows) : n_rows;
    const unsigned blocks   = static_cast<unsigned>((total_warps + kWarpsPerBlk - 1) / kWarpsPerBlk);
    const dim3 block(32u, static_cast<unsigned>(kWarpsPerBlk));
    cudaStream_t st         = static_cast<cudaStream_t>(stream);

    if (rt.cos != nullptr) {
        launch_kv_fused_agx<true>(blocks, block, st, kcur, vcur, w_knorm, n_rows, eps,
                                  theta_scale, ka, pos_k, mtab, rt, kv_rot, kv_hybrid);
    } else {
        launch_kv_fused_agx<false>(blocks, block, st, kcur, vcur, w_knorm, n_rows, eps,
                                   theta_scale, ka, pos_k, mtab, rt, kv_rot, kv_hybrid);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_fused_q_norm_rope_fwht_agx(const float* qfull, int src_stride, const float* w_norm,
                                        float* qout, int n_rows, int head_dim, int n_rot,
                                        float eps, const RopeScaling& rs, const int32_t* pos,
                                        bool kv_rot, void* stream) noexcept {
    if (!env().qsa_fuse_post_qkv) return false;
    const bool ok = qsa_fused_q_norm_rope_fwht_direct_agx(
        qfull, src_stride, w_norm, qout, n_rows, head_dim, n_rot, eps, rs, pos, kv_rot, stream);
    if (ok) log_qsa_fuse_post_qkv_once("q", n_rows, head_dim, kv_rot);
    return ok;
}

bool try_qsa_fused_kv_norm_rope_fwht_agx(float* kcur, float* vcur, const float* w_knorm,
                                         int n_rows, int head_dim, int n_rot, float eps,
                                         const RopeScaling& rs, const int32_t* pos_k,
                                         bool kv_rot, bool kv_hybrid, void* stream) noexcept {
    if (!env().qsa_fuse_post_qkv) return false;
    const bool ok = qsa_fused_kv_norm_rope_fwht_direct_agx(
        kcur, vcur, w_knorm, n_rows, head_dim, n_rot, eps, rs, pos_k, kv_rot, kv_hybrid, stream);
    if (ok) log_qsa_fuse_post_qkv_once("kv", n_rows, head_dim, kv_rot || kv_hybrid);
    return ok;
}

}  // namespace strata::agx::cuda
