// src/agx/cuda/qsa_prompt_attn_agx.cu - QSA Prompt Attention Sidecar (sm_86 & sm_89, 0 B ptxas reg-spills).
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills):
//   1. try_qsa_prompt_attn_agx: standalone dense FP32 GQA online-softmax top-K attention (parity suite).
//   2. try_qsa_prompt_attn_gated_agx (STRATA_PF_QSA_GATE_EPILOGUE=1, opt-in):
//      - Shared-KV SMEM union (<21 KiB on G=8 -> 4 CTAs/SM; <31 KiB on G=12 -> 3 CTAs/SM) for
//        --kv q4_0 (KV_MODE=4), --kv k8v4 (KV_MODE=3), --kv int8 (KV_MODE=1), and --kv fp16 (KV_MODE=0).
//      - PTX L2::evict_first cache hints on streaming KV page gathers so KV pages never thrash L2.
//      - Exact Ozaki hi+lo mma.sync.aligned.m16n8k16 FP32-parity accumulation.
//      - Optional in-epilogue orthonormal FWHT-256 un-rotation (rot_out, bit-identical to kv_q4.cu)
//        + fused sigmoid attention gate directly into FP16 o16 (eliminating FP32 attn round-trip,
//        separate fwht256_inplace_cuda launch, and separate gate_attn launch).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

// =================================================================================================
// 1. Standalone Dense FP32 GQA Top-K Attention (existing parity API)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
qsa_prompt_attn_agx_kernel(const float* __restrict__ q,
                           const float* __restrict__ k,
                           const float* __restrict__ v,
                           const int32_t* __restrict__ topk_idx,
                           float* __restrict__ out,
                           int n_tokens, int n_heads, int n_kv_heads, int head_dim, int topk,
                           float scale) {
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    if (t >= n_tokens || h >= n_heads) return;

    const int kv_h = (h * n_kv_heads) / n_heads;
    const size_t q_off = (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const float q_val = (d < head_dim) ? q[q_off + d] : 0.0f;

    __shared__ float s_warp[8];
    const int lane = d & 31;
    const int warp = d >> 5;
    const int32_t* idx_row = topk_idx + static_cast<size_t>(t) * topk;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (int j = 0; j < topk; ++j) {
        const int32_t pos = idx_row[j];
        if (pos < 0) continue;
        const size_t kv_off = (static_cast<size_t>(pos) * n_kv_heads + kv_h) * head_dim;
        float prod = (d < head_dim) ? (q_val * k[kv_off + d]) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        }
        if (lane == 0) s_warp[warp] = prod;
        __syncthreads();
        float dot = 0.0f;
        if (warp == 0) {
            dot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            __syncwarp();
            if (lane == 0) s_warp[0] = dot;
        }
        __syncthreads();

        const float score = s_warp[0] * scale;
        __syncthreads();
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        if (d < head_dim) {
            o_acc = fmaf(p, v[kv_off + d], o_acc * alpha);
        }
        m_run = m_new;
    }

    if (d < head_dim) {
        out[q_off + d] = (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
    }
}

// =================================================================================================
// 2. Shared-KV Ozaki Tensor-Core QSA Prompt Attention + FWHT-256 + Sigmoid Gate Epilogue (sm_80+)
// =================================================================================================

constexpr int kPaHD = 256;
constexpr int kPaG = static_cast<int>(strata::core::kCompiledGeometry.n_head /
                                      strata::core::kCompiledGeometry.n_head_kv);
constexpr int kPaGPad = (kPaG <= 8) ? 8 : 16;
constexpr int kPaCH = 32;
constexpr int kPaThreads = 128;   // 4 warps
constexpr int kPaQS = kPaHD + 8;  // bank-conflict-free half stride

static_assert(kPaG >= 1 && kPaG <= 16, "qsa_prompt_attn_agx: G must be in [1, 16]");
static_assert(kPaHD == strata::core::kCompiledGeometry.head_dim,
              "qsa_prompt_attn_agx: compiled geometry head_dim must be 256");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint64_t pa_make_l2_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 pa_ld_ef_u128(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint16_t pa_ld_ef_u16(const void* p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;\n"
                 : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void pa_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pa_i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pa_pack_h2(float lo_k, float hi_k) {
    const __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#endif  // __CUDA_ARCH__ >= 800

// Shared-KV SMEM layout: K is read only during Q*K^T and V is read only during P*V, so they share
// one union buffer. Saves 8.7 KiB on q4_0/k8v4/int8 (20.6 KiB on G=8 -> 4 CTAs/SM; 30.2 KiB on G=12
// -> 3 CTAs/SM) and 16.9 KiB on fp16 (28.8 KiB on G=8 -> 3 CTAs/SM)
template <int KV_MODE>
struct PaGatedSmem {
    static constexpr bool kFp16KV = (KV_MODE == 0);
    using KvElem = typename std::conditional<kFp16KV, __half, int8_t>::type;
    static constexpr int kKvRow = kFp16KV ? (kPaHD + 8) : (kPaHD + 16);
    static constexpr int kNgK = (KV_MODE == 4) ? (kPaHD / strata::kernels::QK4_0) : 4;
    static constexpr int kNgV = (KV_MODE == 4 || KV_MODE == 3) ? (kPaHD / strata::kernels::QK4_0) : 4;

    __half qh[kPaGPad][kPaQS];
    __half ql[kPaGPad][kPaQS];
    union {
        KvElem k[kPaCH][kKvRow];
        KvElem v[kPaCH][kKvRow];
    } kv;
    float ks[kPaCH][kNgK];
    float vs[kPaCH][kNgV];
    float s[kPaGPad][kPaCH + 1];
    float qmax[kPaThreads / 32];
    float alpha[kPaGPad];
    float lsum[kPaGPad];
    float mrow[kPaGPad];
    long long row[kPaCH];
};

template <int KV_MODE, bool ROT_OUT, bool Base2Sfu = false>
__global__ void __launch_bounds__(kPaThreads, (KV_MODE == 0) ? 3 : ((kPaG <= 8) ? 4 : 3))
qsa_prompt_attn_gated_agx_kernel(const float* __restrict__ q,
                                 strata::kernels::QsaAttnPools p,
                                 const int32_t* __restrict__ ids,
                                 const int32_t* __restrict__ steps,
                                 int n_kv_heads,
                                 int page_size,
                                 float scale_log2,
                                 int cap,
                                 const float* __restrict__ qf,
                                 uint16_t* __restrict__ o16,
                                 int64_t ld16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PaGatedSmem<KV_MODE>& S = *reinterpret_cast<PaGatedSmem<KV_MODE>*>(smem_raw);
    static_assert(sizeof(PaGatedSmem<KV_MODE>) >= static_cast<size_t>(kPaG) * kPaHD * sizeof(float),
                  "epilogue float[G][256] staging must fit inside PaGatedSmem");

    const uint64_t ef_pol = pa_make_l2_evict_first();
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int n_head = n_kv_heads * kPaG;
    q += static_cast<size_t>(qi) * n_head * kPaHD + static_cast<size_t>(kvh) * kPaG * kPaHD;
    ids += static_cast<size_t>(qi) * cap;
    const int n = __ldg(steps + static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepWidth);
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    // Power-of-two Q prescale + exact Ozaki hi/lo split into SMEM.
    float qm = 0.0f;
    for (int i = t; i < kPaG * kPaHD; i += kPaThreads) qm = fmaxf(qm, fabsf(__ldg(q + i)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = (qm > 0.0f) ? ldexpf(1.0f, 14 - qe) : 0.0f;
    const float qdown = (qm > 0.0f) ? ldexpf(scale_log2, qe - 14) : 0.0f;
    for (int i = t; i < kPaGPad * kPaHD; i += kPaThreads) {
        const int h = i / kPaHD;
        const int d = i % kPaHD;
        const float x = (h < kPaG) ? (__ldg(q + static_cast<size_t>(h) * kPaHD + d) * qup) : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < kPaGPad) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();

    constexpr int kAccC = (kPaG <= 8) ? 2 : 4;
    float acc[8][kAccC];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int c = 0; c < kAccC; ++c) acc[j][c] = 0.0f;

    const bool pow2_pg = (page_size & (page_size - 1)) == 0;
    const int pg_shift = __ffs(page_size) - 1;
    const int pg_mask = page_size - 1;

    constexpr int kQ4Blks = kPaHD / strata::kernels::QK4_0;
    constexpr int kQ4RowBytes = kQ4Blks * static_cast<int>(sizeof(strata::kernels::block_q4_0));

    auto gather_q4_plane = [&](const uint8_t* pool_q4, int8_t (*dst_mat)[PaGatedSmem<KV_MODE>::kKvRow],
                               float (*dst_sc)[kQ4Blks]) {
        for (int i = t; i < kPaCH * kQ4Blks; i += kPaThreads) {
            const int c = i / kQ4Blks;
            const int b = i % kQ4Blks;
            const long long r = S.row[c];
            uint4 lo = make_uint4(0u, 0u, 0u, 0u);
            uint4 hi = make_uint4(0u, 0u, 0u, 0u);
            float d = 0.0f;
            if (r >= 0) {
                const auto* blk = reinterpret_cast<const strata::kernels::block_q4_0*>(
                    pool_q4 + r * kQ4RowBytes) + b;
                d = __half2float(__ushort_as_half(pa_ld_ef_u16(&blk->d, ef_pol)));
                const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                uint32_t w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w[j] = static_cast<uint32_t>(pa_ld_ef_u16(q16 + 2 * j, ef_pol)) |
                           (static_cast<uint32_t>(pa_ld_ef_u16(q16 + 2 * j + 1, ef_pol)) << 16);
                }
                lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
            }
            int8_t* dst = &dst_mat[c][b * strata::kernels::QK4_0];
            reinterpret_cast<uint4*>(dst)[0] = lo;
            reinterpret_cast<uint4*>(dst)[1] = hi;
            dst_sc[c][b] = d;
        }
    };

    for (int c0 = 0; c0 < n; c0 += kPaCH) {
        const int nh = min(kPaCH, n - c0);
        if (t < kPaCH) {
            long long r = -1;
            if (t < nh) {
                const int cell = __ldg(ids + c0 + t);
                if (cell >= 0) {
                    const int pg_idx = pow2_pg ? (cell >> pg_shift) : static_cast<int>(static_cast<unsigned>(cell) / static_cast<unsigned>(page_size));
                    const int pg_off = pow2_pg ? (cell & pg_mask) : static_cast<int>(static_cast<unsigned>(cell) % static_cast<unsigned>(page_size));
                    const long long page = static_cast<long long>(__ldg(p.page_table + pg_idx));
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + pg_off;
                }
            }
            S.row[t] = r;
        }
        __syncthreads();  // previous chunk's P*V is done with kv/s; S.row[] is ready

        // Phase 1: Gather K only into shared S.kv.k + S.ks (L2::evict_first).
        if constexpr (KV_MODE == 4) {
            gather_q4_plane(p.k_q4, S.kv.k, S.ks);
        } else if constexpr (KV_MODE == 1 || KV_MODE == 3) {
            constexpr int kPieces = kPaHD / 16;
            for (int i = t; i < kPaCH * kPieces; i += kPaThreads) {
                const int c = i / kPieces;
                const int pc = i % kPieces;
                const long long r = S.row[c];
                const uint4 kx = (r >= 0) ? pa_ld_ef_u128(p.k_q + r * kPaHD + pc * 16, ef_pol)
                                          : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            for (int i = t; i < kPaCH * 4; i += kPaThreads) {
                const int c = i >> 2;
                const int g = i & 3;
                const long long r = S.row[c];
                S.ks[c][g] = (r >= 0)
                    ? __half2float(__ushort_as_half(pa_ld_ef_u16(p.k_scale + r * (kPaHD / strata::kernels::KV_Q8_GROUP) + g, ef_pol)))
                    : 0.0f;
            }
        } else {
            // KV_MODE == 0 (FP16 K)
            constexpr int kPieces = (kPaHD * 2) / 16;
            for (int i = t; i < kPaCH * kPieces; i += kPaThreads) {
                const int c = i / kPieces;
                const int pc = i % kPieces;
                const long long r = S.row[c];
                const uint4 kx = (r >= 0) ? pa_ld_ef_u128(p.k_pool + r * kPaHD + pc * 8, ef_pol)
                                          : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            for (int i = t; i < kPaCH * 4; i += kPaThreads) {
                S.ks[i >> 2][i & 3] = 1.0f;
            }
        }
        __syncthreads();

        // Phase 2: Exact Ozaki hi+lo Q * K^T scores into S.s.
        constexpr int kNgK = PaGatedSmem<KV_MODE>::kNgK;
        constexpr int kKpg = (kPaHD / 16) / kNgK;
        {
            const int cb = warp * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < kNgK; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < kKpg; ++kk) {
                    const int k0 = (g * kKpg + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    if constexpr (kPaG > 8) {
                        ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                        ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                        al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                        al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    } else {
                        ah[1] = 0u; ah[3] = 0u; al[1] = 0u; al[3] = 0u;
                    }
                    if constexpr (KV_MODE != 0) {
                        b[0] = pa_i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = pa_i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    pa_mma16816(tg, ah, b);
                    pa_mma16816(tg, al, b);
                }
                const float s0 = S.ks[cb + 2 * tig][g];
                const float s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                if constexpr (kPaG > 8) {
                    sc[2] = fmaf(tg[2], s0, sc[2]);
                    sc[3] = fmaf(tg[3], s1, sc[3]);
                }
            }
            const int c = cb + 2 * tig;
            const bool ok0 = (c < nh && S.row[c] >= 0);
            const bool ok1 = (c + 1 < nh && S.row[c + 1] >= 0);
            S.s[gid][c] = ok0 ? (sc[0] * qdown) : -INFINITY;
            S.s[gid][c + 1] = ok1 ? (sc[1] * qdown) : -INFINITY;
            if constexpr (kPaG > 8) {
                S.s[gid + 8][c] = ok0 ? (sc[2] * qdown) : -INFINITY;
                S.s[gid + 8][c + 1] = ok1 ? (sc[3] * qdown) : -INFINITY;
            }
        }
        __syncthreads();  // scores done reading S.kv.k AND done writing S.s

        // Phase 3: Gather V over shared S.kv.v + S.vs AND compute online softmax on disjoint S.s
        // under a SINGLE barrier pair (zero extra __syncthreads()).
        if constexpr (KV_MODE == 4 || KV_MODE == 3) {
            gather_q4_plane(p.v_q4, S.kv.v, S.vs);
        } else if constexpr (KV_MODE == 1) {
            constexpr int kPieces = kPaHD / 16;
            for (int i = t; i < kPaCH * kPieces; i += kPaThreads) {
                const int c = i / kPieces;
                const int pc = i % kPieces;
                const long long r = S.row[c];
                const uint4 vx = (r >= 0) ? pa_ld_ef_u128(p.v_q + r * kPaHD + pc * 16, ef_pol)
                                          : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
            }
            for (int i = t; i < kPaCH * 4; i += kPaThreads) {
                const int c = i >> 2;
                const int g = i & 3;
                const long long r = S.row[c];
                S.vs[c][g] = (r >= 0)
                    ? __half2float(__ushort_as_half(pa_ld_ef_u16(p.v_scale + r * (kPaHD / strata::kernels::KV_Q8_GROUP) + g, ef_pol)))
                    : 0.0f;
            }
        } else {
            constexpr int kPieces = (kPaHD * 2) / 16;
            for (int i = t; i < kPaCH * kPieces; i += kPaThreads) {
                const int c = i / kPieces;
                const int pc = i % kPieces;
                const long long r = S.row[c];
                const uint4 vx = (r >= 0) ? pa_ld_ef_u128(p.v_pool + r * kPaHD + pc * 8, ef_pol)
                                          : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
            }
            for (int i = t; i < kPaCH * 4; i += kPaThreads) {
                S.vs[i >> 2][i & 3] = 1.0f;
            }
        }

        {
            constexpr int kPer = kPaCH / 8;
            const int r = t >> 3;
            const int sub = t & 7;
            if (r < kPaGPad) {
                float x[kPer];
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    x[j] = S.s[r][sub * kPer + j];
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    const float e = (x[j] == -INFINITY) ? 0.0f : (Base2Sfu ? vulcan_ex2_ftz(x[j] - m_new) : exp2f(x[j] - m_new));
                    S.s[r][sub * kPer + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = (m_old == -INFINITY) ? 0.0f : (Base2Sfu ? vulcan_ex2_ftz(m_old - m_new) : exp2f(m_old - m_new));
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
        }
        __syncthreads();

        // Phase 4: Exact Ozaki hi+lo P * V accumulation.
        {
            constexpr int kNgV = PaGatedSmem<KV_MODE>::kNgV;
            constexpr int kGpw = kNgV / 4;
            constexpr int kJpg = 8 / kGpw;
            float vdown_g[kGpw];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < kGpw; ++gi) {
                const int vg = warp * kGpw + gi;
                float vmax = 0.0f;
#pragma unroll
                for (int c = lane; c < kPaCH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
                vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
                for (int ks = 0; ks < kPaCH / 16; ++ks) {
                    const int cA = ks * 16 + 2 * tig;
                    const int cB = cA + 8;
                    const float w0 = S.vs[cA][vg] * vup;
                    const float w1 = S.vs[cA + 1][vg] * vup;
                    const float w2 = S.vs[cB][vg] * vup;
                    const float w3 = S.vs[cB + 1][vg] * vup;
                    const float p00 = S.s[gid][cA] * w0;
                    const float p01 = S.s[gid][cA + 1] * w1;
                    const float p02 = S.s[gid][cB] * w2;
                    const float p03 = S.s[gid][cB + 1] * w3;
                    uint32_t ah[4], al[4];
                    ah[0] = pa_pack_h2(p00, p01);
                    ah[2] = pa_pack_h2(p02, p03);
                    {
                        const __half2* h = reinterpret_cast<const __half2*>(ah);
                        float2 f = __half22float2(h[0]);
                        al[0] = pa_pack_h2(p00 - f.x, p01 - f.y);
                        f = __half22float2(h[2]);
                        al[2] = pa_pack_h2(p02 - f.x, p03 - f.y);
                    }
                    if constexpr (kPaG > 8) {
                        const float p10 = S.s[gid + 8][cA] * w0;
                        const float p11 = S.s[gid + 8][cA + 1] * w1;
                        const float p12 = S.s[gid + 8][cB] * w2;
                        const float p13 = S.s[gid + 8][cB + 1] * w3;
                        ah[1] = pa_pack_h2(p10, p11);
                        ah[3] = pa_pack_h2(p12, p13);
                        const __half2* h = reinterpret_cast<const __half2*>(ah);
                        float2 f = __half22float2(h[1]);
                        al[1] = pa_pack_h2(p10 - f.x, p11 - f.y);
                        f = __half22float2(h[3]);
                        al[3] = pa_pack_h2(p12 - f.x, p13 - f.y);
                    } else {
                        ah[1] = 0u; ah[3] = 0u; al[1] = 0u; al[3] = 0u;
                    }
#pragma unroll
                    for (int jj = 0; jj < kJpg; ++jj) {
                        const int j = gi * kJpg + jj;
                        const int d = warp * 64 + j * 8 + gid;
                        uint32_t b[2];
                        if constexpr (KV_MODE != 0) {
                            const uint32_t x0 = static_cast<uint8_t>(S.kv.v[cA][d]) |
                                                (static_cast<uint32_t>(static_cast<uint8_t>(S.kv.v[cA + 1][d])) << 8);
                            const uint32_t x1 = static_cast<uint8_t>(S.kv.v[cB][d]) |
                                                (static_cast<uint32_t>(static_cast<uint8_t>(S.kv.v[cB + 1][d])) << 8);
                            b[0] = pa_i8x2_to_h2(x0);
                            b[1] = pa_i8x2_to_h2(x1);
                        } else {
                            const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                            const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                            b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                            b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                        }
                        pa_mma16816(tmp[j], ah, b);
                        pa_mma16816(tmp[j], al, b);
                    }
                }
            }
            const float a0 = S.alpha[gid];
            const float a1 = (kPaG > 8) ? S.alpha[gid + 8] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / kJpg];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                if constexpr (kPaG > 8) {
                    acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                    acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
                }
            }
        }
    }

    // Epilogue: normalize -> stage float[G][256] inside dead S -> optional bit-identical FWHT-256
    // un-rotation -> fused sigmoid(gate) -> coalesced FP16 writeout to o16.
    const float l0 = S.lsum[gid];
    const float i0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    [[maybe_unused]] float i1 = 0.0f;
    if constexpr (kPaG > 8) {
        const float l1 = S.lsum[gid + 8];
        i1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    __syncthreads();

    float (*ep)[kPaHD] = reinterpret_cast<float (*)[kPaHD]>(smem_raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(&ep[gid][d]) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if constexpr (kPaG > 8) {
            if (gid + 8 < kPaG) {
                *reinterpret_cast<float2*>(&ep[gid + 8][d]) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
            }
        }
    }
    __syncthreads();

    const float* const qf_kvh = qf + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * kPaG) * (2 * kPaHD) + kPaHD;
    uint16_t* const o16_kvh = o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(kvh) * kPaG * kPaHD;

    for (int h = warp; h < kPaG; h += 4) {
        float reg[8];
        constexpr float kFwhtScale = ROT_OUT ? (1.0f / 16.0f) : 1.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            reg[i] = ep[h][i * 32 + lane] * kFwhtScale;
        }
        if constexpr (ROT_OUT) {
            // Exact 8-stage orthonormal FWHT-256 (bit-identical to strata::kernels::fwht256_kernel).
#pragma unroll
            for (int hs = 1; hs < 32; hs <<= 1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = reg[j];
                    const float val2 = __shfl_xor_sync(0xffffffffu, val, hs, 32);
                    reg[j] = ((lane & hs) == 0) ? (val + val2) : (val2 - val);
                }
            }
#pragma unroll
            for (int hs = 32; hs < kPaHD; hs <<= 1) {
                const int step = hs >> 5;
#pragma unroll
                for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
                    for (int k = 0; k < step; ++k) {
                        const float x = reg[j + k];
                        const float y = reg[j + k + step];
                        reg[j + k] = x + y;
                        reg[j + k + step] = x - y;
                    }
                }
            }
        }
        const float* const g_row = qf_kvh + static_cast<size_t>(h) * (2 * kPaHD);
        uint16_t* const o_row = o16_kvh + static_cast<size_t>(h) * kPaHD;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 32 + lane;
            const float gv = __ldg(g_row + d);
            const float g_sig = Base2Sfu ? vulcan_sigmoid_ex2_rcp(gv) : (1.0f / (1.0f + expf(-gv)));
            o_row[d] = __half_as_ushort(__float2half_rn(reg[i] * g_sig));
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) cap; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

template <int KV_MODE, bool ROT_OUT>
bool launch_pa_gated(const float* q,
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
    constexpr int bytes = static_cast<int>(sizeof(PaGatedSmem<KV_MODE>));
    const bool base2_sfu = env().vulcan_base2_ex2_sfu;
    auto* fn = base2_sfu ? qsa_prompt_attn_gated_agx_kernel<KV_MODE, ROT_OUT, true>
                         : qsa_prompt_attn_gated_agx_kernel<KV_MODE, ROT_OUT, false>;
    if constexpr (bytes > 49152) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(kPaHD));
    const dim3 grid(static_cast<unsigned>(n_q), static_cast<unsigned>(s.n_head_kv));
    fn<<<grid, kPaThreads, bytes, st>>>(q, pools, ids, steps, static_cast<int>(s.n_head_kv),
                                        static_cast<int>(s.page_size), scale_log2,
                                        static_cast<int>(cap), qf, o16, ld16);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

int cached_device_cc() noexcept {
    static std::atomic<int> cc_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int c = cc_dev[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0, minr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        c = maj * 10 + minr;
        cc_dev[dev].store(c, std::memory_order_release);
    }
    return c;
}

}  // namespace

bool try_qsa_prompt_attn_agx(const void* q, const void* k, const void* v,
                             const int32_t* topk_idx, void* out,
                             int n_tokens, int n_heads, int n_kv_heads, int head_dim,
                             int topk, void* stream) noexcept {
    if (q == nullptr || k == nullptr || v == nullptr || topk_idx == nullptr || out == nullptr) return false;
    if (n_tokens <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 || topk <= 0) return false;

    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(n_tokens));
    qsa_prompt_attn_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v),
        topk_idx, static_cast<float*>(out), n_tokens, n_heads, n_kv_heads, head_dim, topk, scale);
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_prompt_attn_gated_agx(const float* q,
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
                                   void* stream) noexcept {
    if (n_q <= 0 || q == nullptr || qf == nullptr || o16 == nullptr || ids == nullptr || steps == nullptr ||
        pools.page_table == nullptr || cap <= 0 || s.head_dim != kPaHD ||
        s.n_head != static_cast<int64_t>(kPaG) * s.n_head_kv || ld16 < s.n_head * kPaHD || s.page_size <= 0) {
        return false;
    }
    if (strata::kernels::qsa_pools_fp8(pools)) return false;
    if (cached_device_cc() < 80) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (pools.k_q4 != nullptr && pools.v_q4 != nullptr) {
        return rot_out
            ? launch_pa_gated<4, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
            : launch_pa_gated<4, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
    }
    if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr && pools.k_q4 == nullptr) {
        return rot_out
            ? launch_pa_gated<3, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
            : launch_pa_gated<3, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
    }
    if (pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
        pools.k_q4 == nullptr && pools.v_q4 == nullptr) {
        return rot_out
            ? launch_pa_gated<1, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
            : launch_pa_gated<1, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
    }
    if (pools.k_pool != nullptr && pools.v_pool != nullptr && pools.k_q == nullptr && pools.k_q4 == nullptr &&
        pools.v_q4 == nullptr && pools.storage == strata::memory::KvFormat::Fp16) {
        return rot_out
            ? launch_pa_gated<0, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
            : launch_pa_gated<0, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
    }
    return false;
}

}  // namespace strata::agx::cuda
