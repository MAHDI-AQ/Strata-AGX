// src/agx/cuda/gdn_decode_prep_fused_agx.cu - Fused GDN Decode Prep CUDA Kernel
// (Conv1d(4) + SiLU + Overflow-Safe Max-Scaled Q/K L2-Norm + BF16 Alpha/Beta GEMV + Softplus/A_log + Sigmoid(beta)).
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (strict IEEE FP32, 0 B ptxas reg-spills on sm_86/sm_89).
// Opt-in via STRATA_GDN_DEC_FUSE_PREP=1 (default=0). CUDA-Graph-capture safe (zero host syncs, zero allocations).
//
// Architectural highlights:
//   - Unified 1D grid (ab_blocks + conv_blocks), 128 threads (4 warps) per CTA, ZERO empty CTAs:
//       * bx in [0, ab_blocks): BF16 alpha/beta GEMV (4 rows/CTA x up to 4 tokens/CTA) using 16 KiB
//         bank-conflict-free xor-4 swizzled K-burst SMEM staging (N % 256 == 0 fast path + N % 8 == 0 fallback)
//         -> softplus(alpha + dt) * ssm_a and sigmoid(beta). Exact lane-order FMA parity.
//       * bx in [ab_blocks, ab_blocks + conv_blocks): 1 CTA = 1 128-channel head streaming ALL tokens of its
//         single-slot window or verify_groups slot run in registers (1x conv_w float4 load, 1x qkv load/token,
//         ping-pong 96-byte SMEM L2 reduction with 1 barrier/token on Q/K heads and 0 barriers on V heads).
//   - Deferred-commit & speculative rollback semantics:
//       * commit == false: conv_hist is strictly read-only (0 writes); qkv_L_ untouched for gdn_conv_commit /
//         deferred_commit / ReplaySSM commit strictly on *n_keep committed tokens.
//       * commit == true (t_begin == 0, disjoint per-slot histories): race-free shift-register history commit.

#include "strata/agx/gdn_decode_prep_fused.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::agx {
namespace {

constexpr int kS = kGdnDecPrepHeadDim;   // 128
constexpr int kAbBM = 4;                 // 4 warps = 4 output rows per AB CTA
constexpr int kAbBN = 4;                 // up to 4 tokens per AB CTA
constexpr int kAbKChunks = 4;            // 4 x 256 = 1024 floats staged per sync (16 KiB SMEM total)
constexpr float kL2Pow2Down = 8.271806125530277e-25f;  // 2^-80 exact IEEE-754 power of 2

static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_decode_prep_fused_agx requires ssm_state_size == 128");

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_GDP_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_GDP_GRID_CONSTANT const
#endif

__device__ __forceinline__ float gdp_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float gdp_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float gdp_softplus(float v) {
#if defined(__CUDA_ARCH__)
    return (v > 20.0f) ? v : log1pf(__expf(v));
#else
    return (v > 20.0f) ? v : log1pf(expf(v));
#endif
}

__device__ __forceinline__ float gdp_sigmoid(float v) {
#if defined(__CUDA_ARCH__)
    return 1.0f / (1.0f + __expf(-v));
#else
    return 1.0f / (1.0f + expf(-v));
#endif
}

union GdpSharedMem {
    struct {
        float4 sX[kAbKChunks][kAbBN][2][32];  // 16,384 B (0-way bank-conflict xor-4 swizzle)
    } ab;
    struct {
        float s_max[2][4];
        float s_sum[2][4];
        float s_sum2[2][4];
    } conv;
};
static_assert(sizeof(GdpSharedMem) == 16384, "GdpSharedMem must remain 16 KiB for high occupancy");

__device__ __forceinline__ int32_t gdp_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t gdp_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

// =================================================================================================
// Unified Single-Launch Fused GDN Decode Prep Kernel (0 B ptxas reg-spills on sm_86 & sm_89, 16 KiB Static SMEM)
// MODE: 0 = single slot, 1 = direct GdnConvGroups, 2 = IndirectSlotMapDesc[g][buf] + IndirectSlotTableDev
// =================================================================================================
template <int MODE>
__global__ void __launch_bounds__(kS, 4)
gdn_decode_prep_fused_kernel(
    int ab_blocks, int ab_row_blocks, int n_conv_heads,
    float* __restrict__ hist_single,
    STRATA_AGX_GDP_GRID_CONSTANT strata::kernels::GdnConvGroups groups,
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    int gdn_local_idx, uint64_t gdn_floats, uint64_t conv_off,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ hbuf,
    int C, int qk_heads, float eps, int n_tok, int t_begin, bool commit,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_alpha,
    const uint16_t* __restrict__ w_beta,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    int n_embd, int h_v) {
    __shared__ GdpSharedMem smem;

    const int bx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);   // 0..127
    const int warp = tid >> 5;                       // 0..3
    const int lane = tid & 31;                       // 0..31

    // =============================================================================================
    // Path A: BF16 Alpha/Beta GEMV + Softplus(alpha + dt)*ssm_a + Sigmoid(beta)
    // Scheduled on low CTA indices [0, ab_blocks) so the longer GEMV dot chain dispatches first.
    // =============================================================================================
    if (bx < ab_blocks) {
        const int ab_t = bx / ab_row_blocks;
        const int ab_r = bx - ab_t * ab_row_blocks;
        const int t0 = ab_t * kAbBN;
        const int bt_cnt = (n_tok - t0 < kAbBN) ? (n_tok - t0) : kAbBN;
        if (bt_cnt <= 0) return;

        const int total_rows = 2 * h_v;
        const int row = ab_r * kAbBM + warp;
        const bool valid_row = (row < total_rows);
        const bool is_beta = (row >= h_v);
        const int r = is_beta ? (row - h_v) : row;
        const uint4* const w_ptr = valid_row
            ? reinterpret_cast<const uint4*>((is_beta ? w_beta : w_alpha) +
                                             static_cast<size_t>(r) * static_cast<size_t>(n_embd))
            : nullptr;

        float acc[kAbBN];
#pragma unroll
        for (int it = 0; it < kAbBN; ++it) acc[it] = 0.0f;

        if ((n_embd & 255) == 0) {
            // Fast 0-bank-conflict K-burst SMEM staging path (q4_lite N=2048: 2 syncs; flash_next N=2560: 3 syncs).
            const int n_chunks = n_embd >> 8;
            const int lane_b = lane ^ 4;
            for (int j0 = 0; j0 < n_chunks; j0 += kAbKChunks) {
                const int kc = (n_chunks - j0 < kAbKChunks) ? (n_chunks - j0) : kAbKChunks;
                const int per_tok_f4 = kc << 6;  // kc * 64 float4s per token
                for (int bt = 0; bt < bt_cnt; ++bt) {
                    const float4* const x_tok = reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(t0 + bt) * static_cast<size_t>(n_embd) +
                        (static_cast<size_t>(j0) << 8));
                    for (int idx = tid; idx < per_tok_f4; idx += kS) {
                        const int c = idx >> 6;
                        const int f4 = idx & 63;
                        smem.ab.sX[c][bt][f4 & 1][(f4 >> 1) ^ ((f4 & 1) << 2)] = __ldg(x_tok + idx);
                    }
                }
                uint4 wbuf[kAbKChunks];
#pragma unroll
                for (int c = 0; c < kAbKChunks; ++c) {
                    if (c < kc && w_ptr != nullptr) {
                        wbuf[c] = __ldg(w_ptr + (static_cast<size_t>(j0 + c) << 5) + static_cast<size_t>(lane));
                    } else {
                        wbuf[c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

#pragma unroll
                for (int c = 0; c < kAbKChunks; ++c) {
                    if (c >= kc) break;
                    const uint4 wv = wbuf[c];
                    const float w0 = __uint_as_float(wv.x << 16);
                    const float w1 = __uint_as_float(wv.x & 0xffff0000u);
                    const float w2 = __uint_as_float(wv.y << 16);
                    const float w3 = __uint_as_float(wv.y & 0xffff0000u);
                    const float w4 = __uint_as_float(wv.z << 16);
                    const float w5 = __uint_as_float(wv.z & 0xffff0000u);
                    const float w6 = __uint_as_float(wv.w << 16);
                    const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                    for (int it = 0; it < kAbBN; ++it) {
                        if (it >= bt_cnt) break;
                        const float4 xa = smem.ab.sX[c][it][0][lane];
                        const float4 xb = smem.ab.sX[c][it][1][lane_b];
                        float a = acc[it];
                        a = fmaf(w0, xa.x, a);
                        a = fmaf(w1, xa.y, a);
                        a = fmaf(w2, xa.z, a);
                        a = fmaf(w3, xa.w, a);
                        a = fmaf(w4, xb.x, a);
                        a = fmaf(w5, xb.y, a);
                        a = fmaf(w6, xb.z, a);
                        a = fmaf(w7, xb.w, a);
                        acc[it] = a;
                    }
                }
                if (j0 + kAbKChunks < n_chunks) __syncthreads();
            }
        } else if (valid_row) {
            // General fallback for arbitrary n_embd % 8 == 0 (identical lane-order FMA).
            const int n8 = n_embd >> 3;
            for (int j = lane; j < n8; j += 32) {
                const uint4 wv = __ldg(w_ptr + j);
                const float w0 = __uint_as_float(wv.x << 16);
                const float w1 = __uint_as_float(wv.x & 0xffff0000u);
                const float w2 = __uint_as_float(wv.y << 16);
                const float w3 = __uint_as_float(wv.y & 0xffff0000u);
                const float w4 = __uint_as_float(wv.z << 16);
                const float w5 = __uint_as_float(wv.z & 0xffff0000u);
                const float w6 = __uint_as_float(wv.w << 16);
                const float w7 = __uint_as_float(wv.w & 0xffff0000u);
                for (int it = 0; it < bt_cnt; ++it) {
                    const float* const xt = x + static_cast<size_t>(t0 + it) * static_cast<size_t>(n_embd);
                    const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                    const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                    float a = acc[it];
                    a = fmaf(w0, xa.x, a);
                    a = fmaf(w1, xa.y, a);
                    a = fmaf(w2, xa.z, a);
                    a = fmaf(w3, xa.w, a);
                    a = fmaf(w4, xb.x, a);
                    a = fmaf(w5, xb.y, a);
                    a = fmaf(w6, xb.z, a);
                    a = fmaf(w7, xb.w, a);
                    acc[it] = a;
                }
            }
        }

        if (!valid_row) return;
        const float dt_r = is_beta ? 0.0f : __ldg(&dt[r]);
        const float sa_r = is_beta ? 0.0f : __ldg(&ssm_a[r]);
#pragma unroll
        for (int it = 0; it < kAbBN; ++it) {
            if (it >= bt_cnt) break;
            const float a = gdp_warp_sum(acc[it]);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(t0 + it) * static_cast<size_t>(h_v) + static_cast<size_t>(r);
                if (is_beta) {
                    beta[out_idx] = gdp_sigmoid(a);
                } else {
                    gate[out_idx] = gdp_softplus(a + dt_r) * sa_r;
                }
            }
        }
        return;
    }

    // =============================================================================================
    // Path B: Streaming Conv1d(4) + SiLU + Overflow-Safe Max-Scaled Q/K L2-Norm (+ Optional Commit)
    // 1 CTA = 1 128-channel head streaming all ntok rows of its slot/window in registers.
    // =============================================================================================
    const int conv_idx = bx - ab_blocks;
    float* hist = hist_single;
    const float* qkv_g = qkv;
    float* h_g = hbuf;
    int head = conv_idx;
    int t0 = t_begin;
    int ntok = n_tok;

    if constexpr (MODE == 1) {
        const int g = conv_idx / n_conv_heads;
        if (g >= groups.n) return;
        head = conv_idx - g * n_conv_heads;
        hist = groups.conv[g];
        const size_t off = static_cast<size_t>(groups.first[g]) * static_cast<size_t>(C);
        qkv_g = qkv + off;
        h_g = hbuf + off;
        t0 = 0;
        ntok = groups.ntok[g];
    } else if constexpr (MODE == 2) {
        const int g = conv_idx / n_conv_heads;
        if (g >= gdp_ind_ld_i32(&d_desc->n_runs)) return;
        head = conv_idx - g * n_conv_heads;
        const int b = gdp_ind_ld_i8(d_desc->run_slot, g);
        if (b < 0 || b >= d_tbl->n_slots) return;
        float* const st_base = d_tbl->gdn_state_base[b];
        if (st_base == nullptr) return;
        hist = st_base + static_cast<size_t>(gdn_local_idx) * static_cast<size_t>(gdn_floats) + conv_off;
        const int first_r = gdp_ind_ld_i8(d_desc->run_first, g);
        const int ntok_r = gdp_ind_ld_i8(d_desc->run_ntok, g);
        if (first_r < 0 || ntok_r <= 0) return;
        const size_t off = static_cast<size_t>(first_r) * static_cast<size_t>(C);
        qkv_g = qkv + off;
        h_g = hbuf + off;
        t0 = 0;
        ntok = ntok_r;
    } else {
        if (head >= n_conv_heads) return;
    }
    if (ntok <= 0) return;

    const int c = head * kS + tid;
    const bool do_l2 = (head < qk_heads);

    // Load 4-tap conv weights ONCE per channel (16-byte coalesced load).
    const float4 cw = __ldg(reinterpret_cast<const float4*>(conv_w) + c);

    // Load initial 3-tap causal history window ONCE per channel (supports arbitrary t0 >= 0).
    const size_t h_off = static_cast<size_t>(c) * 3u;
    const int s0 = t0 + 0;
    const int s1 = t0 + 1;
    const int s2 = t0 + 2;
    float p0 = (s0 < 3) ? hist[h_off + static_cast<size_t>(s0)]
                        : __ldg(&qkv_g[static_cast<size_t>(s0 - 3) * static_cast<size_t>(C) + static_cast<size_t>(c)]);
    float p1 = (s1 < 3) ? hist[h_off + static_cast<size_t>(s1)]
                        : __ldg(&qkv_g[static_cast<size_t>(s1 - 3) * static_cast<size_t>(C) + static_cast<size_t>(c)]);
    float p2 = (s2 < 3) ? hist[h_off + static_cast<size_t>(s2)]
                        : __ldg(&qkv_g[static_cast<size_t>(s2 - 3) * static_cast<size_t>(C) + static_cast<size_t>(c)]);

    for (int lt = 0; lt < ntok; ++lt) {
        const size_t row_c = static_cast<size_t>(t0 + lt) * static_cast<size_t>(C) + static_cast<size_t>(c);
        const float xval = __ldg(&qkv_g[row_c]);
        // Match verify_kernels.cu::gdn_conv_l2_body expression verbatim so NVVM contracts
        // p0*cw.x + p1*cw.y in the exact same FMA order (0-ULP bit-identical hbuf).
        const float sum = p0 * cw.x + p1 * cw.y + p2 * cw.z + xval * cw.w;
#if defined(__CUDA_ARCH__)
        float y = sum / (1.0f + __expf(-sum));
#else
        float y = sum / (1.0f + expf(-sum));
#endif

        // Advance shift register in-place (zero global history mutation unless commit == true).
        p0 = p1;
        p1 = p2;
        p2 = xval;

        if (do_l2) {
            // Ping-pong SMEM slot (lt & 1) eliminates inter-iteration WAR races with 1 barrier/token on normal inputs.
            const int pp = lt & 1;
            const float wmax = gdp_warp_max(fabsf(y));
            const float wsq = gdp_warp_sum(y * y);
            if (lane == 0) {
                smem.conv.s_max[pp][warp] = wmax;
                smem.conv.s_sum[pp][warp] = wsq;
            }
            __syncthreads();
            const float lmax = fmaxf(fmaxf(smem.conv.s_max[pp][0], smem.conv.s_max[pp][1]),
                                     fmaxf(smem.conv.s_max[pp][2], smem.conv.s_max[pp][3]));
            if (lmax > 1e10f) {
                // Uniform across all 128 threads: overflow-safe max-scaled L2-norm surviving up to FLT_MAX.
                const float inv_m = (lmax > 1e30f) ? kL2Pow2Down : (1.0f / lmax);
                const float u = y * inv_m;
                const float wsq_s = gdp_warp_sum(u * u);
                if (lane == 0) smem.conv.s_sum2[pp][warp] = wsq_s;
                __syncthreads();
                const float ss_s = smem.conv.s_sum2[pp][0] + smem.conv.s_sum2[pp][1] +
                                   smem.conv.s_sum2[pp][2] + smem.conv.s_sum2[pp][3];
                const float eps_s = (lmax > 1e30f) ? 0.0f : ((eps * inv_m) * inv_m);
                y = u * rsqrtf(ss_s + eps_s);
            } else {
                const float ss = smem.conv.s_sum[pp][0] + smem.conv.s_sum[pp][1] +
                                 smem.conv.s_sum[pp][2] + smem.conv.s_sum[pp][3];
                y *= rsqrtf(ss + eps);
            }
        }

        h_g[row_c] = y;
    }

    // Strict deferred-commit/rollback invariant: write history ONLY on explicit commit (guaranteed t0 == 0).
    if (commit) {
        hist[h_off + 0u] = p0;
        hist[h_off + 1u] = p1;
        hist[h_off + 2u] = p2;
    }
}

bool ptr_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

namespace cuda {

bool gdn_decode_prep_fused_single(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, int n_tok, int t_begin, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, void* stream) noexcept {
    if (!history || !qkv || !conv_w || !hbuf || !x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta) {
        return false;
    }
    if (channels <= 0 || (channels % kS) != 0 || qk_heads < 0 || qk_heads > (channels / kS)) return false;
    if (n_tok <= 0 || t_begin < 0 || (commit && t_begin != 0)) return false;
    if (n_embd <= 0 || (n_embd % 8) != 0 || h_v <= 0) return false;
    if (!ptr_aligned_16(conv_w) || !ptr_aligned_16(x) || !ptr_aligned_16(w_alpha) || !ptr_aligned_16(w_beta)) {
        return false;
    }

    const int n_conv_heads = channels / kS;
    const int ab_row_blocks = (2 * h_v + kAbBM - 1) / kAbBM;
    const int ab_tok_blocks = (n_tok + kAbBN - 1) / kAbBN;
    const int ab_blocks = ab_row_blocks * ab_tok_blocks;
    const int total_blocks = ab_blocks + n_conv_heads;

    strata::kernels::GdnConvGroups empty_groups{};
    gdn_decode_prep_fused_kernel<0><<<static_cast<unsigned>(total_blocks), kS, 0,
                                      static_cast<cudaStream_t>(stream)>>>(
        ab_blocks, ab_row_blocks, n_conv_heads,
        history, empty_groups, nullptr, nullptr, 0, 0ull, 0ull, qkv, conv_w, hbuf,
        channels, qk_heads, eps, n_tok, t_begin, commit,
        x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_decode_prep_fused_groups(
    const strata::kernels::GdnConvGroups& groups, const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, bool commit,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, int n_tok, void* stream) noexcept {
    if (groups.n <= 0 || groups.n > strata::kernels::kGdnGroupsMax) return false;
    if (!qkv || !conv_w || !hbuf || !x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta) return false;
    if (channels <= 0 || (channels % kS) != 0 || qk_heads < 0 || qk_heads > (channels / kS)) return false;
    if (n_tok <= 0 || n_embd <= 0 || (n_embd % 8) != 0 || h_v <= 0) return false;
    if (!ptr_aligned_16(conv_w) || !ptr_aligned_16(x) || !ptr_aligned_16(w_alpha) || !ptr_aligned_16(w_beta)) {
        return false;
    }

    int sum_ntok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.conv[i] || groups.first[i] < 0 || groups.ntok[i] <= 0) return false;
        if (commit) {
            for (int j = 0; j < i; ++j) {
                if (groups.conv[j] == groups.conv[i]) return false;  // Disjointness guard for in-place commit
            }
        }
        sum_ntok += groups.ntok[i];
    }
    if (sum_ntok != n_tok) return false;

    const int n_conv_heads = channels / kS;
    const int ab_row_blocks = (2 * h_v + kAbBM - 1) / kAbBM;
    const int ab_tok_blocks = (n_tok + kAbBN - 1) / kAbBN;
    const int ab_blocks = ab_row_blocks * ab_tok_blocks;
    const int total_blocks = ab_blocks + n_conv_heads * groups.n;

    gdn_decode_prep_fused_kernel<1><<<static_cast<unsigned>(total_blocks), kS, 0,
                                      static_cast<cudaStream_t>(stream)>>>(
        ab_blocks, ab_row_blocks, n_conv_heads,
        nullptr, groups, nullptr, nullptr, 0, 0ull, 0ull, qkv, conv_w, hbuf,
        channels, qk_heads, eps, n_tok, 0, commit,
        x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    return cudaGetLastError() == cudaSuccess;
}

bool try_gdn_decode_prep_fused_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int gdn_local_idx, uint64_t gdn_floats, uint64_t conv_off,
    const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, bool commit, bool run_ab,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, int n_tok, void* stream) noexcept {
    if (run_ab && !env().gdn_dec_fuse_prep) return false;
    if (!d_desc || !d_tbl || !qkv || !conv_w || !hbuf || !stream) return false;
    if (gdn_local_idx < 0 || channels <= 0 || (channels % kS) != 0 || qk_heads < 0 || qk_heads > (channels / kS)) return false;
    if (n_tok <= 0 || n_tok > kIndirectMaxT || !ptr_aligned_16(conv_w)) return false;
    int ab_row_blocks = 0;
    int ab_blocks = 0;
    if (run_ab) {
        if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta) return false;
        if (n_embd <= 0 || (n_embd % 8) != 0 || h_v <= 0) return false;
        if (!ptr_aligned_16(x) || !ptr_aligned_16(w_alpha) || !ptr_aligned_16(w_beta)) return false;
        ab_row_blocks = (2 * h_v + kAbBM - 1) / kAbBM;
        const int ab_tok_blocks = (n_tok + kAbBN - 1) / kAbBN;
        ab_blocks = ab_row_blocks * ab_tok_blocks;
    }
    const int n_conv_heads = channels / kS;
    const int total_blocks = ab_blocks + n_conv_heads * n_tok;
    strata::kernels::GdnConvGroups empty_groups{};
    gdn_decode_prep_fused_kernel<2><<<static_cast<unsigned>(total_blocks), kS, 0,
                                      static_cast<cudaStream_t>(stream)>>>(
        ab_blocks, ab_row_blocks, n_conv_heads,
        nullptr, empty_groups, d_desc, d_tbl, gdn_local_idx, gdn_floats, conv_off,
        qkv, conv_w, hbuf, channels, qk_heads, eps, n_tok, 0, commit,
        x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda

bool verifier_try_gdn_decode_prep_fused_agx(
    bool batch_rec, const std::vector<strata::core::SessionState*>& slots, const int* brow,
    float* single_conv, int64_t gdn_ordinal, uint64_t gdn_floats, uint64_t conv_off,
    const float* qkv, const float* conv_w, float* hbuf,
    int channels, int h_k, int h_v, int n_embd, float eps,
    int tb, int te, bool self_commit, bool keep_rows,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
    void* stream) noexcept {
    if (!env().gdn_dec_fuse_prep) return false;
    const int n = te - tb;
    if (n <= 0 || n > strata::kernels::kVerifyMaxT) return false;

    if (!batch_rec) {
        return cuda::gdn_decode_prep_fused_single(
            single_conv, qkv, conv_w, hbuf, channels, 2 * h_k, eps, n, tb, self_commit,
            x, w_alpha, w_beta, dt, ssm_a, gate_out, beta_out, n_embd, h_v, stream);
    }

    if (brow == nullptr) return false;
    strata::kernels::GdnConvGroups cg{};
    for (int t = tb; t < te;) {
        const int first = t;
        while (t < te && brow[t] == brow[first]) ++t;
        if (cg.n >= strata::kernels::kGdnGroupsMax) return false;
        const int sidx = brow[first];
        if (sidx < 0 || static_cast<size_t>(sidx) >= slots.size() || slots[static_cast<size_t>(sidx)] == nullptr) {
            return false;
        }
        const strata::core::SessionState& sx = *slots[static_cast<size_t>(sidx)];
        const int64_t local_l = gdn_ordinal - sx.gdn_ord0;
        if (sx.gdn_state == nullptr || local_l < 0 || (sx.gdn_alloc > 0 && local_l >= sx.gdn_alloc)) {
            return false;
        }
        const int ntok = t - first;
        if (keep_rows && ntok != 1) return false;
        cg.conv[cg.n] = sx.gdn_state + static_cast<size_t>(local_l) * static_cast<size_t>(gdn_floats) + conv_off;
        cg.first[cg.n] = first;
        cg.ntok[cg.n] = ntok;
        ++cg.n;
    }
    return cuda::gdn_decode_prep_fused_groups(
        cg, qkv, conv_w, hbuf, channels, 2 * h_k, eps, keep_rows,
        x, w_alpha, w_beta, dt, ssm_a, gate_out, beta_out, n_embd, h_v, n, stream);
}

}  // namespace strata::agx
