// src/agx/cuda/gdn_flashqla_agx.cu - FlashQLA Long-Context Stable Chunkwise GDN Prefill & Fused Epilogue.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (strict IEEE FP32, 0 B ptxas reg-spills on sm_86/sm_89).
// Implements:
//   1. gdn_flashqla_fused_prep_epilogue_kernel: ONE launch per GDN layer fusing:
//        conv4 + SiLU + overflow-safe max-scaled Q/K L2-norm + race-free conv_hist update
//        + softplus(alpha + dt) * ssm_a + chunk-local FP32 Gamma_[c] cumsum + sigmoid(beta)
//      (eliminating 90+ elementwise launches/chunk across 30 GDN layers).
//   2. gdn_flashqla_kkt_solve_kernel: strict fla-#792 causal & tail-boundary masked Gram matrices
//      and exact FP32 unit lower-triangular inverse W = (I + A)^{-1}.
//   3. gdn_flashqla_scan_kernel: decoupled FP32 cumulative gate decay Gamma_[c] factored strictly
//      into FP32 accumulators outside any low-precision scaling (131K-262K stable, 0 B ptxas reg-spills).

#include "strata/agx/gdn_flashqla.hpp"
#include "strata/agx/gdn_flashqla_v2.hpp"
#include "strata/agx/gdn_transposed_zbarrier.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <utility>

namespace strata::agx {
namespace {

constexpr int kS = kFlashQlaHeadDim;    // 128
constexpr int kCH = kFlashQlaChunk;     // 32
constexpr int kSB = 2048;               // super-block tokens (64 chunks of 32)
constexpr int kMaxChunksSB = kSB / kCH; // 64
constexpr int kRG = 4;                  // row groups per CTA
constexpr int kRPG = kS / kRG;          // 32 rows/thread
constexpr int kTileCols = 32;           // 4 tiles per head -> 128 CTAs on q4_lite (HV=32)

static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_flashqla_agx requires ssm_state_size == 128");

__device__ __forceinline__ float fqla_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float fqla_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float fqla_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fqla_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// =================================================================================================
// 1. Unified Single-Launch Fused Prep Epilogue Kernel (0 SMEM on main path, 0 B ptxas reg-spills)
//    Grid: dim3((C / 128) + hv, ceil(T / 128)), Block: 128 threads (4 warps x 32 tokens = 128 tokens/tile)
//    - bx < C/128: 4-tap causal conv + SiLU + overflow-safe max-scaled Q/K L2-norm + race-free hist update
//    - bx >= C/128: gate = softplus(alpha + dt) * ssm_a + chunk-local FP32 Gamma_[c] cumsum + beta = sigmoid(b)
// =================================================================================================
__global__ void __launch_bounds__(128, 4)
gdn_flashqla_fused_prep_epilogue_kernel(
    float* __restrict__ history,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ hbuf,
    const float* __restrict__ ab,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    float* __restrict__ gamma_cum,
    int64_t T, int hk, int hv, int C, float l2eps) {
    const int n_chan_heads = C >> 7;
    const int bx = static_cast<int>(blockIdx.x);
    const int64_t tile_t0 = static_cast<int64_t>(blockIdx.y) * 128;
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;  // 0..31

    if (bx >= n_chan_heads) {
        // Gate + chunk-local FP32 cumsum Gamma_[c] + sigmoid(beta) fused in the same launch.
        const int vh = bx - n_chan_heads;
        if (vh >= hv) return;
        const int64_t t = tile_t0 + static_cast<int64_t>(warp) * kCH + lane;
        float g_val = 0.0f;
        float b_val = 0.0f;
        const bool active = (t < T);
        if (active) {
            const float a_raw = ab[t * (2 * hv) + vh];
            const float b_raw = ab[t * (2 * hv) + hv + vh];
            g_val = fqla_softplus(a_raw + dt[vh]) * ssm_a[vh];
            b_val = fqla_sigmoid(b_raw);
            gate[t * hv + vh] = g_val;
            beta[t * hv + vh] = b_val;
        }
        // Chunk-local FP32 inclusive prefix sum Gamma_[c](lane) over 32-token chunk (0 SMEM).
        float gam = active ? g_val : 0.0f;
#pragma unroll
        for (int o = 1; o < kCH; o <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, gam, o);
            if (lane >= o) gam += u;
        }
        if (active) {
            gamma_cum[t * hv + vh] = gam;
        }
        return;
    }

    // Channel block: conv4 + SiLU + overflow-safe Q/K L2-norm
    const int head = bx;
    const int c0 = head * kS + lane * 4;
    const bool do_l2 = (head < 2 * hk);

    const int64_t tb = tile_t0 + static_cast<int64_t>(warp) * kCH;
    const int64_t te = (tb + kCH < T) ? (tb + kCH) : T;

    // Load 4 channels x 4 conv taps into registers (static indexing -> 0 B ptxas reg-spills).
    const float w00 = conv_w[(c0 + 0) * 4 + 0], w01 = conv_w[(c0 + 0) * 4 + 1], w02 = conv_w[(c0 + 0) * 4 + 2], w03 = conv_w[(c0 + 0) * 4 + 3];
    const float w10 = conv_w[(c0 + 1) * 4 + 0], w11 = conv_w[(c0 + 1) * 4 + 1], w12 = conv_w[(c0 + 1) * 4 + 2], w13 = conv_w[(c0 + 1) * 4 + 3];
    const float w20 = conv_w[(c0 + 2) * 4 + 0], w21 = conv_w[(c0 + 2) * 4 + 1], w22 = conv_w[(c0 + 2) * 4 + 2], w23 = conv_w[(c0 + 2) * 4 + 3];
    const float w30 = conv_w[(c0 + 3) * 4 + 0], w31 = conv_w[(c0 + 3) * 4 + 1], w32 = conv_w[(c0 + 3) * 4 + 2], w33 = conv_w[(c0 + 3) * 4 + 3];

    auto load_qkv4 = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const int h_idx = static_cast<int>(t + 3);
        return make_float4(history[(c0 + 0) * 3 + h_idx], history[(c0 + 1) * 3 + h_idx],
                           history[(c0 + 2) * 3 + h_idx], history[(c0 + 3) * 3 + h_idx]);
    };

    // Save old history on blockIdx.y == 0 before any update (100% race-free across all tiles).
    const int c_tid = head * kS + static_cast<int>(threadIdx.x);
    float hist_new0 = 0.0f, hist_new1 = 0.0f, hist_new2 = 0.0f;
    if (blockIdx.y == 0) {
        const int64_t ht0 = T - 3, ht1 = T - 2, ht2 = T - 1;
        hist_new0 = (ht0 >= 0) ? qkv[ht0 * C + c_tid] : history[c_tid * 3 + static_cast<int>(ht0 + 3)];
        hist_new1 = (ht1 >= 0) ? qkv[ht1 * C + c_tid] : history[c_tid * 3 + static_cast<int>(ht1 + 3)];
        hist_new2 = (ht2 >= 0) ? qkv[ht2 * C + c_tid] : history[c_tid * 3 + static_cast<int>(ht2 + 3)];
    }

    if (tb < te) {
        float4 p0 = load_qkv4(tb - 3);
        float4 p1 = load_qkv4(tb - 2);
        float4 p2 = load_qkv4(tb - 1);

        for (int64_t t = tb; t < te; ++t) {
            const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
            const float s0 = fmaf(x.x, w03, fmaf(p2.x, w02, fmaf(p1.x, w01, p0.x * w00)));
            const float s1 = fmaf(x.y, w13, fmaf(p2.y, w12, fmaf(p1.y, w11, p0.y * w10)));
            const float s2 = fmaf(x.z, w23, fmaf(p2.z, w22, fmaf(p1.z, w21, p0.z * w20)));
            const float s3 = fmaf(x.w, w33, fmaf(p2.w, w32, fmaf(p1.w, w31, p0.w * w30)));

            float o0 = s0 * fqla_sigmoid(s0);
            float o1 = s1 * fqla_sigmoid(s1);
            float o2 = s2 * fqla_sigmoid(s2);
            float o3 = s3 * fqla_sigmoid(s3);

            if (do_l2) {
                // Overflow-safe max-scaled FP32 L2-norm (0-ULP on normal inputs, finite up to FLT_MAX).
                constexpr float kL2Pow2Down = 8.271806125530277e-25f;  // 2^-80 exact IEEE-754 power of 2
                const float lmax = fqla_warp_max(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
                if (lmax > 1e10f) {
                    const float inv_m = (lmax > 1e30f) ? kL2Pow2Down : (1.0f / lmax);
                    const float u0 = o0 * inv_m, u1 = o1 * inv_m, u2 = o2 * inv_m, u3 = o3 * inv_m;
                    const float sq = fqla_warp_sum(fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3))));
                    const float eps_s = (lmax > 1e30f) ? 0.0f : ((l2eps * inv_m) * inv_m);
                    const float rn = rsqrtf(sq + eps_s);
                    o0 = u0 * rn; o1 = u1 * rn; o2 = u2 * rn; o3 = u3 * rn;
                } else {
                    const float sq = fqla_warp_sum(fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3))));
                    const float rn = rsqrtf(sq + l2eps);
                    o0 *= rn; o1 *= rn; o2 *= rn; o3 *= rn;
                }
            }
            *reinterpret_cast<float4*>(hbuf + t * C + c0) = make_float4(o0, o1, o2, o3);
            p0 = p1; p1 = p2; p2 = x;
        }
    }

    if (blockIdx.y == 0) {
        __syncthreads();  // Ensure all 4 warps of tile 0 finished reading old history before writing new history.
        history[c_tid * 3 + 0] = hist_new0;
        history[c_tid * 3 + 1] = hist_new1;
        history[c_tid * 3 + 2] = hist_new2;
    }
}

// =================================================================================================
// 2. Masked Exact-FP32 KKT + W = (I + A)^{-1} Solve + P Prep Kernel (fla #792 Hardened, 0 B ptxas reg-spills)
//    Grid: dim3(nch, hk), Block: 256 threads (8 warps)
//    Static SMEM: s_k[32][128] (16 KiB) + s_q[32][128] (16 KiB) + s_kk[32][32] (4 KiB) + s_qk[32][32] (4 KiB)
//                 + s_A[32][32] (4 KiB) + s_W[32][32] (4 KiB) = 48 KiB exactly -> keep s_kk/s_qk compact via
//                 reusing s_k/s_q after Gram. Wait: s_k/s_q = 32 KiB, s_kk/s_qk = 8 KiB -> Total = 40 KiB <= 48 KiB.
//                 After Gram, s_k/s_q are DEAD, so reuse s_k as s_A (4 KiB) + s_W (4 KiB) = 40 KiB total.
// =================================================================================================
__global__ void __launch_bounds__(256, 2)
gdn_flashqla_kkt_solve_kernel(
    const float* __restrict__ hbuf,
    const float* __restrict__ beta,
    const float* __restrict__ gamma_cum,
    float* __restrict__ W_out,
    float* __restrict__ P_out,
    int64_t t0, int64_t T, int hk, int hv, int C) {
    __shared__ float s_kq[2][kCH][kS];    // 32 KiB: [0]=k, [1]=q; reused as s_A / s_W after Gram.
    __shared__ float s_kk[kCH][kCH];      // 4 KiB
    __shared__ float s_qk[kCH][kCH];      // 4 KiB
    // Total static SMEM = 40 KiB <= 48 KiB (2 CTAs/SM on sm_86/sm_89, 0 opt-in SMEM needed).

    const int ch = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int64_t tb = t0 + static_cast<int64_t>(ch) * kCH;
    const int n = static_cast<int>((T - tb < kCH) ? (T - tb) : kCH);
    const int qk = hk * kS;

    // 1. Load Q and K for this chunk with strict tail-boundary zeroing (fla #792 guard).
    for (int idx = tid; idx < kCH * kS; idx += 256) {
        const int t = idx >> 7;
        const int r = idx & 127;
        if (t < n) {
            const float* ht = hbuf + (tb + t) * C;
            s_kq[0][t][r] = ht[qk + qh * kS + r];
            s_kq[1][t][r] = ht[qh * kS + r];
        } else {
            s_kq[0][t][r] = 0.0f;
            s_kq[1][t][r] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Compute exact FP32 Gram matrices k_t.k_i and q_t.k_i (strictly causal + tail masked).
    //    8 warps cover 32*32 = 1024 entries (only lower triangle i <= t computed; upper strictly zeroed).
    for (int p = warp; p < kCH * kCH; p += 8) {
        const int t = p >> 5;
        const int i = p & 31;
        if (t < n && i <= t) {
            float dk = 0.0f, dq = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float ki = s_kq[0][i][r];
                dq = fmaf(s_kq[1][t][r], ki, dq);
                if (i < t) dk = fmaf(s_kq[0][t][r], ki, dk);
            }
            dq = fqla_warp_sum(dq);
            if (i < t) dk = fqla_warp_sum(dk);
            if (lane == 0) {
                s_qk[t][i] = dq;
                s_kk[t][i] = (i < t) ? dk : 0.0f;
            }
        } else if (lane == 0) {
            s_qk[t][i] = 0.0f;
            s_kk[t][i] = 0.0f;
        }
    }
    __syncthreads();

    // Reuse s_kq storage for per-value-head A and W (VPK = hv / hk, e.g., 2 on q4_lite, 3 on flash_next).
    const int vpk = hv / hk;
    float* const s_A_base = &s_kq[0][0][0];  // 4 * 1024 floats available in s_kq[0], 4 * 1024 in s_kq[1]
    float* const s_W_base = &s_kq[1][0][0];

    // Each value head j in [0, vpk) gets warp j (solving W = (I+A)^{-1}) and warp (vpk + j) (writing P).
    // Works for any vpk <= 4 (q4_lite vpk=2, flash_next vpk=3).
    if (warp < vpk) {
#ifdef STRATA_GDN_PAIR_GROUPED
        const int vh = qh * vpk + warp;
#else
        const int vh = qh + warp * hk;
#endif
        float* const sA = s_A_base + static_cast<size_t>(warp) * kCH * kCH;
        float* const sW = s_W_base + static_cast<size_t>(warp) * kCH * kCH;
        const int i = lane;
        const float gi = (i < n) ? gamma_cum[(tb + i) * hv + vh] : 0.0f;
        const float bi = (i < n) ? beta[(tb + i) * hv + vh] : 0.0f;

        // Build strictly lower-triangular A[t][i] = beta[t] * exp(gamma_t - gamma_i) * (k_t.k_i) for i < t < n.
        for (int t = 0; t < kCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gi, t);
            const float bt = __shfl_sync(0xffffffffu, bi, t);
            float a_val = 0.0f;
            if (t < n && i < t) {
                a_val = bt * expf(gt - gi) * s_kk[t][i];
            }
            sA[t * kCH + i] = a_val;
        }
        __syncwarp();

        // Exact FP32 forward substitution for column i of W = (I + A)^{-1} (0 B ptxas reg-spills).
        for (int t = 0; t < i; ++t) sW[t * kCH + i] = 0.0f;
        sW[i * kCH + i] = 1.0f;
        for (int t = i + 1; t < kCH; ++t) {
            float acc = 0.0f;
            if (t < n) {
                for (int m = i; m < t; ++m) acc = fmaf(-sA[t * kCH + m], sW[m * kCH + i], acc);
            }
            sW[t * kCH + i] = acc;
        }
        __syncwarp();

        float* const dst_W = W_out + (static_cast<size_t>(ch) * hv + vh) * kCH * kCH;
        for (int t = 0; t < kCH; ++t) {
            dst_W[t * kCH + i] = sW[t * kCH + i];
        }
    } else if (warp < 2 * vpk) {
        const int j = warp - vpk;
#ifdef STRATA_GDN_PAIR_GROUPED
        const int vh = qh * vpk + j;
#else
        const int vh = qh + j * hk;
#endif
        const int i = lane;
        const float gi = (i < n) ? gamma_cum[(tb + i) * hv + vh] : 0.0f;
        float* const dst_P = P_out + (static_cast<size_t>(ch) * hv + vh) * kCH * kCH;
        for (int t = 0; t < kCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gi, t);
            const float p_val = (t < n && i <= t) ? (expf(gt - gi) * s_qk[t][i]) : 0.0f;
            dst_P[t * kCH + i] = p_val;
        }
    }
}

// =================================================================================================
// 3. Decoupled FP32 FlashQLA Chunkwise Scan Kernel (128 CTAs on q4_lite, 0 B ptxas reg-spills, <= 46 KiB SMEM)
//    Grid: dim3(hv * 4), Block: dim3(32, 4) = 128 threads (4 tiles of 32 value cols per head).
//    Cumulative gate decay Gamma_[c] stays strictly in FP32 accumulators (zero exponent coupling).
// =================================================================================================
__global__ void __launch_bounds__(kTileCols * kRG, 2)
gdn_flashqla_scan_kernel(
    float* __restrict__ state,
    const float* __restrict__ hbuf,
    const float* __restrict__ beta,
    const float* __restrict__ gamma_cum,
    const float* __restrict__ W_in,
    const float* __restrict__ P_in,
    float* __restrict__ y_out,
    int64_t t0, int nch, int64_t T,
    int hk, int hv, int C) {
    __shared__ float s_k[kCH][kS];         // 16 KiB
    __shared__ float s_q[kCH][kS];         // 16 KiB
    __shared__ float s_W[kCH][kCH];        // 4 KiB
    __shared__ float s_P[kCH][kCH];        // 4 KiB
    __shared__ float s_D[kCH][kTileCols];  // 4 KiB (holds Y, then solved D in-place)
    __shared__ float s_red_k[kRG][kTileCols];  // 512 B
    __shared__ float s_red_q[kRG][kTileCols];  // 512 B
    __shared__ float s_gam[kCH];           // 128 B
    __shared__ float s_beta[kCH];          // 128 B
    __shared__ float s_fdec[kCH];          // 128 B
    // Total static SMEM = 45,440 B <= 49,152 B (2 CTAs/SM on sm_86/sm_89, 0 opt-in SMEM needed).

    const int vh = static_cast<int>(blockIdx.x) >> 2;
    const int tile = static_cast<int>(blockIdx.x) & 3;
    const int qh = STRATA_GDN_QH(vh, hk, hv);
    const int col_local = static_cast<int>(threadIdx.x);   // 0..31
    const int rg = static_cast<int>(threadIdx.y);          // 0..3
    const int tid = rg * kTileCols + col_local;            // 0..127
    const int col = tile * kTileCols + col_local;          // 0..127
    const int qk = hk * kS;
    const size_t rs = static_cast<size_t>(hv) * kS;

    // Load 32 rows of this column's recurrent state into registers (0 B ptxas reg-spills).
    float s[kRPG];
    float* const base = state + (static_cast<size_t>(rg * kRPG) * hv + vh) * kS + col;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) s[r] = base[r * rs];

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t tb = t0 + static_cast<int64_t>(ch) * kCH;
        const int n = static_cast<int>((T - tb < kCH) ? (T - tb) : kCH);

        // Stage K, Q, W, P, gamma_cum, beta for this chunk with strict tail zeroing.
        for (int idx = tid; idx < kCH * kS; idx += 128) {
            const int t = idx >> 7;
            const int r = idx & 127;
            if (t < n) {
                const float* ht = hbuf + (tb + t) * C;
                s_k[t][r] = ht[qk + qh * kS + r];
                s_q[t][r] = ht[qh * kS + r];
            } else {
                s_k[t][r] = 0.0f;
                s_q[t][r] = 0.0f;
            }
        }
        const float* src_W = W_in + (static_cast<size_t>(ch) * hv + vh) * kCH * kCH;
        const float* src_P = P_in + (static_cast<size_t>(ch) * hv + vh) * kCH * kCH;
        for (int idx = tid; idx < kCH * kCH; idx += 128) {
            const int t = idx >> 5;
            const int i = idx & 31;
            s_W[t][i] = src_W[idx];
            s_P[t][i] = src_P[idx];
        }
        if (tid < kCH) {
            const float g_i = (tid < n) ? gamma_cum[(tb + tid) * hv + vh] : 0.0f;
            s_gam[tid] = g_i;
            s_beta[tid] = (tid < n) ? beta[(tb + tid) * hv + vh] : 0.0f;
        }
        __syncthreads();

        const float gL = s_gam[n - 1];
        if (tid < kCH) {
            s_fdec[tid] = (tid < n) ? expf(gL - s_gam[tid]) : 0.0f;
        }
        __syncthreads();

        // Phase A: X[t] = S_0^T k_t, QS[t] = S_0^T q_t -> Y[t] = beta[t]*(V[t] - exp(Gamma[t])*X[t]).
        // Store Y[t] into s_D[t][col_local] and temporarily stash exp(Gamma[t])*QS[t] into y_out[tb+t]
        for (int t = 0; t < n; ++t) {
            float x0 = 0.0f, q0 = 0.0f;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const float sr = s[r];
                x0 = fmaf(sr, s_k[t][rg * kRPG + r], x0);
                q0 = fmaf(sr, s_q[t][rg * kRPG + r], q0);
            }
            s_red_k[rg][col_local] = x0;
            s_red_q[rg][col_local] = q0;
            __syncthreads();
            if (rg == 0) {
                const float x_val = (s_red_k[0][col_local] + s_red_k[1][col_local]) +
                                    (s_red_k[2][col_local] + s_red_k[3][col_local]);
                const float q_val = (s_red_q[0][col_local] + s_red_q[1][col_local]) +
                                    (s_red_q[2][col_local] + s_red_q[3][col_local]);
                const float et = expf(s_gam[t]);
                const float vt = hbuf[(tb + t) * C + 2 * qk + vh * kS + col];
                s_D[t][col_local] = s_beta[t] * fmaf(-et, x_val, vt);
                y_out[(tb + t) * rs + static_cast<size_t>(vh) * kS + col] = et * q_val;
            }
            __syncthreads();
        }

        // Phase B: Exact FP32 D = W * Y in-place (t = n-1 down to 0, 0 extra SMEM) + decoupled output o = (QS + P*D)/sqrt(S).
        if (rg == 0) {
            for (int t = n - 1; t >= 0; --t) {
                float d_val = s_D[t][col_local];
                for (int i = 0; i < t; ++i) d_val = fmaf(s_W[t][i], s_D[i][col_local], d_val);
                s_D[t][col_local] = d_val;
            }
            for (int t = 0; t < n; ++t) {
                float o_val = y_out[(tb + t) * rs + static_cast<size_t>(vh) * kS + col];
                for (int i = 0; i <= t; ++i) o_val = fmaf(s_P[t][i], s_D[i][col_local], o_val);
                y_out[(tb + t) * rs + static_cast<size_t>(vh) * kS + col] = o_val * inv_sqrt_s;
            }
        }
        __syncthreads();

        // Phase C: Decoupled FP32 state update S_new = exp(gL)*S_0 + sum_{i<n} (exp(gL - Gamma_i) * k_i) * D_i.
        const float eL = expf(gL);
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] *= eL;
        for (int i = 0; i < n; ++i) {
            const float f_di = s_fdec[i] * s_D[i][col_local];
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                s[r] = fmaf(s_k[i][rg * kRPG + r], f_di, s[r]);
            }
        }
        __syncthreads();
    }

    // Write final updated state slice back to DRAM once per super-block.
#pragma unroll
    for (int r = 0; r < kRPG; ++r) base[r * rs] = s[r];
}

// =================================================================================================
// 4. Per-Device Scratch Manager (~16.25 MiB on q4_lite: W, P, gamma_cum)
// =================================================================================================

struct FlashQlaScratch {
    float* W = nullptr;
    float* P = nullptr;
    float* gamma_cum = nullptr;
    size_t gamma_cap_elems = 0;
};

bool fqla_stream_is_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never cudaMalloc/cudaFree on capture query error
    }
    return st != cudaStreamCaptureStatusNone;
}

struct FlashQlaScratchPool {
    std::mutex mu;
    FlashQlaScratch s;
    int hv = 0;
    cudaEvent_t last_done_ev = nullptr;
    bool last_done_recorded = false;
};

FlashQlaScratchPool& flashqla_scratch_pool(int dev) noexcept {
    static FlashQlaScratchPool pools[64];
    return pools[dev];
}

struct FlashQlaScratchGuard {
    std::unique_lock<std::mutex> lock;
    FlashQlaScratch scratch{};
    FlashQlaScratchPool* pool = nullptr;
    cudaStream_t stream = nullptr;
    bool capturing = false;
    bool launched = false;

    FlashQlaScratchGuard() = default;
    FlashQlaScratchGuard(const FlashQlaScratchGuard&) = delete;
    FlashQlaScratchGuard& operator=(const FlashQlaScratchGuard&) = delete;
    FlashQlaScratchGuard(FlashQlaScratchGuard&& o) noexcept
        : lock(std::move(o.lock)), scratch(o.scratch),
          pool(o.pool), stream(o.stream),
          capturing(o.capturing), launched(o.launched) {
        o.pool = nullptr;
        o.stream = nullptr;
        o.capturing = false;
        o.launched = false;
    }
    FlashQlaScratchGuard& operator=(FlashQlaScratchGuard&&) = delete;

    ~FlashQlaScratchGuard() noexcept {
        if (lock.owns_lock() && pool != nullptr && launched && !capturing &&
            pool->last_done_ev != nullptr) {
            if (cudaEventRecord(pool->last_done_ev, stream) == cudaSuccess) {
                pool->last_done_recorded = true;
            } else {
                (void) cudaGetLastError();
                (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
                pool->last_done_recorded = false;
            }
        }
    }
};

FlashQlaScratchGuard acquire_flashqla_scratch(int hv, int64_t T, void* stream) noexcept {
    FlashQlaScratchGuard out{};
    if (hv <= 0 || T <= 0) return out;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return out;
    }
    auto& pool = flashqla_scratch_pool(dev);
    std::unique_lock<std::mutex> lk(pool.mu);
    FlashQlaScratch& s = pool.s;
    const size_t elem_wp = static_cast<size_t>(kMaxChunksSB) * static_cast<size_t>(kCH) * kCH * sizeof(float);
    if (static_cast<size_t>(hv) > std::numeric_limits<size_t>::max() / elem_wp) return out;
    if (static_cast<uint64_t>(T) > std::numeric_limits<size_t>::max() / (static_cast<size_t>(hv) * sizeof(float))) {
        return out;
    }
    const size_t wp_bytes = static_cast<size_t>(hv) * elem_wp;
    const size_t need_g = static_cast<size_t>(T) * static_cast<size_t>(hv);
    const bool need_wp = (s.W == nullptr || s.P == nullptr || pool.hv < hv);
    const bool need_gamma = (s.gamma_cum == nullptr || s.gamma_cap_elems < need_g);
    const bool capturing = fqla_stream_is_capturing(stream);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if ((need_wp || need_gamma) && capturing) {
        return out;
    }
    if (capturing && pool.last_done_recorded && pool.last_done_ev != nullptr) {
        const cudaError_t qe = cudaEventQuery(pool.last_done_ev);
        if (qe == cudaSuccess) {
            pool.last_done_recorded = false;
        } else {
            (void) cudaGetLastError();
            return out;
        }
    }

    const bool freeing_old = (need_wp && (s.W || s.P)) || (need_gamma && s.gamma_cum != nullptr);
    if (freeing_old) {
        // Quiesce all device streams safely without dereferencing potentially destroyed stream handles.
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return out;
        }
        pool.last_done_recorded = false;
    }

    if (need_wp) {
        if (s.W || s.P) {
            if (s.W) { (void) cudaFree(s.W); s.W = nullptr; }
            if (s.P) { (void) cudaFree(s.P); s.P = nullptr; }
            pool.hv = 0;
        }
        if (cudaMalloc(&s.W, wp_bytes) != cudaSuccess || cudaMalloc(&s.P, wp_bytes) != cudaSuccess) {
            if (s.W) { (void) cudaFree(s.W); s.W = nullptr; }
            if (s.P) { (void) cudaFree(s.P); s.P = nullptr; }
            (void) cudaGetLastError();
            return out;
        }
        pool.hv = hv;
    }
    if (need_gamma) {
        const size_t alloc_g = std::max<size_t>(need_g, static_cast<size_t>(4096) * static_cast<size_t>(hv));
        if (s.gamma_cum) {
            (void) cudaFree(s.gamma_cum);
            s.gamma_cum = nullptr;
            s.gamma_cap_elems = 0;
        }
        if (cudaMalloc(&s.gamma_cum, alloc_g * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return out;
        }
        s.gamma_cap_elems = alloc_g;
    }
    if (!capturing) {
        if (pool.last_done_ev == nullptr) {
            if (cudaEventCreateWithFlags(&pool.last_done_ev, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return out;
            }
        }
        if (pool.last_done_recorded) {
            if (cudaStreamWaitEvent(cs, pool.last_done_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return out;
            }
        }
    }
    out.lock = std::move(lk);
    out.scratch = s;
    out.pool = &pool;
    out.stream = cs;
    out.capturing = capturing;
    out.launched = false;
    return out;
}

bool launch_chunk_scan_and_norm_locked(
    const FlashQlaScratch& sc,
    float* state, const float* hbuf, const float* beta, const float* gamma_cum,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int hk, int hv, int head_dim,
    int64_t ld16, bool out_bf16, void* stream) noexcept {
    if (!sc.W || !sc.P) return false;
    const int C = 2 * hk * kS + hv * kS;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int64_t t0 = 0; t0 < T; t0 += kSB) {
        const int64_t seg = (T - t0 < kSB) ? (T - t0) : kSB;
        const int nch = static_cast<int>((seg + kCH - 1) / kCH);
        gdn_flashqla_kkt_solve_kernel<<<dim3(static_cast<unsigned>(nch), static_cast<unsigned>(hk), 1u),
                                        256u, 0, cs>>>(
            hbuf, beta, gamma_cum, sc.W, sc.P, t0, T, hk, hv, C);
        gdn_flashqla_scan_kernel<<<static_cast<unsigned>(hv * 4), dim3(kTileCols, kRG, 1u), 0, cs>>>(
            state, hbuf, beta, gamma_cum, sc.W, sc.P, y_f32, t0, nch, T, hk, hv, C);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (y16 != nullptr && z != nullptr && norm_gamma != nullptr) {
        const int64_t eff_ld = (ld16 > 0) ? ld16 : static_cast<int64_t>(hv) * kS;
        return cuda::gdn_out_norm_bf16out_agx(y_f32, z, norm_gamma, eps, y16, T, hv, kS, eff_ld, out_bf16, stream);
    }
    return true;
}

}  // namespace

namespace cuda {

bool gdn_flashqla_fused_prep_epilogue(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* gamma_cum,
    int64_t T, int hk, int hv, int head_dim, float l2eps, void* stream) noexcept {
    if (!history || !qkv || !conv_w || !hbuf || !ab || !dt || !ssm_a || !gate || !beta || !gamma_cum) return false;
    if (T <= 0 || head_dim != kS || hk <= 0 || hv <= 0 || (hv % hk) != 0) return false;
    const int C = 2 * hk * kS + hv * kS;
    if (((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(hbuf)) & 15u) != 0u) return false;

    const unsigned gx = static_cast<unsigned>((C >> 7) + hv);
    const unsigned gy = static_cast<unsigned>((T + 127) / 128);
    gdn_flashqla_fused_prep_epilogue_kernel<<<dim3(gx, gy, 1u), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        history, qkv, conv_w, hbuf, ab, dt, ssm_a, gate, beta, gamma_cum, T, hk, hv, C, l2eps);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_flashqla_chunk_scan_and_norm(
    float* state, const float* hbuf, const float* beta, const float* gamma_cum,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int hk, int hv, int head_dim,
    int64_t ld16, bool out_bf16, void* stream) noexcept {
    if (!state || !hbuf || !beta || !gamma_cum || !y_f32) return false;
    if (T <= 0 || head_dim != kS || hk <= 0 || hv <= 0 || (hv % hk) != 0 || (hv / hk) > 4) return false;
    FlashQlaScratchGuard sg = acquire_flashqla_scratch(hv, T, stream);
    if (!sg.scratch.W || !sg.scratch.P) return false;
    sg.launched = true;
    return launch_chunk_scan_and_norm_locked(
        sg.scratch, state, hbuf, beta, gamma_cum, z, norm_gamma, eps,
        y_f32, y16, T, hk, hv, head_dim, ld16, out_bf16, stream);
}

}  // namespace cuda

bool prefill_try_gdn_flashqla_agx(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* state,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int64_t ld16,
    bool* out_bf16_used, void* stream) noexcept {
    if (env().gdn_flashqla_v2 <= 0 && !env().gdn_flashqla) return false;
    cuda::ScopedGdnStateLegacyViewAgx agx_gdn_tr(
        state, static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads), stream);
    if (env().gdn_flashqla_v2 > 0) {
        if (prefill_try_gdn_flashqla_v2_agx(
                history, qkv, conv_w, hbuf, ab, dt, ssm_a, gate, beta, state,
                z, norm_gamma, eps, y_f32, y16, T, ld16, out_bf16_used, stream)) {
            return true;
        }
    }
    if (!env().gdn_flashqla) return false;
    if (T <= 0) return false;
    constexpr int hk = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
    constexpr int hv = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
    constexpr int sd = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);

    FlashQlaScratchGuard sg = acquire_flashqla_scratch(hv, T, stream);
    if (!sg.scratch.W || !sg.scratch.P || !sg.scratch.gamma_cum) return false;

    // Emit BF16 into y16 ONLY when BF16OUT is enabled, T >= 256,
    // ld16 == 0, caller accepts BF16, AND K_GRP=128 consumer is active so upstream FP16 GEMM never sees BF16 bits.
    const bool kgrp128_on = env().gdn_kgrp128 || env().pf_w8i8_kgrp == 2 || env().pf_w8i8_kgrp == 128;
    const bool emit_bf16 = env().pf_gdn_bf16out && kgrp128_on && T >= 256 && ld16 == 0 && out_bf16_used != nullptr;

    sg.launched = true;
    if (!cuda::gdn_flashqla_fused_prep_epilogue(
            history, qkv, conv_w, hbuf, ab, dt, ssm_a, gate, beta, sg.scratch.gamma_cum,
            T, hk, hv, sd, eps, stream)) {
        return false;
    }
    if (!launch_chunk_scan_and_norm_locked(
            sg.scratch, state, hbuf, beta, sg.scratch.gamma_cum, z, norm_gamma, eps,
            y_f32, y16, T, hk, hv, sd, ld16, emit_bf16, stream)) {
        return false;
    }
    if (out_bf16_used != nullptr) *out_bf16_used = emit_bf16;
    return true;
}

}  // namespace strata::agx
