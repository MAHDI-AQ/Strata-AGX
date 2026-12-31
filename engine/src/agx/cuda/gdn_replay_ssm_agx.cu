// src/agx/cuda/gdn_replay_ssm_agx.cu - CUDA-Graph-Capturable ReplaySSM Ring Buffer (L=16) for Gated DeltaNet.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (strict IEEE FP32, 0 B ptxas reg-spills on sm_86/sm_89).
// Implements:
//   1. gdn_replay_ssm_verify_kernel: single-pass S_0 load, early flush (h > 0 && h + 2*T > L), parallel on-chip
//      T x T triangular solve W = (I + A)^{-1}, tentative post-correction u_j ring staging, and fused RMSNorm + Q8_1.
//   2. gdn_replay_ssm_commit_layers_kernel / gdn_replay_ssm_commit_groups_kernel: zero-copy 4-byte GPU ring-pointer
//      update across all GDN layers in ONE launch (0 state DRAM traffic, 0 rollback copy on rejected drafts).
//   3. gdn_replay_ssm_flush_kernel: exact FP32 materialization of committed ring entries into S_0.
//   4. Thread-safe per-(device, gdn_state) sidecar ring pool + thin verify.cpp / session.cpp hooks.

#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/gdn_transposed_zbarrier.hpp"
#include "strata/agx/gdn_state_bf16.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/core/batch_wide_groups.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#define STRATA_Q81_FASTMATH_DIV 0
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::agx {
namespace {

std::atomic<int>& deltalog_split4_cache() noexcept {
    static std::atomic<int> s_state{-1};  // -1=uninit, 0=off, 1=on
    return s_state;
}

bool read_deltalog_split4_env_uncached() noexcept {
    const char* v = std::getenv("STRATA_GDN_DELTALOG_SPLIT4");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

std::atomic<int>& deltalog_ld_cs_cache() noexcept {
    static std::atomic<int> s_state{-1};  // -1=uninit, 0=off, 1=on
    return s_state;
}

bool read_deltalog_ld_cs_env_uncached() noexcept {
    const char* v = std::getenv("STRATA_GDN_DELTALOG_LD_CS");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

bool deltalog_ld_cs_enabled() noexcept {
    int v = deltalog_ld_cs_cache().load(std::memory_order_relaxed);
    if (v < 0) {
        v = read_deltalog_ld_cs_env_uncached() ? 1 : 0;
        deltalog_ld_cs_cache().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

std::atomic<int>& deltalog_fused_batch_cache() noexcept {
    static std::atomic<int> s_state{-1};  // -1=uninit, 0=off, 1=on
    return s_state;
}

bool read_deltalog_fused_batch_env_uncached() noexcept {
    const char* v = std::getenv("STRATA_GDN_DELTALOG_FUSED_BATCH");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

bool deltalog_fused_batch_enabled() noexcept {
    int v = deltalog_fused_batch_cache().load(std::memory_order_relaxed);
    if (v < 0) {
        v = read_deltalog_fused_batch_env_uncached() ? 1 : 0;
        deltalog_fused_batch_cache().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

constexpr int kDeltaLogLargeL2Bytes = 64 << 20;  // 64 MiB (sm_89 72 MiB vs sm_86 6 MiB)

std::atomic<int>& deltalog_fused_min_t_cache() noexcept {
    static std::atomic<int> s_state{-1};
    return s_state;
}

int read_deltalog_fused_min_t_env_uncached() noexcept {
    const char* v = std::getenv("STRATA_GDN_DELTALOG_FUSED_MIN_T");
    if (v == nullptr || v[0] == '\0') return 12;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    return (end != v && val >= 1) ? static_cast<int>(val) : 12;
}

int deltalog_fused_min_t() noexcept {
    int v = deltalog_fused_min_t_cache().load(std::memory_order_relaxed);
    if (v < 0) {
        v = read_deltalog_fused_min_t_env_uncached();
        deltalog_fused_min_t_cache().store(v, std::memory_order_relaxed);
    }
    return v;
}

std::atomic<int>& deltalog_fused_sm86_cache() noexcept {
    static std::atomic<int> s_state{-1};  // -1=uninit, 0=off, 1=on
    return s_state;
}

bool read_deltalog_fused_sm86_env_uncached() noexcept {
    const char* v = std::getenv("STRATA_GDN_DELTALOG_FUSED_SM86");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

bool deltalog_fused_sm86_enabled() noexcept {
    int v = deltalog_fused_sm86_cache().load(std::memory_order_relaxed);
    if (v < 0) {
        v = read_deltalog_fused_sm86_env_uncached() ? 1 : 0;
        deltalog_fused_sm86_cache().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

struct DeltaLogDevInfo {
    int cc;
    int l2_bytes;
};

DeltaLogDevInfo deltalog_cur_device_info() noexcept {
    static std::atomic<int> s_cc[32]{};
    static std::atomic<int> s_l2[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        return {0, 0};
    }
    int cc = s_cc[dev].load(std::memory_order_acquire);
    int l2 = (cc != 0) ? s_l2[dev].load(std::memory_order_relaxed) : 0;
    if (cc == 0) {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        int maj = 0, minr = 0, l2_val = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cc = maj * 10 + minr;
        } else {
            (void) cudaGetLastError();
            cc = -1;
        }
        if (cudaDeviceGetAttribute(&l2_val, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2_val > 0) {
            l2 = l2_val;
        } else {
            (void) cudaGetLastError();
            l2 = -1;
        }
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        s_l2[dev].store(l2, std::memory_order_relaxed);
        s_cc[dev].store(cc, std::memory_order_release);
    }
    return {cc > 0 ? cc : 0, l2 > 0 ? l2 : 0};
}

__device__ __forceinline__ float rssm_ld_cs_f32(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void rssm_st_cs_f32(float* ptr, float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
#else
    *ptr = v;
#endif
}

constexpr int kS = kGdnReplayHeadDim;   // 128
constexpr int kL = kGdnReplayRingL;     // 16
constexpr int kRG = 4;                  // row groups
constexpr int kRPG = kS / kRG;          // 32 rows per thread

static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_replay_ssm_agx requires ssm_state_size == 128");

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_RSSM_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_RSSM_GRID_CONSTANT const
#endif

struct ReplayQ81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float rssm_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void rssm_q8_1_store(ReplayQ81* __restrict__ xq, size_t idx, float xi) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = strata::kernels::q8_1_finite(amax * (1.0f / 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    xq[idx >> 5].qs[idx & 31] = q;
    if ((idx & 31) == 0) xq[idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

// =================================================================================================
// 1. ReplaySSM Verify + Early-Flush + On-Chip T x T Triangular Solve Kernel (0 B ptxas reg-spills, <= 42 KiB SMEM)
// =================================================================================================
// Grid: dim3(h_v, n_groups), Block: dim3(128, 4) = 512 threads (16 warps).
// Static SMEM budget:
//   s_hist_k_or_oq[16][128] = 8192 B (hist_k in Steps 1-3, reused as oq_mat in Steps 4-5)
//   s_win_k[16][128]        = 8192 B
//   s_win_q[16][128]        = 8192 B
//   s_win_u[16][128]        = 8192 B (r_mat in Step 4, solved u_mat in-place in Step 5)
//   s_red_k[4][128]         = 2048 B
//   s_red_q[4][128]         = 2048 B
//   s_A/s_W/s_P/s_Khk/s_Qhk = 5 * 1024 = 5120 B
//   scalars                 = ~320 B
//   Total                   = ~42.3 KiB <= 48 KiB (fits 2 CTAs/SM on sm_86/sm_89, no opt-in SMEM needed).
template <int RING_L, typename RingT, typename GroupsT, bool GROUPED, bool Q8_OUT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_replay_ssm_verify_kernel(
    float* __restrict__ state_single,
    RingT* __restrict__ ring_single,
    STRATA_AGX_RSSM_GRID_CONSTANT GroupsT grp,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y,
    int h_k, int h_v, int T_single, bool self_commit,
    ReplayQ81* __restrict__ xq_out) {
    float* state = state_single;
    RingT* ring_layer = ring_single;
    int T = T_single;
    if constexpr (GROUPED) {
        const int gi = static_cast<int>(blockIdx.y);
        const int f = grp.first[gi];
        state = grp.state[gi];
        ring_layer = grp.ring[gi];
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        beta += static_cast<size_t>(f) * h_v;
        z += static_cast<size_t>(f) * kS * h_v;
        y += static_cast<size_t>(f) * kS * h_v;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) xq_out += static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
        }
        T = grp.ntok[gi];
    }
    if (T <= 0 || T > RING_L) return;

    __shared__ float s_hist_k_or_oq[RING_L][kS];
    __shared__ float s_win_k[RING_L][kS];
    __shared__ float s_win_q[RING_L][kS];
    __shared__ float s_win_u[RING_L][kS];
    __shared__ float s_red_k[kRG][kS];
    __shared__ float s_red_q[kRG][kS];
    __shared__ float s_A[RING_L][RING_L];
    __shared__ float s_W[RING_L][RING_L];
    __shared__ float s_P[RING_L][RING_L];
    __shared__ float s_Khk[RING_L][RING_L];
    __shared__ float s_Qhk[RING_L][RING_L];
    __shared__ float s_hist_suf[RING_L];
    __shared__ float s_win_g[RING_L];
    __shared__ float s_win_b[RING_L];
    __shared__ float s_win_cum[RING_L];
    __shared__ float s_wsum[kS / 32];
    __shared__ float s_exp_h_end;
    __shared__ int s_eff_h;
    __shared__ int s_do_flush;

    const int head = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);   // 0..127
    const int rg = static_cast<int>(threadIdx.y);    // 0..3
    const int tid = rg * kS + col;                   // 0..511
    const int warp = tid >> 5;                       // 0..15
    const int lane = tid & 31;                       // 0..31
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = kS * h_k;
    const int value_dim = kS * h_v;

    RingT* const ring = ring_layer + head;

    // 1. Read committed ring length and determine early flush (one window early: h > 0 && h + 2*T > RING_L).
    if (tid == 0) {
        int h = ring->head_len;
        if (h < 0) h = 0;
        if (h > RING_L) h = RING_L;
        const int flush_now = (h > 0 && (h + 2 * T > RING_L)) ? 1 : 0;
        s_do_flush = flush_now;
        s_eff_h = h;
        // Precompute suffix decays for existing ring entries [0..h-1] in exact FP32 (in SMEM -> 0 B ptxas reg-spills).
        float cum = 0.0f;
        for (int j = 0; j < h; ++j) {
            cum += ring->gamma[j];
            s_hist_suf[j] = cum;
        }
        const float g_end = (h > 0) ? s_hist_suf[h - 1] : 0.0f;
        s_exp_h_end = (h > 0) ? expf(g_end) : 1.0f;
        for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);

        // Precompute window cumulative log-decays & betas.
        float wcum = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float gt = gate[static_cast<size_t>(t) * h_v + head];
            s_win_g[t] = gt;
            s_win_b[t] = beta[static_cast<size_t>(t) * h_v + head];
            wcum += gt;
            s_win_cum[t] = wcum;
        }
    }
    __syncthreads();

    const int raw_h = s_eff_h;
    const int do_flush = s_do_flush;

    // Stage existing committed ring keys k[0..raw_h-1] and window keys/queries k_win[0..T-1], q_win[0..T-1].
    for (int j = rg; j < raw_h; j += kRG) {
        s_hist_k_or_oq[j][col] = ring->k[j][col];
    }
    for (int t = rg; t < T; t += kRG) {
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        s_win_q[t][col] = ht[qh * kS + col];
        s_win_k[t][col] = ht[qk + qh * kS + col];
    }

    // Single coalesced load of checkpoint S_0 slice into registers (32 rows per thread).
    float s[kRPG];
    float* const base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) {
        s[r] = __ldg(&base[r * row_stride]);
    }
    __syncthreads();

    // 2. Early flush: fold ONLY already-committed ring entries [0..raw_h-1] into S_0 while S_0 is in registers.
    //    Zero extra read of S_0; rejected future drafts can never touch S_0.
    int eff_h = raw_h;
    if (do_flush) {
        const float exp_end = s_exp_h_end;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] *= exp_end;
        for (int j = 0; j < raw_h; ++j) {
            const float suf_u = s_hist_suf[j] * ring->u[j][col];  // Coalesced across col, reused over 32 rows.
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                s[r] = fmaf(s_hist_k_or_oq[j][rg * kRPG + r], suf_u, s[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            base[r * row_stride] = s[r];
        }
        eff_h = 0;
        if (tid == 0) {
            ring->head_len = 0;
            ring->pending_base = 0;
            ring->pending_T = T;
        }
    } else {
        if (tid == 0) {
            ring->pending_base = raw_h;
            ring->pending_T = T;
        }
    }
    __syncthreads();

    // 3. Parallel on-chip Gram matrices (16 warps compute (k_t.k_i, q_t.k_i, k_t.hist_k_j, q_t.hist_k_j)).
    const int n_tt = T * T;
    for (int p = warp; p < n_tt; p += 16) {
        const int t = p / T;
        const int i = p - t * T;
        if (i <= t) {
            float dq = 0.0f, dk = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float ki = s_win_k[i][r];
                dq = fmaf(s_win_q[t][r], ki, dq);
                if (i < t) dk = fmaf(s_win_k[t][r], ki, dk);
            }
            dq = rssm_warp_sum(dq);
            if (i < t) dk = rssm_warp_sum(dk);
            if (lane == 0) {
                const float dec = expf(s_win_cum[t] - s_win_cum[i]);
                s_P[t][i] = dec * dq;
                s_A[t][i] = (i < t) ? (s_win_b[t] * dec * dk) : 0.0f;
            }
        } else if (lane == 0) {
            s_P[t][i] = 0.0f;
            s_A[t][i] = 0.0f;
        }
    }
    if (eff_h > 0) {
        const int n_th = T * eff_h;
        for (int p = warp; p < n_th; p += 16) {
            const int t = p / eff_h;
            const int j = p - t * eff_h;
            float dk = 0.0f, dq = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float hk = s_hist_k_or_oq[j][r];
                dk = fmaf(s_win_k[t][r], hk, dk);
                dq = fmaf(s_win_q[t][r], hk, dq);
            }
            dk = rssm_warp_sum(dk);
            dq = rssm_warp_sum(dq);
            if (lane == 0) {
                const float suf = s_hist_suf[j];
                s_Khk[t][j] = suf * dk;
                s_Qhk[t][j] = suf * dq;
            }
        }
    }
    __syncthreads();

    // On-chip unit lower-triangular inverse W = (I + A)^{-1}:
    // Warp 0 lane i owns column i of W independently (0 syncs inside solve, 0 B ptxas reg-spills).
    if (warp == 0 && lane < T) {
        const int i = lane;
        for (int t = 0; t < i; ++t) s_W[t][i] = 0.0f;
        s_W[i][i] = 1.0f;
        for (int t = i + 1; t < T; ++t) {
            float acc = 0.0f;
            for (int m = i; m < t; ++m) acc = fmaf(-s_A[t][m], s_W[m][i], acc);
            s_W[t][i] = acc;
        }
    }
    __syncthreads();
    // s_hist_k_or_oq is now completely dead as hist_k; reuse it to store oq_mat[t][col] = exp(cum_w[t]) * (S_h^T q_t)[col].

    // 4. Single-pass projections over register-resident S_0 for all t = 0..T-1 + ring history contribution.
    const float exp_h_end = do_flush ? 1.0f : s_exp_h_end;
    for (int t = 0; t < T; ++t) {
        float sk0 = 0.0f, sq0 = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const float sr = s[r];
            sk0 = fmaf(sr, s_win_k[t][rg * kRPG + r], sk0);
            sq0 = fmaf(sr, s_win_q[t][rg * kRPG + r], sq0);
        }
        s_red_k[rg][col] = sk0;
        s_red_q[rg][col] = sq0;
        __syncthreads();
        if (rg == 0) {
            float sk = exp_h_end * ((s_red_k[0][col] + s_red_k[1][col]) + (s_red_k[2][col] + s_red_k[3][col]));
            float sq = exp_h_end * ((s_red_q[0][col] + s_red_q[1][col]) + (s_red_q[2][col] + s_red_q[3][col]));
            for (int j = 0; j < eff_h; ++j) {
                const float uj = ring->u[j][col];
                sk = fmaf(s_Khk[t][j], uj, sk);
                sq = fmaf(s_Qhk[t][j], uj, sq);
            }
            const float ew = expf(s_win_cum[t]);
            const float vt = hbuf[static_cast<size_t>(t) * C + 2 * qk + head * kS + col];
            s_win_u[t][col] = s_win_b[t] * fmaf(-ew, sk, vt);
            s_hist_k_or_oq[t][col] = ew * sq;
        }
        __syncthreads();
    }

    // 5. Solve U = W * R in-place (t = T-1 down to 0), stage tentative ring slots [eff_h, eff_h + T),
    //    and compute fused RMSNorm + sigmoid(z) outputs (+ optional Q8_1 quantization).
    const float gam_col = (rg == 0) ? __ldg(norm_gamma + col) : 0.0f;
    if (rg == 0) {
        for (int t = T - 1; t >= 0; --t) {
            float ut = s_win_u[t][col];
            for (int i = 0; i < t; ++i) ut = fmaf(s_W[t][i], s_win_u[i][col], ut);
            s_win_u[t][col] = ut;
            const int dst = eff_h + t;
            ring->u[dst][col] = ut;
            ring->k[dst][col] = s_win_k[t][col];
            if (col == 0) ring->gamma[dst] = s_win_g[t];
        }
    }
    __syncthreads();

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    for (int t = 0; t < T; ++t) {
        float oc = 0.0f;
        float sq_part = 0.0f;
        if (rg == 0) {
            float o = s_hist_k_or_oq[t][col];
            for (int i = 0; i <= t; ++i) o = fmaf(s_P[t][i], s_win_u[i][col], o);
            oc = o * inv_sqrt_s;
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) s_wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
            const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
            const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
            const float zz = z[y_idx];
            const float yv = oc * scale * gam_col * (1.0f / (1.0f + expf(-zz)));
            y[y_idx] = yv;
            if constexpr (Q8_OUT) {
                if (xq_out != nullptr) rssm_q8_1_store(xq_out, y_idx, yv);
            }
        }
        __syncthreads();
    }

    if (self_commit && tid == 0) {
        ring->head_len = eff_h + T;
    }
}

// =================================================================================================
// 2. Zero-Copy GPU Ring-Pointer Commit Kernels (0 State Reads, 0 State Writes, 0 Rollback Copies)
// =================================================================================================

template <int RING_L, typename RingT>
__global__ void __launch_bounds__(32, 4)
gdn_replay_ssm_commit_layers_kernel(RingT* __restrict__ ring_base,
                                    int h_v, int n_layers,
                                    const int32_t* __restrict__ n_keep_dev) {
    const int layer = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(threadIdx.x);
    if (layer >= n_layers || head >= h_v) return;
    int32_t n_keep = (n_keep_dev != nullptr) ? *n_keep_dev : 0;
    RingT* const ring = ring_base + static_cast<size_t>(layer) * h_v + head;
    const int32_t max_t = ring->pending_T;
    if (n_keep < 0) n_keep = 0;
    if (n_keep > max_t) n_keep = max_t;
    int32_t next_h = ring->pending_base + n_keep;
    if (next_h > RING_L) next_h = RING_L;
    ring->head_len = next_h;
}

template <int RING_L, typename RingT, typename GroupsT>
__global__ void __launch_bounds__(32, 4)
gdn_replay_ssm_commit_groups_kernel(STRATA_AGX_RSSM_GRID_CONSTANT GroupsT grp,
                                    int h_v, int n_layers) {
    const int layer = static_cast<int>(blockIdx.x);
    const int gi = static_cast<int>(blockIdx.y);
    const int head = static_cast<int>(threadIdx.x);
    if (layer >= n_layers || gi >= grp.n || head >= h_v) return;
    const int32_t* keep_ptr = grp.keep[gi];
    int32_t n_keep = (keep_ptr != nullptr) ? *keep_ptr : grp.ntok[gi];
    RingT* const ring = grp.ring[gi] + static_cast<size_t>(layer) * h_v + head;
    const int32_t max_t = ring->pending_T;
    if (n_keep < 0) n_keep = 0;
    if (n_keep > max_t) n_keep = max_t;
    int32_t next_h = ring->pending_base + n_keep;
    if (next_h > RING_L) next_h = RING_L;
    ring->head_len = next_h;
}

// =================================================================================================
// 3. Exact FP32 Ring Flush Kernel (Materializes committed [0..head_len-1] into S_0, resets head_len=0)
// =================================================================================================

template <int RING_L, typename RingT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_replay_ssm_flush_layers_kernel(float* __restrict__ state_base, int64_t state_stride,
                                   RingT* __restrict__ ring_base,
                                   int h_v, int n_layers) {
    const int head = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (head >= h_v || layer >= n_layers) return;

    __shared__ float s_hist_k[RING_L][kS];
    __shared__ float s_hist_suf[RING_L];
    __shared__ float s_exp_end;
    __shared__ int s_h;

    const int col = static_cast<int>(threadIdx.x);
    const int rg = static_cast<int>(threadIdx.y);
    const int tid = rg * kS + col;

    RingT* const ring = ring_base + static_cast<size_t>(layer) * h_v + head;
    if (tid == 0) {
        int h = ring->head_len;
        if (h < 0) h = 0;
        if (h > RING_L) h = RING_L;
        s_h = h;
        if (h > 0) {
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) {
                cum += ring->gamma[j];
                s_hist_suf[j] = cum;
            }
            const float g_end = s_hist_suf[h - 1];
            s_exp_end = expf(g_end);
            for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);
        }
    }
    __syncthreads();
    const int h = s_h;
    if (h <= 0) return;

    for (int j = rg; j < h; j += kRG) {
        s_hist_k[j][col] = ring->k[j][col];
    }
    __syncthreads();

    float* const state = state_base + static_cast<size_t>(layer) * static_cast<size_t>(state_stride);
    float* const base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const float exp_end = s_exp_end;

    float s[kRPG];
#pragma unroll
    for (int r = 0; r < kRPG; ++r) s[r] = base[r * row_stride] * exp_end;
    for (int j = 0; j < h; ++j) {
        const float suf_u = s_hist_suf[j] * ring->u[j][col];
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(s_hist_k[j][rg * kRPG + r], suf_u, s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < kRPG; ++r) base[r * row_stride] = s[r];

    __syncthreads();
    if (tid == 0) {
        ring->head_len = 0;
        ring->pending_base = 0;
        ring->pending_T = 0;
    }
}

template <typename RingT>
__global__ void __launch_bounds__(256, 2)
gdn_replay_ssm_reset_kernel(RingT* __restrict__ ring_base, int total_heads) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= total_heads) return;
    ring_base[idx].head_len = 0;
    ring_base[idx].pending_base = 0;
    ring_base[idx].pending_T = 0;
}

// =================================================================================================
// 3B. DeltaLog Split-4 (M=8, Shared HK<=16, Strict FP32, Race-Free 2-Pass, 0 B ptxas reg-spills)
// =================================================================================================
// Pass 1: Grid = dim3(h_v, 4, G), Block = dim3(32, 4) = 128T (4 warps).
//   - 128 CTAs at C1 (100% 4090 SM fill), 768 CTAs at G=6 (6 full waves).
//   - Static SMEM: ~15.4 KiB (s_hk_oq union 4 KiB + s_win_k 4 KiB + s_win_q 4 KiB + s_win_u 1 KiB
//     + reductions 1 KiB + 8x8 Gram/W/P/Khk/Qhk 1.25 KiB + scalars ~0.15 KiB) -> 6 CTAs/SM.
__device__ __forceinline__ int32_t rssm_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t rssm_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

//   - STRICTLY READ-ONLY on ring->head_len, ring->flush_flag, ring->k, ring->gamma (ZERO cross-CTA races).
//   - Writes strictly disjoint columns [cs*32 .. cs*32+31] of S_0 (on flush via st.global.cs.f32),
//     tentative ring->u[head][eff_h..eff_h+T-1][col], and unnormalized oc -> y[t, head, col] (+0 B VRAM).
// MODE: 0 = single slot, 1 = direct GdnDeltaLogGroupsL8, 2 = IndirectSlotMapDesc[g][buf] + IndirectSlotTableDev
// LD_CS: false = __ldg (default baseline), true = ld.global.cs.f32 streaming S_0 read (STRATA_GDN_DELTALOG_LD_CS=1)
template <int MODE, bool LD_CS>
__global__ void __launch_bounds__(128, 4)
gdn_deltalog_split4_verify_p1_kernel(
    float* __restrict__ state_single,
    GdnDeltaLogLayerL8* __restrict__ ring_single,
    STRATA_AGX_RSSM_GRID_CONSTANT GdnDeltaLogGroupsL8 grp,
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    int gdn_local_idx, uint64_t gdn_floats,
    const float* __restrict__ hbuf_in, int C,
    const float* __restrict__ gate_in, const float* __restrict__ beta_in,
    float* __restrict__ y_in,
    int h_k, int h_v, int T_single) {
    __shared__ union {
        float hist_k[kGdnDeltaLogM][kS];
        float oq[kGdnDeltaLogM][32];
    } s_hk_oq;
    __shared__ float s_win_k[kGdnDeltaLogM][kS];
    __shared__ float s_win_q[kGdnDeltaLogM][kS];
    __shared__ float s_win_u[kGdnDeltaLogM][32];
    __shared__ float s_red_k[kRG][32];
    __shared__ float s_red_q[kRG][32];
    __shared__ float s_A[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_W[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_P[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_Khk[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_Qhk[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_hist_suf[kGdnDeltaLogM];
    __shared__ float s_win_b[kGdnDeltaLogM];
    __shared__ float s_win_cum[kGdnDeltaLogM];
    __shared__ float s_exp_h_end;
    __shared__ float* s_state_ptr;
    __shared__ GdnDeltaLogLayerL8* s_ring_ptr;
    __shared__ const float* s_hbuf_ptr;
    __shared__ float* s_y_ptr;
    __shared__ int s_T;
    __shared__ int s_raw_h;
    __shared__ int s_do_flush;

    const int head = static_cast<int>(blockIdx.x);   // 0..h_v-1
    const int cs = static_cast<int>(blockIdx.y);     // 0..3
    const int lcol = static_cast<int>(threadIdx.x);  // 0..31
    const int rg = static_cast<int>(threadIdx.y);    // 0..3
    const int tid = rg * 32 + lcol;                  // 0..127
    const int warp = rg;                             // 0..3
    const int lane = lcol;                           // 0..31
    const int col = cs * 32 + lcol;                  // 0..127
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = kS * h_k;

    // 1. Thread 0 resolves per-group pointers into SMEM (saves ~14 live pointer regs across s[32]),
    //    reads layer-wide ring metadata (READ-ONLY), and computes tightened flush predicate (h + T > M || flush_flag).
    if (tid == 0) {
        float* st_p = state_single;
        GdnDeltaLogLayerL8* rg_p = ring_single;
        const float* hb_p = hbuf_in;
        const float* gt_p = gate_in;
        const float* bt_p = beta_in;
        float* y_p = y_in;
        int t_val = T_single;
        if constexpr (MODE == 1) {
            const int gi = static_cast<int>(blockIdx.z);
            const int f = grp.first[gi];
            st_p = grp.state[gi];
            rg_p = grp.ring[gi];
            hb_p = hbuf_in + static_cast<size_t>(f) * C;
            gt_p = gate_in + static_cast<size_t>(f) * h_v;
            bt_p = beta_in + static_cast<size_t>(f) * h_v;
            y_p = y_in + static_cast<size_t>(f) * kS * h_v;
            t_val = grp.ntok[gi];
        } else if constexpr (MODE == 2) {
            const int gi = static_cast<int>(blockIdx.z);
            if (gi < rssm_ind_ld_i32(&d_desc->n_runs)) {
                const int b = rssm_ind_ld_i8(d_desc->run_slot, gi);
                const int f = rssm_ind_ld_i8(d_desc->run_first, gi);
                const int nt = rssm_ind_ld_i8(d_desc->run_ntok, gi);
                if (b >= 0 && b < d_tbl->n_slots && nt > 0 && nt <= kGdnDeltaLogM &&
                    d_tbl->gdn_state_base[b] != nullptr && d_tbl->gdn_deltalog_ring[b] != nullptr) {
                    st_p = d_tbl->gdn_state_base[b] + static_cast<size_t>(gdn_local_idx) * static_cast<size_t>(gdn_floats);
                    rg_p = static_cast<GdnDeltaLogLayerL8*>(d_tbl->gdn_deltalog_ring[b]) + static_cast<size_t>(gdn_local_idx);
                    hb_p = hbuf_in + static_cast<size_t>(f) * C;
                    gt_p = gate_in + static_cast<size_t>(f) * h_v;
                    bt_p = beta_in + static_cast<size_t>(f) * h_v;
                    y_p = y_in + static_cast<size_t>(f) * kS * h_v;
                    t_val = nt;
                } else {
                    t_val = 0;
                }
            } else {
                t_val = 0;
            }
        }
        s_state_ptr = st_p;
        s_ring_ptr = rg_p;
        s_hbuf_ptr = hb_p;
        s_y_ptr = y_p;
        s_T = t_val;
        if (t_val > 0 && t_val <= kGdnDeltaLogM) {
            int h = rg_p->head_len;
            if (h < 0) h = 0;
            if (h > kGdnDeltaLogM) h = kGdnDeltaLogM;
            const int flush_now = (h > 0 && ((h + t_val > kGdnDeltaLogM) || (rg_p->flush_flag != 0))) ? 1 : 0;
            s_raw_h = h;
            s_do_flush = flush_now;
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) {
                cum += rg_p->gamma[head][j];
                s_hist_suf[j] = cum;
            }
            const float g_end = (h > 0) ? s_hist_suf[h - 1] : 0.0f;
            s_exp_h_end = (h > 0) ? expf(g_end) : 1.0f;
            for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);

            float wcum = 0.0f;
            for (int t = 0; t < t_val; ++t) {
                const float gt = gt_p[static_cast<size_t>(t) * h_v + head];
                s_win_b[t] = bt_p[static_cast<size_t>(t) * h_v + head];
                wcum += gt;
                s_win_cum[t] = wcum;
            }
        }
    }
    __syncthreads();

    const int T = s_T;
    if (T <= 0 || T > kGdnDeltaLogM) return;

    const int raw_h = s_raw_h;
    const int do_flush = s_do_flush;

    // Stage shared-key committed history k[qh][0..raw_h-1] and window q/k across all 128 threads.
    {
        const GdnDeltaLogLayerL8* const ring_ro = s_ring_ptr;
        const float* const hbuf = s_hbuf_ptr;
        for (int j = 0; j < raw_h; ++j) {
            s_hk_oq.hist_k[j][tid] = ring_ro->k[qh][j][tid];
        }
        for (int t = 0; t < T; ++t) {
            const float* ht = hbuf + static_cast<size_t>(t) * C;
            s_win_q[t][tid] = ht[qh * kS + tid];
            s_win_k[t][tid] = ht[qk + qh * kS + tid];
        }
    }

    // Single coalesced load of checkpoint S_0 slice into registers (32 rows per thread).
    float s[kRPG];
    {
        float* const base = s_state_ptr + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
        const size_t row_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            if constexpr (LD_CS) {
                s[r] = rssm_ld_cs_f32(&base[r * row_stride]);
            } else {
                s[r] = __ldg(&base[r * row_stride]);
            }
        }
    }
    __syncthreads();

    // 2. Early flush: fold ONLY already-committed entries [0..raw_h-1] into register-resident S_0,
    //    streaming write-back via st.global.cs.f32 (STG.E.EF, zero L2 pollution).
    int eff_h = raw_h;
    if (do_flush) {
        const GdnDeltaLogLayerL8* const ring_ro = s_ring_ptr;
        const float exp_end = s_exp_h_end;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] *= exp_end;
        for (int j = 0; j < raw_h; ++j) {
            const float suf_u = s_hist_suf[j] * ring_ro->u[head][j][col];
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                s[r] = fmaf(s_hk_oq.hist_k[j][rg * kRPG + r], suf_u, s[r]);
            }
        }
        float* const base = s_state_ptr + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
        const size_t row_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            rssm_st_cs_f32(&base[r * row_stride], s[r]);
        }
        eff_h = 0;
    }

    // 3. Parallel on-chip Gram matrices across 4 warps.
    const int n_tt = T * T;
    for (int p = warp; p < n_tt; p += 4) {
        const int t = p / T;
        const int i = p - t * T;
        if (i <= t) {
            float dq = 0.0f, dk = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float ki = s_win_k[i][r];
                dq = fmaf(s_win_q[t][r], ki, dq);
                if (i < t) dk = fmaf(s_win_k[t][r], ki, dk);
            }
            dq = rssm_warp_sum(dq);
            if (i < t) dk = rssm_warp_sum(dk);
            if (lane == 0) {
                const float dec = expf(s_win_cum[t] - s_win_cum[i]);
                s_P[t][i] = dec * dq;
                s_A[t][i] = (i < t) ? (s_win_b[t] * dec * dk) : 0.0f;
            }
        } else if (lane == 0) {
            s_P[t][i] = 0.0f;
            s_A[t][i] = 0.0f;
        }
    }
    if (eff_h > 0) {
        const int n_th = T * eff_h;
        for (int p = warp; p < n_th; p += 4) {
            const int t = p / eff_h;
            const int j = p - t * eff_h;
            float dk = 0.0f, dq = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float hk = s_hk_oq.hist_k[j][r];
                dk = fmaf(s_win_k[t][r], hk, dk);
                dq = fmaf(s_win_q[t][r], hk, dq);
            }
            dk = rssm_warp_sum(dk);
            dq = rssm_warp_sum(dq);
            if (lane == 0) {
                const float suf = s_hist_suf[j];
                s_Khk[t][j] = suf * dk;
                s_Qhk[t][j] = suf * dq;
            }
        }
    }
    __syncthreads();

    // Unit lower-triangular inverse W = (I + A)^{-1} on warp 0 (0 syncs inside solve).
    if (warp == 0 && lane < T) {
        const int i = lane;
        for (int t = 0; t < i; ++t) s_W[t][i] = 0.0f;
        s_W[i][i] = 1.0f;
        for (int t = i + 1; t < T; ++t) {
            float acc = 0.0f;
            for (int m = i; m < t; ++m) acc = fmaf(-s_A[t][m], s_W[m][i], acc);
            s_W[t][i] = acc;
        }
    }
    __syncthreads();
    // s_hk_oq.hist_k is now dead; reuse s_hk_oq.oq[0..T-1][0..31].

    // 4. Single-pass projections over register-resident S_0 + ring history for our 32 columns.
    const float exp_h_end = do_flush ? 1.0f : s_exp_h_end;
    for (int t = 0; t < T; ++t) {
        float sk0 = 0.0f, sq0 = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const float sr = s[r];
            sk0 = fmaf(sr, s_win_k[t][rg * kRPG + r], sk0);
            sq0 = fmaf(sr, s_win_q[t][rg * kRPG + r], sq0);
        }
        s_red_k[rg][lcol] = sk0;
        s_red_q[rg][lcol] = sq0;
        __syncthreads();
        if (rg == 0) {
            const GdnDeltaLogLayerL8* const ring_ro = s_ring_ptr;
            float sk = exp_h_end * ((s_red_k[0][lcol] + s_red_k[1][lcol]) + (s_red_k[2][lcol] + s_red_k[3][lcol]));
            float sq = exp_h_end * ((s_red_q[0][lcol] + s_red_q[1][lcol]) + (s_red_q[2][lcol] + s_red_q[3][lcol]));
            for (int j = 0; j < eff_h; ++j) {
                const float uj = ring_ro->u[head][j][col];
                sk = fmaf(s_Khk[t][j], uj, sk);
                sq = fmaf(s_Qhk[t][j], uj, sq);
            }
            const float ew = expf(s_win_cum[t]);
            const float vt = s_hbuf_ptr[static_cast<size_t>(t) * C + 2 * qk + head * kS + col];
            s_win_u[t][lcol] = s_win_b[t] * fmaf(-ew, sk, vt);
            s_hk_oq.oq[t][lcol] = ew * sq;
        }
        __syncthreads();
    }

    // 5. Solve U = W * R in-place, stage disjoint ring->u[head][eff_h+t][col], write unnormalized oc -> y.
    if (rg == 0) {
        GdnDeltaLogLayerL8* const ring_rw = s_ring_ptr;
        float* const y_out = s_y_ptr;
        const int value_dim = kS * h_v;
        for (int t = T - 1; t >= 0; --t) {
            float ut = s_win_u[t][lcol];
            for (int i = 0; i < t; ++i) ut = fmaf(s_W[t][i], s_win_u[i][lcol], ut);
            s_win_u[t][lcol] = ut;
            ring_rw->u[head][eff_h + t][col] = ut;
        }
        const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
        for (int t = 0; t < T; ++t) {
            float o = s_hk_oq.oq[t][lcol];
            for (int i = 0; i <= t; ++i) o = fmaf(s_P[t][i], s_win_u[i][lcol], o);
            const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
            y_out[y_idx] = o * inv_sqrt_s;
        }
    }
}

// Pass 2: Grid = dim3(h_v, G), Block = 128T (4 warps, 16 B SMEM).
//   - Exact full-128 RMSNorm(oc) * norm_gamma * sigmoid(z) -> y (and optional fused Q8_1 -> xq_out).
//   - Strictly head==0 updates shared ring->k[0..h_k-1], per-head ring->gamma[0..h_v-1],
//     synchronized -80.0f flush_flag, and layer-wide metadata (pending_base, pending_T, head_len).
template <int MODE, bool Q8_OUT>
__global__ void __launch_bounds__(128, 4)
gdn_deltalog_split4_verify_p2_kernel(
    GdnDeltaLogLayerL8* __restrict__ ring_single,
    STRATA_AGX_RSSM_GRID_CONSTANT GdnDeltaLogGroupsL8 grp,
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    int gdn_local_idx,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate,
    const float* __restrict__ z, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y,
    int h_k, int h_v, int T_single, bool self_commit,
    ReplayQ81* __restrict__ xq_out) {
    GdnDeltaLogLayerL8* ring = ring_single;
    int T = T_single;
    if constexpr (MODE == 1) {
        const int gi = static_cast<int>(blockIdx.y);
        const int f = grp.first[gi];
        ring = grp.ring[gi];
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        z += static_cast<size_t>(f) * kS * h_v;
        y += static_cast<size_t>(f) * kS * h_v;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) xq_out += static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
        }
        T = grp.ntok[gi];
    } else if constexpr (MODE == 2) {
        const int gi = static_cast<int>(blockIdx.y);
        if (gi >= rssm_ind_ld_i32(&d_desc->n_runs)) return;
        const int b = rssm_ind_ld_i8(d_desc->run_slot, gi);
        const int f = rssm_ind_ld_i8(d_desc->run_first, gi);
        const int nt = rssm_ind_ld_i8(d_desc->run_ntok, gi);
        if (b < 0 || b >= d_tbl->n_slots || nt <= 0 || nt > kGdnDeltaLogM ||
            d_tbl->gdn_state_base[b] == nullptr || d_tbl->gdn_deltalog_ring[b] == nullptr) {
            return;
        }
        ring = static_cast<GdnDeltaLogLayerL8*>(d_tbl->gdn_deltalog_ring[b]) + static_cast<size_t>(gdn_local_idx);
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        z += static_cast<size_t>(f) * kS * h_v;
        y += static_cast<size_t>(f) * kS * h_v;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) xq_out += static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
        }
        T = nt;
    }
    if (T <= 0 || T > kGdnDeltaLogM) return;

    __shared__ float s_wsum[4];
    __shared__ int s_do_flush;
    __shared__ int s_eff_h;

    const int head = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);  // 0..127
    const int value_dim = kS * h_v;
    const float gam_col = __ldg(norm_gamma + col);

    for (int t = 0; t < T; ++t) {
        const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
        const float oc = y[y_idx];
        float sq_part = oc * oc;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((col & 31) == 0) s_wsum[col >> 5] = sq_part;
        __syncthreads();
        const float ss = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
        const float yv = oc * scale * gam_col * (1.0f / (1.0f + expf(-z[y_idx])));
        y[y_idx] = yv;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) rssm_q8_1_store(xq_out, y_idx, yv);
        }
        __syncthreads();
    }

    // Strictly head == 0 performs ALL layer-wide shared-key k, per-head gamma, -80.0f flush_flag, and metadata writes.
    // Broadcast do_flush/eff_h via SMEM + __syncthreads() BEFORE Warp 0 can mutate ring->head_len/flush_flag
    // so Warps 1..3 (col=32..127) NEVER read mutated ring metadata while writing ring->k.
    if (head == 0) {
        if (col == 0) {
            int raw_h = ring->head_len;
            if (raw_h < 0) raw_h = 0;
            if (raw_h > kGdnDeltaLogM) raw_h = kGdnDeltaLogM;
            const int do_flush = (raw_h > 0 && ((raw_h + T > kGdnDeltaLogM) || (ring->flush_flag != 0))) ? 1 : 0;
            s_do_flush = do_flush;
            s_eff_h = do_flush ? 0 : raw_h;
        }
        __syncthreads();
        const int do_flush = s_do_flush;
        const int eff_h = s_eff_h;

        const int qk = kS * h_k;
        for (int t = 0; t < T; ++t) {
            const float* ht = hbuf + static_cast<size_t>(t) * C + qk;
            const int dst = eff_h + t;
            for (int qh = 0; qh < h_k; ++qh) {
                ring->k[qh][dst][col] = ht[qh * kS + col];
            }
        }

        if (col < 32) {
            bool any_underflow = false;
            if (col < h_v) {
                float g_sum = 0.0f;
                for (int j = 0; j < eff_h; ++j) g_sum += ring->gamma[col][j];
                for (int t = 0; t < T; ++t) {
                    const float gt = gate[static_cast<size_t>(t) * h_v + col];
                    ring->gamma[col][eff_h + t] = gt;
                    g_sum += gt;
                }
                any_underflow = (g_sum <= kGdnDeltaLogUnderflowThresh);
            }
            const unsigned umask = __ballot_sync(0xffffffffu, any_underflow);
            if (col == 0) {
                ring->pending_base = eff_h;
                ring->pending_T = T;
                ring->flush_flag = (umask != 0u) ? 1 : 0;
                if (self_commit) {
                    ring->head_len = eff_h + T;
                } else if (do_flush) {
                    ring->head_len = 0;
                }
            }
        }
    }
}

// =================================================================================================
// 3C. DeltaLog 1-CTA Fused Verify + Full-128 RMSNorm/Q8_1 + Post-Verify Ring Metadata Stage (G>=4)
// =================================================================================================
// Opt-in via STRATA_GDN_DELTALOG_FUSED_BATCH=1 (default 0 -> Split-4 unchanged; Split-4 also kept for G<4).
// Kernel 1 (gdn_deltalog_verify_fused_1cta_kernel):
//   - Grid: dim3(h_v, G, 1), Block: dim3(128, 4) = 512T (16 warps), __launch_bounds__(512, 2).
//   - Static SMEM: <= 21,984 B (<= 21.5 KiB -> 2 CTAs/SM natively on both sm_86 and sm_89).
//   - Strictly READ-ONLY on ring metadata/k/gamma (zero cross-CTA WAR races on do_flush==1).
//   - Scopes S_0 register tile s[32] STRICTLY AFTER Step 3 Gram/W-solve and BEFORE Step 5 U-solve/RMSNorm
//     to stay <= 64 GPRs/thread with 0 B local/ptxas stack reg-spills on both sm_86 and sm_89.
//   - Fuses full-128 RMSNorm * norm_gamma * sigmoid(z) (+ optional Q8_1) in-block with bitwise 0-ULP
//     parity against Split-4 p1 + p2 (eliminating the y DRAM round-trip and 4x redundant Gram work).
// Kernel 2 (gdn_deltalog_stage_ring_meta_kernel):
//   - Launched STRICTLY AFTER Kernel 1 on the SAME CUDA stream (grid = dim3(G, 1, 1), block = 128T).
//   - Updates shared ring->k, per-head ring->gamma, -80.0f flush_flag, and layer metadata race-free.
template <int MODE, bool Q8_OUT, bool LD_CS>
__global__ void __launch_bounds__(kS * kRG, 2)
gdn_deltalog_verify_fused_1cta_kernel(
    STRATA_AGX_RSSM_GRID_CONSTANT GdnDeltaLogGroupsL8 grp,
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    int gdn_local_idx, uint64_t gdn_floats,
    const float* __restrict__ hbuf_in, int C,
    const float* __restrict__ gate_in, const float* __restrict__ beta_in,
    const float* __restrict__ z_in, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y_in,
    int h_k, int h_v,
    ReplayQ81* __restrict__ xq_in) {
    __shared__ union {
        float hist_k[kGdnDeltaLogM][kS];
        float oq[kGdnDeltaLogM][kS];
    } s_hk_oq;
    __shared__ float s_win_k[kGdnDeltaLogM][kS];
    __shared__ float s_win_q[kGdnDeltaLogM][kS];
    __shared__ float s_win_u[kGdnDeltaLogM][kS];
    __shared__ float s_red_k[kRG][kS];
    __shared__ float s_red_q[kRG][kS];
    __shared__ float s_A[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_W[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_P[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_Khk[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_Qhk[kGdnDeltaLogM][kGdnDeltaLogM];
    __shared__ float s_hist_suf[kGdnDeltaLogM];
    __shared__ float s_win_b[kGdnDeltaLogM];
    __shared__ float s_win_cum[kGdnDeltaLogM];
    __shared__ float s_wsum[4];
    __shared__ float s_exp_h_end;
    __shared__ float* s_state_ptr;
    __shared__ GdnDeltaLogLayerL8* s_ring_ptr;
    __shared__ const float* s_hbuf_ptr;
    __shared__ const float* s_z_ptr;
    __shared__ float* s_y_ptr;
    __shared__ ReplayQ81* s_xq_ptr;
    __shared__ int s_T;
    __shared__ int s_raw_h;
    __shared__ int s_do_flush;
    __shared__ int s_eff_h;

    const int head = static_cast<int>(blockIdx.x);   // 0..h_v-1
    const int col  = static_cast<int>(threadIdx.x);  // 0..127
    const int rg   = static_cast<int>(threadIdx.y);  // 0..3

    // 1. Thread 0 resolves per-group pointers into SMEM (keeps pointer GPRs out of the s[32] live range),
    //    reads layer-wide ring metadata (READ-ONLY), and computes suffix/window decays in exact FP32.
    if (rg == 0 && col == 0) {
        float* st_p = nullptr;
        GdnDeltaLogLayerL8* rg_p = nullptr;
        const float* hb_p = hbuf_in;
        const float* gt_p = gate_in;
        const float* bt_p = beta_in;
        const float* z_p  = z_in;
        float* y_p = y_in;
        ReplayQ81* xq_p = xq_in;
        int t_val = 0;
        if constexpr (MODE == 1) {
            const int gi = static_cast<int>(blockIdx.y);
            const int f = grp.first[gi];
            st_p = grp.state[gi];
            rg_p = grp.ring[gi];
            hb_p = hbuf_in + static_cast<size_t>(f) * C;
            gt_p = gate_in + static_cast<size_t>(f) * h_v;
            bt_p = beta_in + static_cast<size_t>(f) * h_v;
            z_p  = z_in + static_cast<size_t>(f) * kS * h_v;
            y_p  = y_in + static_cast<size_t>(f) * kS * h_v;
            if constexpr (Q8_OUT) {
                if (xq_p != nullptr) xq_p = xq_in + static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
            }
            t_val = grp.ntok[gi];
        } else if constexpr (MODE == 2) {
            const int gi = static_cast<int>(blockIdx.y);
            if (gi < rssm_ind_ld_i32(&d_desc->n_runs)) {
                const int b  = rssm_ind_ld_i8(d_desc->run_slot, gi);
                const int f  = rssm_ind_ld_i8(d_desc->run_first, gi);
                const int nt = rssm_ind_ld_i8(d_desc->run_ntok, gi);
                if (b >= 0 && b < d_tbl->n_slots && nt > 0 && nt <= kGdnDeltaLogM &&
                    d_tbl->gdn_state_base[b] != nullptr && d_tbl->gdn_deltalog_ring[b] != nullptr) {
                    st_p = d_tbl->gdn_state_base[b] + static_cast<size_t>(gdn_local_idx) * static_cast<size_t>(gdn_floats);
                    rg_p = static_cast<GdnDeltaLogLayerL8*>(d_tbl->gdn_deltalog_ring[b]) + static_cast<size_t>(gdn_local_idx);
                    hb_p = hbuf_in + static_cast<size_t>(f) * C;
                    gt_p = gate_in + static_cast<size_t>(f) * h_v;
                    bt_p = beta_in + static_cast<size_t>(f) * h_v;
                    z_p  = z_in + static_cast<size_t>(f) * kS * h_v;
                    y_p  = y_in + static_cast<size_t>(f) * kS * h_v;
                    if constexpr (Q8_OUT) {
                        if (xq_p != nullptr) xq_p = xq_in + static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
                    }
                    t_val = nt;
                } else {
                    t_val = 0;
                }
            } else {
                t_val = 0;
            }
        }
        s_state_ptr = (t_val > 0 && t_val <= kGdnDeltaLogM && st_p != nullptr)
                          ? (st_p + static_cast<size_t>(head) * kS)
                          : st_p;
        s_ring_ptr  = rg_p;
        s_hbuf_ptr  = hb_p;
        s_z_ptr     = z_p;
        s_y_ptr     = y_p;
        s_xq_ptr    = xq_p;
        s_T         = t_val;
        if (t_val > 0 && t_val <= kGdnDeltaLogM) {
            int h = rg_p->head_len;
            if (h < 0) h = 0;
            if (h > kGdnDeltaLogM) h = kGdnDeltaLogM;
            const int flush_now = (h > 0 && ((h + t_val > kGdnDeltaLogM) || (rg_p->flush_flag != 0))) ? 1 : 0;
            s_raw_h = h;
            s_do_flush = flush_now;
            s_eff_h = flush_now ? 0 : h;
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) {
                cum += rg_p->gamma[head][j];
                s_hist_suf[j] = cum;
            }
            const float g_end = (h > 0) ? s_hist_suf[h - 1] : 0.0f;
            s_exp_h_end = (h > 0) ? expf(g_end) : 1.0f;
            for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);

            float wcum = 0.0f;
            for (int t = 0; t < t_val; ++t) {
                const float gt = gt_p[static_cast<size_t>(t) * h_v + head];
                s_win_b[t] = bt_p[static_cast<size_t>(t) * h_v + head];
                wcum += gt;
                s_win_cum[t] = wcum;
            }
        }
    }
    __syncthreads();

    if (s_T <= 0 || s_T > kGdnDeltaLogM) return;

    // 2. Cooperatively stage committed history k[qh][0..raw_h-1] and window q/k across all 512 threads.
    {
        const int T2 = s_T;
        const int raw_h2 = s_raw_h;
        const int qh = STRATA_GDN_QH(head, h_k, h_v);
        const int qk = kS * h_k;
        const GdnDeltaLogLayerL8* const ring_ro = s_ring_ptr;
        const float* const hbuf = s_hbuf_ptr;
        for (int j = rg; j < raw_h2; j += kRG) {
            s_hk_oq.hist_k[j][col] = ring_ro->k[qh][j][col];
        }
        for (int t = rg; t < T2; t += kRG) {
            const float* ht = hbuf + static_cast<size_t>(t) * C;
            s_win_q[t][col] = ht[qh * kS + col];
            s_win_k[t][col] = ht[qk + qh * kS + col];
        }
    }
    __syncthreads();

    // 3. Parallel on-chip Gram matrices across all 16 warps and W = (I + A)^{-1} solve BEFORE loading S_0
    //    so s[32] never overlaps Gram/expf/solve GPRs (keeps <= 64 GPRs/t & 0 B ptxas reg-spills on sm_86/sm_89).
    {
        const int T3 = s_T;
        const int eff_h3 = s_eff_h;
        const int warp = (rg * kS + col) >> 5;  // 0..15
        const int lane = col & 31;              // 0..31
        const int n_tt = T3 * T3;
        for (int p = warp; p < n_tt; p += 16) {
            const int t = p / T3;
            const int i = p - t * T3;
            if (i <= t) {
                float dq = 0.0f, dk = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r = lane + m * 32;
                    const float ki = s_win_k[i][r];
                    dq = fmaf(s_win_q[t][r], ki, dq);
                    if (i < t) dk = fmaf(s_win_k[t][r], ki, dk);
                }
                dq = rssm_warp_sum(dq);
                if (i < t) dk = rssm_warp_sum(dk);
                if (lane == 0) {
                    const float dec = expf(s_win_cum[t] - s_win_cum[i]);
                    s_P[t][i] = dec * dq;
                    s_A[t][i] = (i < t) ? (s_win_b[t] * dec * dk) : 0.0f;
                }
            } else if (lane == 0) {
                s_P[t][i] = 0.0f;
                s_A[t][i] = 0.0f;
            }
        }
        if (eff_h3 > 0) {
            const int n_th = T3 * eff_h3;
            for (int p = warp; p < n_th; p += 16) {
                const int t = p / eff_h3;
                const int j = p - t * eff_h3;
                float dk = 0.0f, dq = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r = lane + m * 32;
                    const float hk = s_hk_oq.hist_k[j][r];
                    dk = fmaf(s_win_k[t][r], hk, dk);
                    dq = fmaf(s_win_q[t][r], hk, dq);
                }
                dk = rssm_warp_sum(dk);
                dq = rssm_warp_sum(dq);
                if (lane == 0) {
                    const float suf = s_hist_suf[j];
                    s_Khk[t][j] = suf * dk;
                    s_Qhk[t][j] = suf * dq;
                }
            }
        }
    }
    __syncthreads();

    if (rg == 0 && col < s_T) {
        const int T3b = s_T;
        const int i = col;
        for (int t = 0; t < i; ++t) s_W[t][i] = 0.0f;
        s_W[i][i] = 1.0f;
        for (int t = i + 1; t < T3b; ++t) {
            float acc = 0.0f;
            for (int m = i; m < t; ++m) acc = fmaf(-s_A[t][m], s_W[m][i], acc);
            s_W[t][i] = acc;
        }
    }
    __syncthreads();

    // 4. Strictly scoped S_0 load (32 rows/thread), optional early-flush write-back, and pure S_0*k / S_0*q
    //    row-group reductions into s_win_u / s_hk_oq.oq. Defer ring history + expf + hbuf reads to Step 5
    //    after s[32] dies so all template instantiations (including Q8_OUT=true) stay <= 64 GPRs & 0 B stack.
    {
        float s[kRPG];
        {
            const uint32_t row_stride = static_cast<uint32_t>(h_v) * static_cast<uint32_t>(kS);
            const float* const base =
                s_state_ptr + static_cast<size_t>(static_cast<uint32_t>(rg * kRPG) * row_stride + static_cast<uint32_t>(col));
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                if constexpr (LD_CS) {
                    s[r] = rssm_ld_cs_f32(&base[static_cast<size_t>(r) * row_stride]);
                } else {
                    s[r] = __ldg(&base[static_cast<size_t>(r) * row_stride]);
                }
            }
        }

        if (s_do_flush) {
            const GdnDeltaLogLayerL8* const ring_ro = s_ring_ptr;
            const float exp_end = s_exp_h_end;
            const int raw_h4 = s_raw_h;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s[r] *= exp_end;
            for (int j = 0; j < raw_h4; ++j) {
                const float suf_u = s_hist_suf[j] * ring_ro->u[head][j][col];
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    s[r] = fmaf(s_hk_oq.hist_k[j][rg * kRPG + r], suf_u, s[r]);
                }
            }
            const uint32_t row_stride = static_cast<uint32_t>(h_v) * static_cast<uint32_t>(kS);
            float* const base =
                s_state_ptr + static_cast<size_t>(static_cast<uint32_t>(threadIdx.y * kRPG) * row_stride + static_cast<uint32_t>(threadIdx.x));
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                rssm_st_cs_f32(&base[static_cast<size_t>(r) * row_stride], s[r]);
            }
        }

        const int T4 = *static_cast<const volatile int*>(&s_T);
        for (int t = 0; t < T4; ++t) {
            float sk0 = 0.0f;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                sk0 = fmaf(s[r], s_win_k[t][rg * kRPG + r], sk0);
            }
            s_red_k[rg][col] = sk0;
            float sq0 = 0.0f;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                sq0 = fmaf(s[r], s_win_q[t][rg * kRPG + r], sq0);
            }
            s_red_q[rg][col] = sq0;
            __syncthreads();
            // All threads have finished do_flush (last reader of s_hk_oq.hist_k) before t==0 barrier;
            // s_hk_oq.oq[t][col] is now strictly race-free to populate.
            if (rg == 0) {
                s_win_u[t][col] = (s_red_k[0][col] + s_red_k[1][col]) + (s_red_k[2][col] + s_red_k[3][col]);
                s_hk_oq.oq[t][col] = (s_red_q[0][col] + s_red_q[1][col]) + (s_red_q[2][col] + s_red_q[3][col]);
            }
            __syncthreads();
        }
    }

    // 5. s[32] is dead. Finish ring-history projections + exact-FP32 expf/vt, solve U = W * R in-place,
    //    stage disjoint ring->u[head][eff_h+t][col], and fuse full-128 RMSNorm * norm_gamma * sigmoid(z)
    //    -> y (+ optional Q8_1 -> xq_out).
    const int T5 = *static_cast<const volatile int*>(&s_T);
    if (rg == 0) {
        GdnDeltaLogLayerL8* const ring_rw = s_ring_ptr;
        const float* const hbuf = s_hbuf_ptr;
        const int eff_h5 = s_eff_h;
        const float exp_h_end = s_do_flush ? 1.0f : s_exp_h_end;
        const int qk = kS * h_k;
        for (int t = 0; t < T5; ++t) {
            float sk = exp_h_end * s_win_u[t][col];
            float sq = exp_h_end * s_hk_oq.oq[t][col];
            for (int j = 0; j < eff_h5; ++j) {
                const float uj = ring_rw->u[head][j][col];
                sk = fmaf(s_Khk[t][j], uj, sk);
                sq = fmaf(s_Qhk[t][j], uj, sq);
            }
            const float ew = expf(s_win_cum[t]);
            const float vt = hbuf[static_cast<size_t>(t) * C + 2 * qk + head * kS + col];
            s_win_u[t][col] = s_win_b[t] * fmaf(-ew, sk, vt);
            s_hk_oq.oq[t][col] = ew * sq;
        }
        for (int t = T5 - 1; t >= 0; --t) {
            float ut = s_win_u[t][col];
            for (int i = 0; i < t; ++i) ut = fmaf(s_W[t][i], s_win_u[i][col], ut);
            s_win_u[t][col] = ut;
            ring_rw->u[head][eff_h5 + t][col] = ut;
        }
    }
    const int value_dim = kS * h_v;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const float gam_col = (rg == 0) ? __ldg(norm_gamma + col) : 0.0f;
    for (int t = 0; t < T5; ++t) {
        float oc = 0.0f;
        if (rg == 0) {
            float o = s_hk_oq.oq[t][col];
            for (int i = 0; i <= t; ++i) o = fmaf(s_P[t][i], s_win_u[i][col], o);
            oc = o * inv_sqrt_s;
            float sq_part = oc * oc;
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
            if ((col & 31) == 0) s_wsum[col >> 5] = sq_part;
        }
        __syncthreads();
        if (rg == 0) {
            const float ss = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
            const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
            const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
            const float yv = oc * scale * gam_col * (1.0f / (1.0f + expf(-s_z_ptr[y_idx])));
            s_y_ptr[y_idx] = yv;
            if constexpr (Q8_OUT) {
                if (s_xq_ptr != nullptr) rssm_q8_1_store(s_xq_ptr, y_idx, yv);
            }
        }
        __syncthreads();
    }
}

// Kernel 2: Grid = dim3(G, 1, 1), Block = 128T (4 warps).
// MUST launch strictly AFTER gdn_deltalog_verify_fused_1cta_kernel on the SAME CUDA stream
// so no CTA of verify_fused_1cta is still reading committed ring->k / ring->gamma / head_len / flush_flag.
template <int MODE>
__global__ void __launch_bounds__(128, 4)
gdn_deltalog_stage_ring_meta_kernel(
    STRATA_AGX_RSSM_GRID_CONSTANT GdnDeltaLogGroupsL8 grp,
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    int gdn_local_idx,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate,
    int h_k, int h_v, bool self_commit) {
    GdnDeltaLogLayerL8* ring = nullptr;
    int T = 0;
    if constexpr (MODE == 1) {
        const int gi = static_cast<int>(blockIdx.x);
        const int f = grp.first[gi];
        ring = grp.ring[gi];
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        T = grp.ntok[gi];
    } else if constexpr (MODE == 2) {
        const int gi = static_cast<int>(blockIdx.x);
        if (gi >= rssm_ind_ld_i32(&d_desc->n_runs)) return;
        const int b  = rssm_ind_ld_i8(d_desc->run_slot, gi);
        const int f  = rssm_ind_ld_i8(d_desc->run_first, gi);
        const int nt = rssm_ind_ld_i8(d_desc->run_ntok, gi);
        if (b < 0 || b >= d_tbl->n_slots || nt <= 0 || nt > kGdnDeltaLogM ||
            d_tbl->gdn_state_base[b] == nullptr || d_tbl->gdn_deltalog_ring[b] == nullptr) {
            return;
        }
        ring = static_cast<GdnDeltaLogLayerL8*>(d_tbl->gdn_deltalog_ring[b]) + static_cast<size_t>(gdn_local_idx);
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        T = nt;
    }
    if (T <= 0 || T > kGdnDeltaLogM) return;

    __shared__ int s_do_flush;
    __shared__ int s_eff_h;

    const int col = static_cast<int>(threadIdx.x);  // 0..127
    if (col == 0) {
        int raw_h = ring->head_len;
        if (raw_h < 0) raw_h = 0;
        if (raw_h > kGdnDeltaLogM) raw_h = kGdnDeltaLogM;
        const int do_flush = (raw_h > 0 && ((raw_h + T > kGdnDeltaLogM) || (ring->flush_flag != 0))) ? 1 : 0;
        s_do_flush = do_flush;
        s_eff_h = do_flush ? 0 : raw_h;
    }
    __syncthreads();
    const int do_flush = s_do_flush;
    const int eff_h = s_eff_h;

    const int qk = kS * h_k;
    for (int t = 0; t < T; ++t) {
        const float* ht = hbuf + static_cast<size_t>(t) * C + qk;
        const int dst = eff_h + t;
        for (int qh = 0; qh < h_k; ++qh) {
            ring->k[qh][dst][col] = ht[qh * kS + col];
        }
    }

    if (col < 32) {
        bool any_underflow = false;
        if (col < h_v) {
            float g_sum = 0.0f;
            for (int j = 0; j < eff_h; ++j) g_sum += ring->gamma[col][j];
            for (int t = 0; t < T; ++t) {
                const float gt = gate[static_cast<size_t>(t) * h_v + col];
                ring->gamma[col][eff_h + t] = gt;
                g_sum += gt;
            }
            any_underflow = (g_sum <= kGdnDeltaLogUnderflowThresh);
        }
        const unsigned umask = __ballot_sync(0xffffffffu, any_underflow);
        if (col == 0) {
            ring->pending_base = eff_h;
            ring->pending_T = T;
            ring->flush_flag = (umask != 0u) ? 1 : 0;
            if (self_commit) {
                ring->head_len = eff_h + T;
            } else if (do_flush) {
                ring->head_len = 0;
            }
        }
    }
}

__global__ void __launch_bounds__(32, 4)
gdn_deltalog_split4_commit_layers_kernel(GdnDeltaLogLayerL8* __restrict__ ring_base,
                                         int n_layers,
                                         const int32_t* __restrict__ n_keep_dev) {
    const int layer = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (layer >= n_layers) return;
    int32_t n_keep = (n_keep_dev != nullptr) ? *n_keep_dev : 0;
    GdnDeltaLogLayerL8* const ring = ring_base + layer;
    const int32_t max_t = ring->pending_T;
    if (n_keep < 0) n_keep = 0;
    if (n_keep > max_t) n_keep = max_t;
    int32_t next_h = ring->pending_base + n_keep;
    if (next_h > kGdnDeltaLogM) next_h = kGdnDeltaLogM;
    ring->head_len = next_h;
}

__global__ void __launch_bounds__(32, 4)
gdn_deltalog_split4_commit_groups_kernel(STRATA_AGX_RSSM_GRID_CONSTANT GdnDeltaLogGroupsL8 grp,
                                         int n_layers) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int total = n_layers * grp.n;
    if (idx >= total) return;
    const int gi = idx / n_layers;
    const int layer = idx - gi * n_layers;
    const int32_t* keep_ptr = grp.keep[gi];
    int32_t n_keep = (keep_ptr != nullptr) ? *keep_ptr : grp.ntok[gi];
    GdnDeltaLogLayerL8* const ring = grp.ring[gi] + layer;
    const int32_t max_t = ring->pending_T;
    if (n_keep < 0) n_keep = 0;
    if (n_keep > max_t) n_keep = max_t;
    int32_t next_h = ring->pending_base + n_keep;
    if (next_h > kGdnDeltaLogM) next_h = kGdnDeltaLogM;
    ring->head_len = next_h;
}

// Race-free Split-4 flush (Launch 1: strictly READ-ONLY on ring, ld/st.global.cs.f32 streaming on S_0).
__global__ void __launch_bounds__(128, 4)
gdn_deltalog_split4_flush_layers_kernel(float* __restrict__ state_base, int64_t state_stride,
                                        const GdnDeltaLogLayerL8* __restrict__ ring_base,
                                        int h_k, int h_v, int n_layers) {
    const int head = static_cast<int>(blockIdx.x);
    const int cs = static_cast<int>(blockIdx.y);
    const int layer = static_cast<int>(blockIdx.z);
    if (head >= h_v || cs >= 4 || layer >= n_layers) return;

    __shared__ float s_hist_k[kGdnDeltaLogM][kS];
    __shared__ float s_hist_suf[kGdnDeltaLogM];
    __shared__ float s_exp_end;
    __shared__ int s_h;

    const int lcol = static_cast<int>(threadIdx.x);
    const int rg = static_cast<int>(threadIdx.y);
    const int tid = rg * 32 + lcol;
    const int col = cs * 32 + lcol;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);

    const GdnDeltaLogLayerL8* const ring = ring_base + layer;
    if (tid == 0) {
        int h = ring->head_len;
        if (h < 0) h = 0;
        if (h > kGdnDeltaLogM) h = kGdnDeltaLogM;
        s_h = h;
        if (h > 0) {
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) {
                cum += ring->gamma[head][j];
                s_hist_suf[j] = cum;
            }
            const float g_end = s_hist_suf[h - 1];
            s_exp_end = expf(g_end);
            for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);
        }
    }
    __syncthreads();
    const int h = s_h;
    if (h <= 0) return;

    for (int j = 0; j < h; ++j) {
        s_hist_k[j][tid] = ring->k[qh][j][tid];
    }
    __syncthreads();

    float* const state = state_base + static_cast<size_t>(layer) * static_cast<size_t>(state_stride);
    float* const base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const float exp_end = s_exp_end;

    float s[kRPG];
#pragma unroll
    for (int r = 0; r < kRPG; ++r) s[r] = rssm_ld_cs_f32(&base[r * row_stride]) * exp_end;
    for (int j = 0; j < h; ++j) {
        const float suf_u = s_hist_suf[j] * ring->u[head][j][col];
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(s_hist_k[j][rg * kRPG + r], suf_u, s[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < kRPG; ++r) rssm_st_cs_f32(&base[r * row_stride], s[r]);
}

// Race-free Split-4 flush Launch 2 / session reset: clears layer-wide metadata after all heads finish reading.
__global__ void __launch_bounds__(64, 2)
gdn_deltalog_split4_reset_kernel(GdnDeltaLogLayerL8* __restrict__ ring_base, int n_layers) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= n_layers) return;
    ring_base[idx].head_len = 0;
    ring_base[idx].pending_base = 0;
    ring_base[idx].pending_T = 0;
    ring_base[idx].flush_flag = 0;
}

// =================================================================================================
// 4. Thread-Safe Sidecar Ring Pool (keyed by SessionState::gdn_state base pointer, zero struct bloat)
// =================================================================================================

bool rssm_stream_is_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

bool rssm_commit_batch_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_COMMIT_BATCH");
        return !e || e[0] != '0';
    }();
    return enabled;
}

bool rssm_gdn_deferred_enabled() noexcept {
    const char* e = std::getenv("STRATA_GDN_DEFERRED");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

int64_t rssm_max_compiled_gdn_layers() noexcept {
    constexpr auto& g = strata::core::kCompiledGeometry;
    constexpr int64_t n_qsa = (g.qsa_interval > 0) ? (g.n_layers / g.qsa_interval) : 0;
    return std::max<int64_t>(g.n_layers - n_qsa, 1);
}

uint64_t rssm_compiled_state_stride() noexcept {
    constexpr auto& g = strata::core::kCompiledGeometry;
    return static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
               static_cast<uint64_t>(g.ssm_state_size) +
           static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);
}

struct SessionRingEntry {
    static constexpr int kMaxWriteStreams = 4;
    float* state_base = nullptr;
    void* rings = nullptr;        // GdnReplayRingHead* (16), GdnReplayRingHeadL8* (8), or GdnDeltaLogLayerL8* (is_deltalog)
    int64_t gdn_alloc = 0;        // exact bound layer count (0 if pre-allocated without gdn_alloc)
    int64_t gdn_alloc_cap = 0;    // allocated layer capacity (>= gdn_alloc)
    int64_t touched_layers = 0;   // high-water mark of layers touched while gdn_alloc == 0
    int hk = 0;
    int hv = 0;
    int ring_l = kL;              // 8 or 16
    bool is_deltalog = false;
    uint64_t state_stride = 0;
    int device = 0;
    void* write_streams[kMaxWriteStreams] = {};
    int n_write_streams = 0;
    bool touched_default_stream = false;
};

class GdnReplayRingPool {
  public:
    static GdnReplayRingPool& instance() noexcept {
        static GdnReplayRingPool g;
        return g;
    }

    SessionRingEntry* get_or_create(float* state_base, int64_t gdn_alloc, int hk, int hv, int ring_l,
                                    bool is_deltalog, uint64_t state_stride, int device, void* stream,
                                    bool allow_alloc) noexcept {
        if (state_base == nullptr || gdn_alloc <= 0 || hv <= 0 || state_stride == 0) return nullptr;
        if (is_deltalog && (hk <= 0 || hk > kGdnDeltaLogMaxHK || hv > kGdnDeltaLogMaxHV)) return nullptr;
        const int eff_l = is_deltalog ? kGdnDeltaLogM : ((ring_l == kGdnReplayRingL8) ? kGdnReplayRingL8 : kL);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it != by_base_.end()) {
            SessionRingEntry& e = it->second;
            if (e.hv == hv && e.ring_l == eff_l && e.is_deltalog == is_deltalog &&
                (!is_deltalog || e.hk == hk) && e.state_stride == state_stride && e.device == device &&
                gdn_alloc <= e.gdn_alloc_cap && (e.gdn_alloc == 0 || e.gdn_alloc == gdn_alloc)) {
                if (e.gdn_alloc == 0) {
                    e.gdn_alloc = gdn_alloc;
                    strata::agx::indirect_slot_table_bump_epoch_agx();
                }
                add_stream_locked(e, stream);
                return &e;
            }
            if (!allow_alloc) return nullptr;
            strata::agx::indirect_slot_table_bump_epoch_agx();
            free_entry_locked(e);
            by_base_.erase(it);
            strata::agx::indirect_slot_table_bump_epoch_agx();
        }
        if (!allow_alloc) return nullptr;
        void* ptr = alloc_ring_async(gdn_alloc, hv, eff_l, is_deltalog, device, stream);
        if (ptr == nullptr) return nullptr;
        SessionRingEntry e{state_base, ptr, gdn_alloc, gdn_alloc, 0, hk, hv, eff_l, is_deltalog, state_stride, device};
        add_stream_locked(e, stream);
        auto [ins, _] = by_base_.emplace(state_base, e);
        strata::agx::indirect_slot_table_bump_epoch_agx();
        return &ins->second;
    }

    // Pre-allocate ring buffer outside CUDA Graph capture (from session_zero / reset) sized strictly
    // to local stage `gdn_alloc` ({8,7,9,6} on PP4, {16,14} on PP2) to avoid 3.3x-5.0x VRAM over-alloc.
    SessionRingEntry* preallocate_for_session_base(float* state_base, int64_t gdn_alloc, int ring_l,
                                                   bool is_deltalog, void* stream, bool allow_alloc) noexcept {
        if (state_base == nullptr) return nullptr;
        const int eff_l = is_deltalog ? kGdnDeltaLogM : ((ring_l == kGdnReplayRingL8) ? kGdnReplayRingL8 : kL);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it != by_base_.end()) {
            if (gdn_alloc > 0 && it->second.gdn_alloc == 0 && gdn_alloc <= it->second.gdn_alloc_cap) {
                it->second.gdn_alloc = gdn_alloc;
                strata::agx::indirect_slot_table_bump_epoch_agx();
            }
            add_stream_locked(it->second, stream);
            return &it->second;
        }
        if (!allow_alloc) return nullptr;
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, state_base) != cudaSuccess ||
            attr.type != cudaMemoryTypeDevice || attr.device < 0) {
            (void) cudaGetLastError();
            return nullptr;
        }
        const int hk = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
        const int hv = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
        const uint64_t stride = rssm_compiled_state_stride();
        const int64_t cap = (gdn_alloc > 0) ? gdn_alloc : rssm_max_compiled_gdn_layers();
        if (hv <= 0 || hv > 32 || stride == 0 || cap <= 0) return nullptr;
        if (is_deltalog && (hk <= 0 || hk > kGdnDeltaLogMaxHK || (hv % hk) != 0)) return nullptr;
        void* ptr = alloc_ring_async(cap, hv, eff_l, is_deltalog, attr.device, stream);
        if (ptr == nullptr) return nullptr;
        SessionRingEntry e{state_base, ptr, (gdn_alloc > 0) ? gdn_alloc : 0, cap, 0, hk, hv, eff_l, is_deltalog, stride, attr.device};
        add_stream_locked(e, stream);
        auto [ins, _] = by_base_.emplace(state_base, e);
        strata::agx::indirect_slot_table_bump_epoch_agx();
        return &ins->second;
    }

    static void add_stream_locked(SessionRingEntry& e, void* stream) noexcept {
        if (stream == nullptr) {
            e.touched_default_stream = true;
            return;
        }
        for (int i = 0; i < e.n_write_streams; ++i) {
            if (e.write_streams[i] == stream) return;
        }
        if (e.n_write_streams < SessionRingEntry::kMaxWriteStreams) {
            e.write_streams[e.n_write_streams++] = stream;
        } else {
            // Keep the most recent kMaxWriteStreams distinct non-null producer streams.
            for (int i = 1; i < SessionRingEntry::kMaxWriteStreams; ++i) {
                e.write_streams[i - 1] = e.write_streams[i];
            }
            e.write_streams[SessionRingEntry::kMaxWriteStreams - 1] = stream;
        }
    }

    int snapshot_streams(float* state_base, void* out[SessionRingEntry::kMaxWriteStreams],
                         bool& out_default) noexcept {
        out_default = false;
        if (state_base == nullptr) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it == by_base_.end()) return 0;
        const SessionRingEntry& e = it->second;
        out_default = e.touched_default_stream;
        for (int i = 0; i < e.n_write_streams; ++i) out[i] = e.write_streams[i];
        return e.n_write_streams;
    }

    SessionRingEntry* find_by_base(float* state_base) noexcept {
        if (state_base == nullptr) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        return (it != by_base_.end()) ? &it->second : nullptr;
    }

    SessionRingEntry* find_by_base_and_bind(float* state_base, int64_t gdn_alloc, int hv,
                                            void* stream = nullptr, bool record_stream = false) noexcept {
        if (state_base == nullptr) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it == by_base_.end()) return nullptr;
        SessionRingEntry& e = it->second;
        if (e.hv != hv) return nullptr;
        if (gdn_alloc > 0 && e.gdn_alloc == 0 && gdn_alloc <= e.gdn_alloc_cap) {
            e.gdn_alloc = gdn_alloc;
            strata::agx::indirect_slot_table_bump_epoch_agx();
        }
        if (record_stream) add_stream_locked(e, stream);
        return &e;
    }

    // Resolve any layer state pointer `layer_state = state_base + local_layer * state_stride`.
    // Picks the tightest owning base (largest base_a <= ptr_a) so adjacent pre-allocated slots
    // never collide. When not capturing (`allow_alloc`) and `gdn_ordinal == 0`, pre-creates a ring
    // for batched-only slots that bypassed session_zero.
    bool find_or_create_layer_ring(float* layer_state, int64_t gdn_ordinal, uint64_t state_stride,
                                   int hk, int hv, int ring_l, bool is_deltalog, int device, void* stream,
                                   bool allow_alloc, void*& out_ring, int& out_ring_l) noexcept {
        if (layer_state == nullptr || state_stride == 0 || hv <= 0) return false;
        if (is_deltalog && (hk <= 0 || hk > kGdnDeltaLogMaxHK || hv > kGdnDeltaLogMaxHV)) return false;
        const int eff_l = is_deltalog ? kGdnDeltaLogM : ((ring_l == kGdnReplayRingL8) ? kGdnReplayRingL8 : kL);
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t ptr_a = reinterpret_cast<uintptr_t>(layer_state);
        const size_t stride_b = static_cast<size_t>(state_stride) * sizeof(float);

        SessionRingEntry* best = nullptr;
        uintptr_t best_base_a = 0;
        int64_t best_local_l = -1;
        for (auto& kv : by_base_) {
            SessionRingEntry& e = kv.second;
            if (e.device != device || e.hv != hv || e.state_stride != state_stride || e.ring_l != eff_l ||
                e.is_deltalog != is_deltalog || (is_deltalog && e.hk != hk)) continue;
            const uintptr_t base_a = reinterpret_cast<uintptr_t>(e.state_base);
            if (ptr_a < base_a || ((ptr_a - base_a) % stride_b) != 0u) continue;
            const int64_t local_l = static_cast<int64_t>((ptr_a - base_a) / stride_b);
            const bool in_bounds = (e.gdn_alloc > 0)
                                       ? (local_l < e.gdn_alloc)
                                       : (local_l < e.gdn_alloc_cap && (gdn_ordinal < 0 || local_l <= gdn_ordinal));
            if (!in_bounds) continue;
            if (best == nullptr || base_a > best_base_a) {
                best = &e;
                best_base_a = base_a;
                best_local_l = local_l;
            }
        }
        if (best != nullptr) {
            if (best->gdn_alloc == 0 && best_local_l + 1 > best->touched_layers) {
                best->touched_layers = best_local_l + 1;
            }
            add_stream_locked(*best, stream);
            if (best->is_deltalog) {
                out_ring = static_cast<void*>(static_cast<GdnDeltaLogLayerL8*>(best->rings) +
                                              static_cast<size_t>(best_local_l));
                out_ring_l = kGdnDeltaLogM;
                return true;
            }
            const size_t head_off = static_cast<size_t>(best_local_l) * static_cast<size_t>(best->hv);
            out_ring = (best->ring_l == kGdnReplayRingL8)
                           ? static_cast<void*>(static_cast<GdnReplayRingHeadL8*>(best->rings) + head_off)
                           : static_cast<void*>(static_cast<GdnReplayRingHead*>(best->rings) + head_off);
            out_ring_l = best->ring_l;
            return true;
        }
        if (allow_alloc && gdn_ordinal == 0) {
            const int64_t cap = rssm_max_compiled_gdn_layers();
            void* ptr = alloc_ring_async(cap, hv, eff_l, is_deltalog, device, stream);
            if (ptr == nullptr) return false;
            SessionRingEntry e{layer_state, ptr, 0, cap, 1, hk, hv, eff_l, is_deltalog, state_stride, device};
            add_stream_locked(e, stream);
            auto [ins, _] = by_base_.emplace(layer_state, e);
            strata::agx::indirect_slot_table_bump_epoch_agx();
            out_ring = ins->second.rings;
            out_ring_l = eff_l;
            return true;
        }
        return false;
    }

    void release(float* state_base) noexcept {
        if (state_base == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it == by_base_.end()) return;
        strata::agx::indirect_slot_table_bump_epoch_agx();
        free_entry_locked(it->second);
        by_base_.erase(it);
        strata::agx::indirect_slot_table_bump_epoch_agx();
    }

  private:
    static void* alloc_ring_async(int64_t n_layers, int hv, int ring_l, bool is_deltalog,
                                  int device, void* stream) noexcept {
        if (n_layers <= 0 || hv <= 0) return nullptr;
        const strata::core::OnDevice on(device);
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        if (is_deltalog) {
            const size_t bytes = static_cast<size_t>(n_layers) * sizeof(GdnDeltaLogLayerL8);
            void* ptr = nullptr;
            if (cudaMalloc(&ptr, bytes) != cudaSuccess || ptr == nullptr) {
                (void) cudaGetLastError();
                return nullptr;
            }
            if (cudaMemsetAsync(ptr, 0, bytes, cs) != cudaSuccess) {
                (void) cudaFree(ptr);
                (void) cudaGetLastError();
                return nullptr;
            }
            const int nl = static_cast<int>(n_layers);
            gdn_deltalog_split4_reset_kernel<<<static_cast<unsigned>((nl + 63) / 64), 64u, 0, cs>>>(
                static_cast<GdnDeltaLogLayerL8*>(ptr), nl);
            if (cudaGetLastError() != cudaSuccess) {
                (void) cudaFree(ptr);
                return nullptr;
            }
            return ptr;
        }
        const size_t n_heads = static_cast<size_t>(n_layers) * static_cast<size_t>(hv);
        const size_t elem_sz = (ring_l == kGdnReplayRingL8) ? sizeof(GdnReplayRingHeadL8) : sizeof(GdnReplayRingHead);
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, n_heads * elem_sz) != cudaSuccess || ptr == nullptr) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemsetAsync(ptr, 0, n_heads * elem_sz, cs) != cudaSuccess) {
            (void) cudaFree(ptr);
            (void) cudaGetLastError();
            return nullptr;
        }
        const int total = static_cast<int>(n_heads);
        if (ring_l == kGdnReplayRingL8) {
            gdn_replay_ssm_reset_kernel<GdnReplayRingHeadL8><<<static_cast<unsigned>((total + 255) / 256), 256u, 0, cs>>>(
                static_cast<GdnReplayRingHeadL8*>(ptr), total);
        } else {
            gdn_replay_ssm_reset_kernel<GdnReplayRingHead><<<static_cast<unsigned>((total + 255) / 256), 256u, 0, cs>>>(
                static_cast<GdnReplayRingHead*>(ptr), total);
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void) cudaFree(ptr);
            return nullptr;
        }
        return ptr;
    }

    static void free_entry_locked(SessionRingEntry& e) noexcept {
        if (e.rings != nullptr) {
            const strata::core::OnDevice on(e.device);
            (void) cudaFree(e.rings);
            e.rings = nullptr;
        }
    }

    std::mutex mu_;
    std::unordered_map<float*, SessionRingEntry> by_base_;
};

}  // namespace

namespace cuda {

bool gdn_replay_ssm_verify_single(float* state, GdnReplayRingHead* ring,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v, int T,
                                  bool self_commit, void* xq_out, void* stream) noexcept {
    if (!state || !ring || !hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || T <= 0 || T > kL) return false;
    GdnReplayGroups empty_grp{};
    const dim3 grid(static_cast<unsigned>(h_v), 1u, 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (xq_out != nullptr) {
        gdn_replay_ssm_verify_kernel<kL, GdnReplayRingHead, GdnReplayGroups, false, true><<<grid, block, 0, s>>>(
            state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_replay_ssm_verify_kernel<kL, GdnReplayRingHead, GdnReplayGroups, false, false><<<grid, block, 0, s>>>(
            state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_verify_groups(const GdnReplayGroups& grp,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v,
                                  bool self_commit, void* xq_out, void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax) return false;
    if (!hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.state[i] || !grp.ring[i] || grp.ntok[i] <= 0 || grp.ntok[i] > kL) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.state[i] == grp.state[prev] || grp.ring[i] == grp.ring[prev]) return false;
        }
    }
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(grp.n), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (xq_out != nullptr) {
        gdn_replay_ssm_verify_kernel<kL, GdnReplayRingHead, GdnReplayGroups, true, true><<<grid, block, 0, s>>>(
            nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_replay_ssm_verify_kernel<kL, GdnReplayRingHead, GdnReplayGroups, true, false><<<grid, block, 0, s>>>(
            nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_commit_layers(GdnReplayRingHead* ring_base, int h_v, int n_layers,
                                  const int32_t* n_keep_dev, void* stream) noexcept {
    if (!ring_base || h_v <= 0 || h_v > 32 || n_layers <= 0 || !n_keep_dev) return false;
    gdn_replay_ssm_commit_layers_kernel<kL, GdnReplayRingHead><<<static_cast<unsigned>(n_layers), 32u, 0,
                                          static_cast<cudaStream_t>(stream)>>>(
        ring_base, h_v, n_layers, n_keep_dev);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_commit_groups(const GdnReplayGroups& grp, int h_v, int n_layers,
                                  void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax || h_v <= 0 || h_v > 32 || n_layers <= 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.ring[i] || !grp.keep[i]) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.ring[i] == grp.ring[prev] || (grp.state[i] != nullptr && grp.state[i] == grp.state[prev])) {
                return false;
            }
        }
    }
    const dim3 grid(static_cast<unsigned>(n_layers), static_cast<unsigned>(grp.n), 1u);
    gdn_replay_ssm_commit_groups_kernel<kL, GdnReplayRingHead, GdnReplayGroups><<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        grp, h_v, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_flush_layer(float* state, GdnReplayRingHead* ring, int h_v, void* stream) noexcept {
    return gdn_replay_ssm_flush_layers(state, 0, ring, h_v, 1, stream);
}

bool gdn_replay_ssm_flush_layers(float* state_base, int64_t state_stride,
                                 GdnReplayRingHead* ring_base, int h_v, int n_layers,
                                 void* stream) noexcept {
    if (!state_base || !ring_base || h_v <= 0 || n_layers <= 0) return false;
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), 1u);
    const dim3 block(kS, kRG, 1u);
    gdn_replay_ssm_flush_layers_kernel<kL, GdnReplayRingHead><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base, state_stride, ring_base, h_v, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_verify_single_l8(float* state, GdnReplayRingHeadL8* ring,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v, int T,
                                     bool self_commit, void* xq_out, void* stream) noexcept {
    if (!state || !ring || !hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || T <= 0 || T > kGdnReplayRingL8) return false;
    GdnReplayGroupsL8 empty_grp{};
    const dim3 grid(static_cast<unsigned>(h_v), 1u, 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (xq_out != nullptr) {
        gdn_replay_ssm_verify_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8, GdnReplayGroupsL8, false, true><<<grid, block, 0, s>>>(
            state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_replay_ssm_verify_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8, GdnReplayGroupsL8, false, false><<<grid, block, 0, s>>>(
            state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_verify_groups_l8(const GdnReplayGroupsL8& grp,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v,
                                     bool self_commit, void* xq_out, void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax) return false;
    if (!hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.state[i] || !grp.ring[i] || grp.ntok[i] <= 0 || grp.ntok[i] > kGdnReplayRingL8) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.state[i] == grp.state[prev] || grp.ring[i] == grp.ring[prev]) return false;
        }
    }
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(grp.n), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (xq_out != nullptr) {
        gdn_replay_ssm_verify_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8, GdnReplayGroupsL8, true, true><<<grid, block, 0, s>>>(
            nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_replay_ssm_verify_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8, GdnReplayGroupsL8, true, false><<<grid, block, 0, s>>>(
            nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_commit_layers_l8(GdnReplayRingHeadL8* ring_base, int h_v, int n_layers,
                                     const int32_t* n_keep_dev, void* stream) noexcept {
    if (!ring_base || h_v <= 0 || h_v > 32 || n_layers <= 0 || !n_keep_dev) return false;
    gdn_replay_ssm_commit_layers_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8><<<static_cast<unsigned>(n_layers), 32u, 0,
                                          static_cast<cudaStream_t>(stream)>>>(
        ring_base, h_v, n_layers, n_keep_dev);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_commit_groups_l8(const GdnReplayGroupsL8& grp, int h_v, int n_layers,
                                     void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax || h_v <= 0 || h_v > 32 || n_layers <= 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.ring[i] || !grp.keep[i]) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.ring[i] == grp.ring[prev] || (grp.state[i] != nullptr && grp.state[i] == grp.state[prev])) {
                return false;
            }
        }
    }
    const dim3 grid(static_cast<unsigned>(n_layers), static_cast<unsigned>(grp.n), 1u);
    gdn_replay_ssm_commit_groups_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8, GdnReplayGroupsL8><<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        grp, h_v, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_flush_layer_l8(float* state, GdnReplayRingHeadL8* ring, int h_v, void* stream) noexcept {
    return gdn_replay_ssm_flush_layers_l8(state, 0, ring, h_v, 1, stream);
}

bool gdn_replay_ssm_flush_layers_l8(float* state_base, int64_t state_stride,
                                    GdnReplayRingHeadL8* ring_base, int h_v, int n_layers,
                                    void* stream) noexcept {
    if (!state_base || !ring_base || h_v <= 0 || n_layers <= 0) return false;
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), 1u);
    const dim3 block(kS, kRG, 1u);
    gdn_replay_ssm_flush_layers_kernel<kGdnReplayRingL8, GdnReplayRingHeadL8><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base, state_stride, ring_base, h_v, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_deltalog_split4_verify_single(float* state, GdnDeltaLogLayerL8* ring,
                                       const float* hbuf, int C,
                                       const float* gate, const float* beta,
                                       const float* z, const float* gamma, float eps,
                                       float* y, int h_k, int h_v, int T,
                                       bool self_commit, void* xq_out, void* stream) noexcept {
    if (!state || !ring || !hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_k > kGdnDeltaLogMaxHK || h_v <= 0 || h_v > kGdnDeltaLogMaxHV ||
        (h_v % h_k) != 0 || T <= 0 || T > kGdnDeltaLogM) {
        return false;
    }
    GdnDeltaLogGroupsL8 empty_grp{};
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned>(h_v), 4u, 1u);
    const dim3 block1(32u, 4u, 1u);
    const DeltaLogDevInfo dev_info = deltalog_cur_device_info();
    const bool use_ld_cs =
        deltalog_ld_cs_enabled() && (dev_info.l2_bytes > 0 && dev_info.l2_bytes < kDeltaLogLargeL2Bytes);
    if (use_ld_cs) {
        static std::atomic<bool> s_log_ldcs{false};
        if (!s_log_ldcs.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] gdn_deltalog: ld.global.cs.f32 streaming S_0 read active\n");
        }
        gdn_deltalog_split4_verify_p1_kernel<0, true><<<grid1, block1, 0, s>>>(
            state, ring, empty_grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, y, h_k, h_v, T);
    } else {
        gdn_deltalog_split4_verify_p1_kernel<0, false><<<grid1, block1, 0, s>>>(
            state, ring, empty_grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, y, h_k, h_v, T);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    const dim3 grid2(static_cast<unsigned>(h_v), 1u, 1u);
    if (xq_out != nullptr) {
        gdn_deltalog_split4_verify_p2_kernel<0, true><<<grid2, 128u, 0, s>>>(
            ring, empty_grp, nullptr, nullptr, 0, hbuf, C, gate, z, gamma, eps, y, h_k, h_v, T, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_deltalog_split4_verify_p2_kernel<0, false><<<grid2, 128u, 0, s>>>(
            ring, empty_grp, nullptr, nullptr, 0, hbuf, C, gate, z, gamma, eps, y, h_k, h_v, T, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_deltalog_split4_verify_groups(const GdnDeltaLogGroupsL8& grp,
                                       const float* hbuf, int C,
                                       const float* gate, const float* beta,
                                       const float* z, const float* gamma, float eps,
                                       float* y, int h_k, int h_v,
                                       bool self_commit, void* xq_out, void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax) return false;
    if (!hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_k > kGdnDeltaLogMaxHK || h_v <= 0 || h_v > kGdnDeltaLogMaxHV || (h_v % h_k) != 0) {
        return false;
    }
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.state[i] || !grp.ring[i] || grp.ntok[i] <= 0 || grp.ntok[i] > kGdnDeltaLogM) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.state[i] == grp.state[prev] || grp.ring[i] == grp.ring[prev]) return false;
        }
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const DeltaLogDevInfo dev_info = deltalog_cur_device_info();
    const bool use_ld_cs = deltalog_ld_cs_enabled();
    if (use_ld_cs) {
        static std::atomic<bool> s_log_ldcs{false};
        if (!s_log_ldcs.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] gdn_deltalog: ld.global.cs.f32 streaming S_0 read active\n");
        }
    }
    if (deltalog_fused_batch_enabled() && grp.n >= 4 &&
        (dev_info.cc >= 89 || deltalog_fused_sm86_enabled())) {
        static std::atomic<bool> s_log_fused{false};
        if (!s_log_fused.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] gdn_deltalog: fused 1-CTA verify + stage_ring_meta active (G>=4, ld_cs=%d)\n",
                         use_ld_cs ? 1 : 0);
        }
        const dim3 grid_v(static_cast<unsigned>(h_v), static_cast<unsigned>(grp.n), 1u);
        const dim3 block_v(kS, kRG, 1u);
        auto* const xq_typed = static_cast<ReplayQ81*>(xq_out);
        if (xq_out != nullptr) {
            if (use_ld_cs) {
                gdn_deltalog_verify_fused_1cta_kernel<1, true, true><<<grid_v, block_v, 0, s>>>(
                    grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, xq_typed);
            } else {
                gdn_deltalog_verify_fused_1cta_kernel<1, true, false><<<grid_v, block_v, 0, s>>>(
                    grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, xq_typed);
            }
        } else {
            if (use_ld_cs) {
                gdn_deltalog_verify_fused_1cta_kernel<1, false, true><<<grid_v, block_v, 0, s>>>(
                    grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr);
            } else {
                gdn_deltalog_verify_fused_1cta_kernel<1, false, false><<<grid_v, block_v, 0, s>>>(
                    grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        // Launch strictly AFTER verify_fused_1cta on the same stream (zero do_flush==1 WAR race).
        const dim3 grid_m(static_cast<unsigned>(grp.n), 1u, 1u);
        gdn_deltalog_stage_ring_meta_kernel<1><<<grid_m, 128u, 0, s>>>(
            grp, nullptr, nullptr, 0, hbuf, C, gate, h_k, h_v, self_commit);
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid1(static_cast<unsigned>(h_v), 4u, static_cast<unsigned>(grp.n));
    const dim3 block1(32u, 4u, 1u);
    if (use_ld_cs) {
        gdn_deltalog_split4_verify_p1_kernel<1, true><<<grid1, block1, 0, s>>>(
            nullptr, nullptr, grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, y, h_k, h_v, 0);
    } else {
        gdn_deltalog_split4_verify_p1_kernel<1, false><<<grid1, block1, 0, s>>>(
            nullptr, nullptr, grp, nullptr, nullptr, 0, 0ull, hbuf, C, gate, beta, y, h_k, h_v, 0);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    const dim3 grid2(static_cast<unsigned>(h_v), static_cast<unsigned>(grp.n), 1u);
    if (xq_out != nullptr) {
        gdn_deltalog_split4_verify_p2_kernel<1, true><<<grid2, 128u, 0, s>>>(
            nullptr, grp, nullptr, nullptr, 0, hbuf, C, gate, z, gamma, eps, y, h_k, h_v, 0, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_deltalog_split4_verify_p2_kernel<1, false><<<grid2, 128u, 0, s>>>(
            nullptr, grp, nullptr, nullptr, 0, hbuf, C, gate, z, gamma, eps, y, h_k, h_v, 0, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_gdn_deltalog_split4_verify_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int gdn_local_idx, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int n_tok, bool self_commit, void* xq_out, void* stream) noexcept {
    if (!d_desc || !d_tbl || !hbuf || !gate || !beta || !z || !gamma || !y || !stream) return false;
    if (gdn_local_idx < 0 || n_tok <= 0 || n_tok > kIndirectMaxT) return false;
    if (h_k <= 0 || h_k > kGdnDeltaLogMaxHK || h_v <= 0 || h_v > kGdnDeltaLogMaxHV || (h_v % h_k) != 0) return false;
    GdnDeltaLogGroupsL8 empty_grp{};
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const DeltaLogDevInfo dev_info = deltalog_cur_device_info();
    const bool use_ld_cs =
        deltalog_ld_cs_enabled() &&
        ((dev_info.l2_bytes > 0 && dev_info.l2_bytes < kDeltaLogLargeL2Bytes) || n_tok > 8);
    if (use_ld_cs) {
        static std::atomic<bool> s_log_ldcs{false};
        if (!s_log_ldcs.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] gdn_deltalog: ld.global.cs.f32 streaming S_0 read active\n");
        }
    }
    const bool fused_on = deltalog_fused_batch_enabled();
    const int fused_min_t = deltalog_fused_min_t();
    const bool fused_sm86 = deltalog_fused_sm86_enabled();
    if (fused_on && n_tok >= fused_min_t && (dev_info.cc >= 89 || fused_sm86)) {
        const int max_runs = std::min(n_tok, strata::kernels::kGdnGroupsMax);
        static std::atomic<bool> s_log_fused{false};
        if (!s_log_fused.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] gdn_deltalog: fused 1-CTA verify + stage_ring_meta active "
                         "(indirect n_tok>=%d, cc=%d, ld_cs=%d)\n",
                         fused_min_t, dev_info.cc, use_ld_cs ? 1 : 0);
        }
        const dim3 grid_v(static_cast<unsigned>(h_v), static_cast<unsigned>(max_runs), 1u);
        const dim3 block_v(kS, kRG, 1u);
        auto* const xq_typed = static_cast<ReplayQ81*>(xq_out);
        if (xq_out != nullptr) {
            if (use_ld_cs) {
                gdn_deltalog_verify_fused_1cta_kernel<2, true, true><<<grid_v, block_v, 0, s>>>(
                    empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats,
                    hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, xq_typed);
            } else {
                gdn_deltalog_verify_fused_1cta_kernel<2, true, false><<<grid_v, block_v, 0, s>>>(
                    empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats,
                    hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, xq_typed);
            }
        } else {
            if (use_ld_cs) {
                gdn_deltalog_verify_fused_1cta_kernel<2, false, true><<<grid_v, block_v, 0, s>>>(
                    empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats,
                    hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr);
            } else {
                gdn_deltalog_verify_fused_1cta_kernel<2, false, false><<<grid_v, block_v, 0, s>>>(
                    empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats,
                    hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        // Launch strictly AFTER verify_fused_1cta on the same stream (zero do_flush==1 WAR race).
        const dim3 grid_m(static_cast<unsigned>(max_runs), 1u, 1u);
        gdn_deltalog_stage_ring_meta_kernel<2><<<grid_m, 128u, 0, s>>>(
            empty_grp, d_desc, d_tbl, gdn_local_idx, hbuf, C, gate, h_k, h_v, self_commit);
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid1(static_cast<unsigned>(h_v), 4u, static_cast<unsigned>(n_tok));
    const dim3 block1(32u, 4u, 1u);
    if (use_ld_cs) {
        gdn_deltalog_split4_verify_p1_kernel<2, true><<<grid1, block1, 0, s>>>(
            nullptr, nullptr, empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats,
            hbuf, C, gate, beta, y, h_k, h_v, 0);
    } else {
        gdn_deltalog_split4_verify_p1_kernel<2, false><<<grid1, block1, 0, s>>>(
            nullptr, nullptr, empty_grp, d_desc, d_tbl, gdn_local_idx, gdn_floats,
            hbuf, C, gate, beta, y, h_k, h_v, 0);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    const dim3 grid2(static_cast<unsigned>(h_v), static_cast<unsigned>(n_tok), 1u);
    if (xq_out != nullptr) {
        gdn_deltalog_split4_verify_p2_kernel<2, true><<<grid2, 128u, 0, s>>>(
            nullptr, empty_grp, d_desc, d_tbl, gdn_local_idx,
            hbuf, C, gate, z, gamma, eps, y, h_k, h_v, 0, self_commit,
            static_cast<ReplayQ81*>(xq_out));
    } else {
        gdn_deltalog_split4_verify_p2_kernel<2, false><<<grid2, 128u, 0, s>>>(
            nullptr, empty_grp, d_desc, d_tbl, gdn_local_idx,
            hbuf, C, gate, z, gamma, eps, y, h_k, h_v, 0, self_commit, nullptr);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_deltalog_split4_commit_layers(GdnDeltaLogLayerL8* ring_base, int n_layers,
                                       const int32_t* n_keep_dev, void* stream) noexcept {
    if (!ring_base || n_layers <= 0 || !n_keep_dev) return false;
    gdn_deltalog_split4_commit_layers_kernel<<<static_cast<unsigned>((n_layers + 31) / 32), 32u, 0,
                                               static_cast<cudaStream_t>(stream)>>>(
        ring_base, n_layers, n_keep_dev);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_deltalog_split4_commit_groups(const GdnDeltaLogGroupsL8& grp, int n_layers,
                                       void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax || n_layers <= 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.ring[i] || !grp.keep[i]) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.ring[i] == grp.ring[prev] || (grp.state[i] != nullptr && grp.state[i] == grp.state[prev])) {
                return false;
            }
        }
    }
    const int total = n_layers * grp.n;
    gdn_deltalog_split4_commit_groups_kernel<<<static_cast<unsigned>((total + 31) / 32), 32u, 0,
                                               static_cast<cudaStream_t>(stream)>>>(grp, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_deltalog_split4_flush_layer(float* state, GdnDeltaLogLayerL8* ring,
                                     int h_k, int h_v, void* stream) noexcept {
    return gdn_deltalog_split4_flush_layers(state, 0, ring, h_k, h_v, 1, stream);
}

bool gdn_deltalog_split4_flush_layers(float* state_base, int64_t state_stride,
                                      GdnDeltaLogLayerL8* ring_base, int h_k, int h_v, int n_layers,
                                      void* stream) noexcept {
    if (!state_base || !ring_base || h_k <= 0 || h_k > kGdnDeltaLogMaxHK ||
        h_v <= 0 || h_v > kGdnDeltaLogMaxHV || (h_v % h_k) != 0 || n_layers <= 0) {
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(h_v), 4u, static_cast<unsigned>(n_layers));
    const dim3 block(32u, 4u, 1u);
    gdn_deltalog_split4_flush_layers_kernel<<<grid, block, 0, cs>>>(
        state_base, state_stride, ring_base, h_k, h_v, n_layers);
    if (cudaGetLastError() != cudaSuccess) return false;
    gdn_deltalog_split4_reset_kernel<<<static_cast<unsigned>((n_layers + 63) / 64), 64u, 0, cs>>>(
        ring_base, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda

// =================================================================================================
// 5. Thin Sidecar Integration Hooks for verify.cpp & session.cpp
// =================================================================================================

bool gdn_deltalog_split4_enabled_agx() noexcept {
    if (gdn_state_transposed_enabled_agx()) return false;
    if (env().gdn_state_bf16 > 0) return false;  // STRICT FP32 GDN state ONLY.
    int v = deltalog_split4_cache().load(std::memory_order_relaxed);
    if (v < 0) {
        v = read_deltalog_split4_env_uncached() ? 1 : 0;
        deltalog_split4_cache().store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void gdn_deltalog_split4_refresh_for_tests_agx() noexcept {
    deltalog_split4_cache().store(read_deltalog_split4_env_uncached() ? 1 : 0, std::memory_order_relaxed);
    deltalog_ld_cs_cache().store(read_deltalog_ld_cs_env_uncached() ? 1 : 0, std::memory_order_relaxed);
    deltalog_fused_batch_cache().store(read_deltalog_fused_batch_env_uncached() ? 1 : 0, std::memory_order_relaxed);
    deltalog_fused_min_t_cache().store(read_deltalog_fused_min_t_env_uncached(), std::memory_order_relaxed);
    deltalog_fused_sm86_cache().store(read_deltalog_fused_sm86_env_uncached() ? 1 : 0, std::memory_order_relaxed);
}

int gdn_replay_ssm_effective_l_agx() noexcept {
    if (gdn_state_transposed_enabled_agx()) return 0;
    if (gdn_deltalog_split4_enabled_agx()) return kGdnDeltaLogM;
    if (!env().gdn_replay_ssm) return 0;
    if (env().gdn_replay_ssm_l == 32) return 32;
    if (env().gdn_replay_ssm_l == 8) return 8;
    return 16;
}

bool gdn_replay_ssm_or_state16_active_agx() noexcept {
    if (gdn_state_transposed_enabled_agx()) return false;
    return gdn_deltalog_split4_enabled_agx() || gdn_replay_ssm_effective_l_agx() > 0 || gdn_state16_or_v2_active_agx();
}

bool gdn_solo_sidecar_allowed_agx(bool always_publish, int max_t, bool single_group_ok) noexcept {
    if (always_publish || !single_group_ok) return false;
    if (gdn_state_transposed_enabled_agx()) return false;
    if (gdn_deltalog_split4_enabled_agx()) {
        return max_t > 0 && max_t <= kGdnDeltaLogM;
    }
    const int ring_l = gdn_replay_ssm_effective_l_agx();
    if (ring_l > 0) {
        return max_t > 0 && max_t <= ring_l;
    }
    return gdn_state16_or_v2_active_agx();
}

bool gdn_batch_gdn_groups_allowed_agx(int S, int n_runs, int max_t) noexcept {
    if (rssm_gdn_deferred_enabled()) return false;
    if (S <= 0 || n_runs <= 0 || n_runs > strata::kernels::kGdnGroupsMax) return false;
    if (gdn_deltalog_split4_enabled_agx() && !gdn_deltalog_group_runs_allowed_agx(n_runs, max_t)) return false;
    const char* bg = std::getenv("STRATA_BATCH_GDN_GROUPS");
    const bool bg_on = (bg != nullptr && bg[0] != '\0') ? (bg[0] != '0') : strata::core::kqp_parallel_active();
    if (!bg_on) return false;
    const char* bw = std::getenv("STRATA_BATCH_WIDE_GROUPS");
    const bool wide = strata::core::batch_wide_groups_env_resolve(
        bw, strata::nv8211_current() || strata::core::kqp_parallel_active());
    return wide ? (n_runs <= strata::kernels::kGdnGroupsMax) : (S <= 8);
}

bool verifier_try_gdn_replay_ssm_verify_single_agx(
    const strata::core::SessionState& ss, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int te, bool self_commit, int tb, void* xq_out,
    int device, void* stream, bool commit_batch_eff, int max_t) noexcept {
    if (gdn_state_transposed_enabled_agx()) return false;
    const bool use_deltalog = gdn_deltalog_split4_enabled_agx();
    if (!use_deltalog && gdn_state16_or_v2_active_agx()) {
        return verifier_try_gdn_state16_v2_verify_single_agx(
            ss, gdn_ordinal, gdn_floats, hbuf, C, gate, beta, z, gamma, eps, y,
            h_k, h_v, te, self_commit, tb, xq_out, device, stream, commit_batch_eff);
    }
    const int ring_l = gdn_replay_ssm_effective_l_agx();
    if (ring_l <= 0) return false;
    if (h_v <= 0 || h_v > 32 || !rssm_commit_batch_enabled() || !commit_batch_eff) return false;
    if (use_deltalog && (h_k <= 0 || h_k > kGdnDeltaLogMaxHK || (h_v % h_k) != 0)) return false;
    if (tb != 0 || te <= 0 || te > ring_l || (max_t > 0 && max_t > ring_l) ||
        ss.gdn_state == nullptr || ss.gdn_alloc <= 0) {
        if (ss.gdn_state != nullptr) {
            session_flush_gdn_replay_ssm_layer_agx(ss.gdn_state, gdn_ordinal - ss.gdn_ord0, stream);
        }
        return false;
    }
    const int64_t local_l = gdn_ordinal - ss.gdn_ord0;
    if (local_l < 0 || local_l >= ss.gdn_alloc) return false;
    if (ss.gdn_defer != nullptr) return false;
    const bool capturing = rssm_stream_is_capturing(stream);
    SessionRingEntry* entry = GdnReplayRingPool::instance().get_or_create(
        ss.gdn_state, ss.gdn_alloc, h_k, h_v, ring_l, use_deltalog, gdn_floats, device, stream, /*allow_alloc=*/!capturing);
    if (entry == nullptr) return false;
    float* state = ss.gdn_state + static_cast<size_t>(local_l) * static_cast<size_t>(gdn_floats);
    if (entry->is_deltalog) {
        return cuda::gdn_deltalog_split4_verify_single(
            state, static_cast<GdnDeltaLogLayerL8*>(entry->rings) + static_cast<size_t>(local_l),
            hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, te, self_commit, xq_out, stream);
    }
    const size_t head_off = static_cast<size_t>(local_l) * static_cast<size_t>(h_v);
    if (entry->ring_l == kGdnReplayRingL8) {
        return cuda::gdn_replay_ssm_verify_single_l8(
            state, static_cast<GdnReplayRingHeadL8*>(entry->rings) + head_off,
            hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, te, self_commit, xq_out, stream);
    }
    return cuda::gdn_replay_ssm_verify_single(
        state, static_cast<GdnReplayRingHead*>(entry->rings) + head_off,
        hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, te, self_commit, xq_out, stream);
}

bool verifier_try_gdn_replay_ssm_verify_groups_agx(
    const strata::kernels::GdnGroups& gg, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, bool keep_rows, int tb, void* xq_out,
    int device, void* stream, bool any_gdn_defer, int max_t) noexcept {
    if (gdn_state_transposed_enabled_agx()) return false;
    const bool use_deltalog = gdn_deltalog_split4_enabled_agx();
    if (!use_deltalog && gdn_state16_or_v2_active_agx()) {
        return verifier_try_gdn_state16_v2_verify_groups_agx(
            gg, gdn_ordinal, gdn_floats, hbuf, C, gate, beta, z, gamma, eps, y,
            h_k, h_v, keep_rows, tb, xq_out, device, stream, any_gdn_defer);
    }
    const int ring_l = gdn_replay_ssm_effective_l_agx();
    if (ring_l <= 0) return false;
    if (any_gdn_defer || rssm_gdn_deferred_enabled()) return false;
    if (h_v <= 0 || h_v > 32 || tb != 0 || gg.n <= 0 || gg.n > strata::kernels::kGdnGroupsMax) return false;
    if (use_deltalog && !gdn_deltalog_group_runs_allowed_agx(gg.n, max_t)) return false;
    if (use_deltalog && (h_k <= 0 || h_k > kGdnDeltaLogMaxHK || (h_v % h_k) != 0)) return false;
    for (int i = 0; i < gg.n; ++i) {
        if (gg.state[i] == nullptr || gg.ntok[i] <= 0 || gg.ntok[i] > ring_l) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (gg.state[i] == gg.state[prev]) return false;  // duplicate slot in batch -> avoid GPU data race
        }
    }
    const bool capturing = rssm_stream_is_capturing(stream);
    if (use_deltalog) {
        GdnDeltaLogGroupsL8 rg{};
        rg.n = gg.n;
        for (int i = 0; i < gg.n; ++i) {
            void* rptr = nullptr;
            int rl = 0;
            if (!GdnReplayRingPool::instance().find_or_create_layer_ring(
                    gg.state[i], gdn_ordinal, gdn_floats, h_k, h_v, kGdnDeltaLogM, /*is_deltalog=*/true,
                    device, stream, /*allow_alloc=*/!capturing, rptr, rl) ||
                rl != kGdnDeltaLogM) {
                return false;
            }
            auto* rdl = static_cast<GdnDeltaLogLayerL8*>(rptr);
            for (int prev = 0; prev < i; ++prev) {
                if (rg.ring[prev] == rdl) return false;
            }
            rg.state[i] = gg.state[i];
            rg.ring[i] = rdl;
            rg.keep[i] = gg.keep[i];
            rg.first[i] = gg.first[i];
            rg.ntok[i] = gg.ntok[i];
        }
        return cuda::gdn_deltalog_split4_verify_groups(
            rg, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, keep_rows, xq_out, stream);
    }
    if (ring_l == kGdnReplayRingL8) {
        GdnReplayGroupsL8 rg{};
        rg.n = gg.n;
        for (int i = 0; i < gg.n; ++i) {
            void* rptr = nullptr;
            int rl = 0;
            if (!GdnReplayRingPool::instance().find_or_create_layer_ring(
                    gg.state[i], gdn_ordinal, gdn_floats, h_k, h_v, ring_l, /*is_deltalog=*/false,
                    device, stream, /*allow_alloc=*/!capturing, rptr, rl) ||
                rl != kGdnReplayRingL8) {
                return false;
            }
            auto* r8 = static_cast<GdnReplayRingHeadL8*>(rptr);
            for (int prev = 0; prev < i; ++prev) {
                if (rg.ring[prev] == r8) return false;
            }
            rg.state[i] = gg.state[i];
            rg.ring[i] = r8;
            rg.keep[i] = gg.keep[i];
            rg.first[i] = gg.first[i];
            rg.ntok[i] = gg.ntok[i];
        }
        return cuda::gdn_replay_ssm_verify_groups_l8(
            rg, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, keep_rows, xq_out, stream);
    }
    GdnReplayGroups rg{};
    rg.n = gg.n;
    for (int i = 0; i < gg.n; ++i) {
        void* rptr = nullptr;
        int rl = 0;
        if (!GdnReplayRingPool::instance().find_or_create_layer_ring(
                gg.state[i], gdn_ordinal, gdn_floats, h_k, h_v, ring_l, /*is_deltalog=*/false,
                device, stream, /*allow_alloc=*/!capturing, rptr, rl) ||
            rl != kL) {
            return false;
        }
        auto* r16 = static_cast<GdnReplayRingHead*>(rptr);
        for (int prev = 0; prev < i; ++prev) {
            if (rg.ring[prev] == r16) return false;
        }
        rg.state[i] = gg.state[i];
        rg.ring[i] = r16;
        rg.keep[i] = gg.keep[i];
        rg.first[i] = gg.first[i];
        rg.ntok[i] = gg.ntok[i];
    }
    return cuda::gdn_replay_ssm_verify_groups(
        rg, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, keep_rows, xq_out, stream);
}

bool verifier_try_gdn_replay_ssm_commit_layers_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, uint64_t gdn_floats,
    uint64_t conv_off, const float* qkv_base, int64_t qkv_stride, int C,
    int h_v, int n_gdn, const int32_t* n_keep_dev, void* stream,
    int max_t, int h_k) noexcept {
    if (gdn_state_transposed_enabled_agx()) return false;
    const bool use_deltalog = gdn_deltalog_split4_enabled_agx();
    if (!use_deltalog && gdn_state16_or_v2_active_agx()) {
        return verifier_try_gdn_state16_v2_commit_layers_agx(
            ss, gdn_ord_start, gdn_floats, conv_off, qkv_base, qkv_stride, C, h_v, n_gdn, n_keep_dev, stream);
    }
    const int ring_l = gdn_replay_ssm_effective_l_agx();
    if (ring_l <= 0 || !rssm_commit_batch_enabled() || ss.gdn_state == nullptr || ss.gdn_defer != nullptr ||
        n_gdn <= 0 || h_v <= 0 || h_v > 32) {
        return false;
    }
    if (max_t > 0 && max_t > ring_l) return false;
    if (use_deltalog && h_k > 0 && (h_k > kGdnDeltaLogMaxHK || (h_v % h_k) != 0)) return false;
    SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base_and_bind(
        ss.gdn_state, ss.gdn_alloc, h_v, stream, /*record_stream=*/true);
    if (entry == nullptr || entry->is_deltalog != use_deltalog) return false;
    if (use_deltalog && h_k > 0 && entry->hk != h_k) return false;
    const int64_t local0 = gdn_ord_start - ss.gdn_ord0;
    const int64_t bound_alloc = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->gdn_alloc_cap;
    if (local0 < 0 || local0 + n_gdn > bound_alloc) return false;

    // Update 4-tap conv histories per layer (only 96 KiB/layer; recurrent S_0 is NEVER touched).
    for (int i = 0; i < n_gdn; ++i) {
        float* conv = ss.gdn_state + static_cast<size_t>(local0 + i) * static_cast<size_t>(gdn_floats) + conv_off;
        strata::kernels::gdn_conv_commit(conv, qkv_base + static_cast<size_t>(i) * static_cast<size_t>(qkv_stride),
                                         C, n_keep_dev, stream);
    }
    if (entry->is_deltalog) {
        return cuda::gdn_deltalog_split4_commit_layers(
            static_cast<GdnDeltaLogLayerL8*>(entry->rings) + static_cast<size_t>(local0),
            n_gdn, n_keep_dev, stream);
    }
    const size_t head_off = static_cast<size_t>(local0) * static_cast<size_t>(h_v);
    if (entry->ring_l == kGdnReplayRingL8) {
        return cuda::gdn_replay_ssm_commit_layers_l8(
            static_cast<GdnReplayRingHeadL8*>(entry->rings) + head_off, h_v, n_gdn, n_keep_dev, stream);
    }
    return cuda::gdn_replay_ssm_commit_layers(
        static_cast<GdnReplayRingHead*>(entry->rings) + head_off, h_v, n_gdn, n_keep_dev, stream);
}

bool verifier_try_gdn_replay_ssm_commit_batch_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* rows, int S_rows,
    const int32_t* commitb, int64_t CB, int64_t gdn_ord_start, int n_gdn,
    uint64_t gdn_floats, uint64_t conv_off, const float* qkv_base, int64_t qkv_layer_stride,
    int C, int h_v, void* stream, int max_t) noexcept {
    if (gdn_state_transposed_enabled_agx()) return false;
    const bool use_deltalog = gdn_deltalog_split4_enabled_agx();
    if (!use_deltalog && gdn_state16_or_v2_active_agx()) {
        return verifier_try_gdn_state16_v2_commit_batch_agx(
            slots, rows, S_rows, commitb, CB, gdn_ord_start, n_gdn, gdn_floats, conv_off,
            qkv_base, qkv_layer_stride, C, h_v, stream);
    }
    const int ring_l = gdn_replay_ssm_effective_l_agx();
    if (ring_l <= 0 || !rows || S_rows <= 0 || !commitb || n_gdn <= 0 || h_v <= 0 || h_v > 32) return false;
    if (rssm_gdn_deferred_enabled()) return false;
    if (use_deltalog) {
        GdnDeltaLogGroupsL8 rg{};
        for (int t = 0; t < S_rows;) {
            const int first = t;
            while (t < S_rows && rows[t] == rows[first]) ++t;
            const int ntok = t - first;
            if (ntok <= 0 || ntok > kGdnDeltaLogM || rg.n >= strata::kernels::kGdnGroupsMax) return false;
            const int sidx = rows[first];
            if (sidx < 0 || static_cast<size_t>(sidx) >= slots.size() || slots[static_cast<size_t>(sidx)] == nullptr) return false;
            const strata::core::SessionState& sx = *slots[static_cast<size_t>(sidx)];
            if (sx.gdn_state == nullptr || sx.gdn_defer != nullptr) return false;
            const int64_t local0 = gdn_ord_start - sx.gdn_ord0;
            if (local0 < 0 || local0 + n_gdn > sx.gdn_alloc) return false;
            SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base_and_bind(
                sx.gdn_state, sx.gdn_alloc, h_v, stream, /*record_stream=*/true);
            if (entry == nullptr || !entry->is_deltalog || entry->hk <= 0 || entry->hk > kGdnDeltaLogMaxHK || (h_v % entry->hk) != 0) return false;
            float* st0 = sx.gdn_state + static_cast<size_t>(local0) * static_cast<size_t>(gdn_floats);
            GdnDeltaLogLayerL8* r0 = static_cast<GdnDeltaLogLayerL8*>(entry->rings) + static_cast<size_t>(local0);
            for (int prev = 0; prev < rg.n; ++prev) {
                if (rg.state[prev] == st0 || rg.ring[prev] == r0) return false;
            }
            rg.state[rg.n] = st0;
            rg.ring[rg.n] = r0;
            rg.keep[rg.n] = commitb + static_cast<size_t>(sidx) * static_cast<size_t>(CB);
            rg.first[rg.n] = first;
            rg.ntok[rg.n] = ntok;
            ++rg.n;
        }
        if (rg.n <= 0 || !gdn_batch_gdn_groups_allowed_agx(S_rows, rg.n, max_t)) return false;
        for (int l = 0; l < n_gdn; ++l) {
            const float* qkv_l = qkv_base + static_cast<size_t>(l) * static_cast<size_t>(qkv_layer_stride);
            if (rg.n > 1) {
                strata::kernels::GdnGroups gg{};
                gg.n = rg.n;
                for (int i = 0; i < rg.n; ++i) {
                    gg.state[i] = rg.state[i] + static_cast<size_t>(l) * static_cast<size_t>(gdn_floats);
                    gg.keep[i] = rg.keep[i];
                    gg.first[i] = rg.first[i];
                    gg.ntok[i] = rg.ntok[i];
                }
                strata::kernels::gdn_conv_commit_groups(gg, static_cast<int64_t>(conv_off), qkv_l, C, stream);
            } else {
                float* conv = rg.state[0] + static_cast<size_t>(l) * static_cast<size_t>(gdn_floats) + conv_off;
                strata::kernels::gdn_conv_commit(conv, qkv_l + static_cast<size_t>(rg.first[0]) * static_cast<size_t>(C),
                                                 C, rg.keep[0], stream);
            }
        }
        return cuda::gdn_deltalog_split4_commit_groups(rg, n_gdn, stream);
    }
    if (ring_l == kGdnReplayRingL8) {
        GdnReplayGroupsL8 rg{};
        for (int t = 0; t < S_rows;) {
            const int first = t;
            while (t < S_rows && rows[t] == rows[first]) ++t;
            const int ntok = t - first;
            if (ntok <= 0 || ntok > kGdnReplayRingL8 || rg.n >= strata::kernels::kGdnGroupsMax) return false;
            const int sidx = rows[first];
            if (sidx < 0 || static_cast<size_t>(sidx) >= slots.size() || slots[static_cast<size_t>(sidx)] == nullptr) return false;
            const strata::core::SessionState& sx = *slots[static_cast<size_t>(sidx)];
            if (sx.gdn_state == nullptr || sx.gdn_defer != nullptr) return false;
            const int64_t local0 = gdn_ord_start - sx.gdn_ord0;
            if (local0 < 0 || local0 + n_gdn > sx.gdn_alloc) return false;
            SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base_and_bind(
                sx.gdn_state, sx.gdn_alloc, h_v, stream, /*record_stream=*/true);
            if (entry == nullptr || entry->is_deltalog || entry->ring_l != kGdnReplayRingL8) return false;
            float* st0 = sx.gdn_state + static_cast<size_t>(local0) * static_cast<size_t>(gdn_floats);
            for (int prev = 0; prev < rg.n; ++prev) {
                if (rg.state[prev] == st0) return false;
            }
            rg.state[rg.n] = st0;
            rg.ring[rg.n] = static_cast<GdnReplayRingHeadL8*>(entry->rings) + static_cast<size_t>(local0) * static_cast<size_t>(h_v);
            rg.keep[rg.n] = commitb + static_cast<size_t>(sidx) * static_cast<size_t>(CB);
            rg.first[rg.n] = first;
            rg.ntok[rg.n] = t - first;
            ++rg.n;
        }
        if (rg.n <= 0) return false;
        for (int l = 0; l < n_gdn; ++l) {
            for (int i = 0; i < rg.n; ++i) {
                float* conv = rg.state[i] + static_cast<size_t>(l) * static_cast<size_t>(gdn_floats) + conv_off;
                const float* qkv = qkv_base + static_cast<size_t>(l) * static_cast<size_t>(qkv_layer_stride) +
                                   static_cast<size_t>(rg.first[i]) * static_cast<size_t>(C);
                strata::kernels::gdn_conv_commit(conv, qkv, C, rg.keep[i], stream);
            }
        }
        return cuda::gdn_replay_ssm_commit_groups_l8(rg, h_v, n_gdn, stream);
    }
    GdnReplayGroups rg{};
    for (int t = 0; t < S_rows;) {
        const int first = t;
        while (t < S_rows && rows[t] == rows[first]) ++t;
        const int ntok = t - first;
        if (ntok <= 0 || ntok > kL || rg.n >= strata::kernels::kGdnGroupsMax) return false;
        const int sidx = rows[first];
        if (sidx < 0 || static_cast<size_t>(sidx) >= slots.size() || slots[static_cast<size_t>(sidx)] == nullptr) return false;
        const strata::core::SessionState& sx = *slots[static_cast<size_t>(sidx)];
        if (sx.gdn_state == nullptr || sx.gdn_defer != nullptr) return false;
        const int64_t local0 = gdn_ord_start - sx.gdn_ord0;
        if (local0 < 0 || local0 + n_gdn > sx.gdn_alloc) return false;
        SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base_and_bind(
            sx.gdn_state, sx.gdn_alloc, h_v, stream, /*record_stream=*/true);
        if (entry == nullptr || entry->is_deltalog || entry->ring_l != kL) return false;
        float* st0 = sx.gdn_state + static_cast<size_t>(local0) * static_cast<size_t>(gdn_floats);
        for (int prev = 0; prev < rg.n; ++prev) {
            if (rg.state[prev] == st0) return false;  // duplicate slot in same batch -> fall back safely
        }
        rg.state[rg.n] = st0;
        rg.ring[rg.n] = static_cast<GdnReplayRingHead*>(entry->rings) + static_cast<size_t>(local0) * static_cast<size_t>(h_v);
        rg.keep[rg.n] = commitb + static_cast<size_t>(sidx) * static_cast<size_t>(CB);
        rg.first[rg.n] = first;
        rg.ntok[rg.n] = t - first;
        ++rg.n;
    }
    if (rg.n <= 0) return false;
    for (int l = 0; l < n_gdn; ++l) {
        for (int i = 0; i < rg.n; ++i) {
            float* conv = rg.state[i] + static_cast<size_t>(l) * static_cast<size_t>(gdn_floats) + conv_off;
            const float* qkv = qkv_base + static_cast<size_t>(l) * static_cast<size_t>(qkv_layer_stride) +
                               static_cast<size_t>(rg.first[i]) * static_cast<size_t>(C);
            strata::kernels::gdn_conv_commit(conv, qkv, C, rg.keep[i], stream);
        }
    }
    return cuda::gdn_replay_ssm_commit_groups(rg, h_v, n_gdn, stream);
}

void* verifier_resolve_gdn_deltalog_ring_base_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, int n_gdn,
    int h_k, int h_v, void* stream) noexcept {
    if (!gdn_deltalog_split4_enabled_agx() || ss.gdn_state == nullptr || ss.gdn_defer != nullptr ||
        n_gdn <= 0 || h_k <= 0 || h_k > kGdnDeltaLogMaxHK || h_v <= 0 || h_v > kGdnDeltaLogMaxHV ||
        (h_v % h_k) != 0) {
        return nullptr;
    }
    SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base_and_bind(
        ss.gdn_state, ss.gdn_alloc, h_v, stream, /*record_stream=*/(stream != nullptr));
    if (entry == nullptr || !entry->is_deltalog || entry->hk != h_k) return nullptr;
    const int64_t local0 = gdn_ord_start - ss.gdn_ord0;
    const int64_t bound_alloc = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->gdn_alloc_cap;
    if (local0 < 0 || local0 + n_gdn > bound_alloc) return nullptr;
    return static_cast<void*>(static_cast<GdnDeltaLogLayerL8*>(entry->rings) + static_cast<size_t>(local0));
}

void* verifier_ensure_gdn_deltalog_ring_base_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, int n_gdn,
    uint64_t gdn_floats, int h_k, int h_v, int device, void* stream) noexcept {
    if (!gdn_deltalog_split4_enabled_agx() || ss.gdn_state == nullptr || ss.gdn_defer != nullptr ||
        n_gdn <= 0 || h_k <= 0 || h_k > kGdnDeltaLogMaxHK || h_v <= 0 || h_v > kGdnDeltaLogMaxHV ||
        (h_v % h_k) != 0) {
        return nullptr;
    }
    const int64_t local0 = gdn_ord_start - ss.gdn_ord0;
    if (local0 < 0 || (ss.gdn_alloc > 0 && local0 + n_gdn > ss.gdn_alloc)) return nullptr;
    if (void* existing = verifier_resolve_gdn_deltalog_ring_base_agx(ss, gdn_ord_start, n_gdn, h_k, h_v, stream)) {
        return existing;
    }
    if (rssm_stream_is_capturing(stream)) return nullptr;
    void* rptr = nullptr;
    int rl = 0;
    float* state0 = ss.gdn_state + static_cast<size_t>(local0) * static_cast<size_t>(gdn_floats);
    if (!GdnReplayRingPool::instance().find_or_create_layer_ring(
            state0, gdn_ord_start, gdn_floats, h_k, h_v, kGdnDeltaLogM, /*is_deltalog=*/true,
            device, stream, /*allow_alloc=*/true, rptr, rl) ||
        rl != kGdnDeltaLogM) {
        return nullptr;
    }
    return verifier_resolve_gdn_deltalog_ring_base_agx(ss, gdn_ord_start, n_gdn, h_k, h_v, stream);
}

void session_flush_gdn_replay_ssm_layer_agx(float* gdn_state_base, int64_t local_layer, void* stream) noexcept {
    if (gdn_state_base == nullptr) return;
    session_flush_gdn_state16_v2_layer_agx(gdn_state_base, local_layer, stream);
    SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr) return;
    const int64_t lim = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->touched_layers;
    if (local_layer < 0 || local_layer >= lim) return;
    const strata::core::OnDevice on(entry->device);
    float* state = entry->state_base + static_cast<size_t>(local_layer) * static_cast<size_t>(entry->state_stride);
    if (entry->is_deltalog) {
        (void) cuda::gdn_deltalog_split4_flush_layer(
            state, static_cast<GdnDeltaLogLayerL8*>(entry->rings) + static_cast<size_t>(local_layer),
            entry->hk, entry->hv, stream);
        return;
    }
    const size_t head_off = static_cast<size_t>(local_layer) * static_cast<size_t>(entry->hv);
    if (entry->ring_l == kGdnReplayRingL8) {
        (void) cuda::gdn_replay_ssm_flush_layer_l8(
            state, static_cast<GdnReplayRingHeadL8*>(entry->rings) + head_off, entry->hv, stream);
    } else {
        (void) cuda::gdn_replay_ssm_flush_layer(
            state, static_cast<GdnReplayRingHead*>(entry->rings) + head_off, entry->hv, stream);
    }
}

namespace {
void session_flush_gdn_replay_ssm_all_impl(float* gdn_state_base, void* stream, bool force_capture) noexcept {
    if (gdn_state_base == nullptr) return;
    if (force_capture) {
        session_flush_gdn_state16_v2_all_force_agx(gdn_state_base, stream);
    } else {
        session_flush_gdn_state16_v2_all_agx(gdn_state_base, stream);
    }
    // Inside Verifier::capture_commit, upstream calls flush_gdn_deferred() right before
    // verifier_try_gdn_replay_ssm_commit_layers_agx(); flushing here would materialize S_0
    // on every commit and zero pending_T before the 4-byte ring-pointer commit runs.
    // When force_capture is true (e.g. loop adapter disables commit_batch_eff), flush unconditionally.
    if (!force_capture && rssm_stream_is_capturing(stream) &&
        gdn_replay_ssm_or_state16_active_agx() && rssm_commit_batch_enabled()) {
        return;
    }
    SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr) return;
    const int64_t n_layers = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->touched_layers;
    if (n_layers <= 0) return;
    const strata::core::OnDevice on(entry->device);
    if (entry->is_deltalog) {
        (void) cuda::gdn_deltalog_split4_flush_layers(
            entry->state_base, static_cast<int64_t>(entry->state_stride),
            static_cast<GdnDeltaLogLayerL8*>(entry->rings), entry->hk, entry->hv, static_cast<int>(n_layers), stream);
        return;
    }
    if (entry->ring_l == kGdnReplayRingL8) {
        (void) cuda::gdn_replay_ssm_flush_layers_l8(
            entry->state_base, static_cast<int64_t>(entry->state_stride),
            static_cast<GdnReplayRingHeadL8*>(entry->rings), entry->hv, static_cast<int>(n_layers), stream);
    } else {
        (void) cuda::gdn_replay_ssm_flush_layers(
            entry->state_base, static_cast<int64_t>(entry->state_stride),
            static_cast<GdnReplayRingHead*>(entry->rings), entry->hv, static_cast<int>(n_layers), stream);
    }
}
}  // namespace

void session_flush_gdn_replay_ssm_all_agx(float* gdn_state_base, void* stream) noexcept {
    session_flush_gdn_replay_ssm_all_impl(gdn_state_base, stream, /*force_capture=*/false);
}

void session_flush_gdn_replay_ssm_all_force_agx(float* gdn_state_base, void* stream) noexcept {
    session_flush_gdn_replay_ssm_all_impl(gdn_state_base, stream, /*force_capture=*/true);
}

void session_reset_gdn_replay_ssm_agx(float* gdn_state_base, void* stream, int64_t gdn_alloc) noexcept {
    if (gdn_state_base == nullptr) return;
    const bool use_deltalog = gdn_deltalog_split4_enabled_agx();
    if (!use_deltalog && gdn_state16_or_v2_active_agx()) {
        session_reset_gdn_state16_v2_agx(gdn_state_base, stream, gdn_alloc);
        return;
    }
    const int ring_l = gdn_replay_ssm_effective_l_agx();
    const bool capturing = rssm_stream_is_capturing(stream);
    SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr) {
        if (ring_l <= 0 || capturing) return;
        // Pre-allocate and zero rings outside CUDA Graph capture on session_zero() sized strictly to
        // local stage `gdn_alloc` so both single-slot and batched-only slots stay VRAM-lean.
        (void) GdnReplayRingPool::instance().preallocate_for_session_base(
            gdn_state_base, gdn_alloc, ring_l, use_deltalog, stream, /*allow_alloc=*/true);
        return;
    }
    const strata::core::OnDevice on(entry->device);
    if (entry->is_deltalog) {
        const int nl = static_cast<int>(entry->gdn_alloc_cap);
        gdn_deltalog_split4_reset_kernel<<<static_cast<unsigned>((nl + 63) / 64), 64u, 0,
                                           static_cast<cudaStream_t>(stream)>>>(
            static_cast<GdnDeltaLogLayerL8*>(entry->rings), nl);
        return;
    }
    const int total = static_cast<int>(entry->gdn_alloc_cap) * entry->hv;
    if (entry->ring_l == kGdnReplayRingL8) {
        gdn_replay_ssm_reset_kernel<GdnReplayRingHeadL8><<<static_cast<unsigned>((total + 255) / 256), 256u, 0,
                                      static_cast<cudaStream_t>(stream)>>>(
            static_cast<GdnReplayRingHeadL8*>(entry->rings), total);
    } else {
        gdn_replay_ssm_reset_kernel<GdnReplayRingHead><<<static_cast<unsigned>((total + 255) / 256), 256u, 0,
                                      static_cast<cudaStream_t>(stream)>>>(
            static_cast<GdnReplayRingHead*>(entry->rings), total);
    }
}

void session_reset_gdn_deltalog_noalloc_agx(float* gdn_state_base, void* stream) noexcept {
    if (gdn_state_base == nullptr || !gdn_deltalog_split4_enabled_agx()) return;
    SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr || !entry->is_deltalog || entry->gdn_alloc_cap <= 0) return;
    const strata::core::OnDevice on(entry->device);
    const int nl = static_cast<int>(entry->gdn_alloc_cap);
    gdn_deltalog_split4_reset_kernel<<<static_cast<unsigned>((nl + 63) / 64), 64u, 0,
                                       static_cast<cudaStream_t>(stream)>>>(
        static_cast<GdnDeltaLogLayerL8*>(entry->rings), nl);
}

int session_prepare_deltalog_for_snapshot_agx(const strata::core::SessionState* from,
                                              const strata::core::SessionState* to,
                                              void* nonblocking_stream) noexcept {
    if (!gdn_deltalog_split4_enabled_agx()) return 0;
    if (nonblocking_stream == nullptr) return static_cast<int>(cudaErrorInvalidResourceHandle);
    const cudaStream_t cs = static_cast<cudaStream_t>(nonblocking_stream);
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        return static_cast<int>(e != cudaSuccess ? e : cudaErrorUnknown);
    }
    // Drain each producing stream recorded for `from`/`to` BEFORE reading/resetting on the
    // nonblocking snapshot stream `cs`, without calling device-wide cudaDeviceSynchronize()
    // (which fails with cudaErrorStreamCaptureUnsupported if another stream is capturing).
    auto drain_producer_streams = [&](float* state_base) noexcept -> cudaError_t {
        if (state_base == nullptr) return cudaSuccess;
        void* ws[SessionRingEntry::kMaxWriteStreams] = {};
        bool touched_def = false;
        const int n_ws = GdnReplayRingPool::instance().snapshot_streams(state_base, ws, touched_def);
        for (int i = 0; i < n_ws; ++i) {
            const cudaStream_t s = static_cast<cudaStream_t>(ws[i]);
            if (s == nullptr || s == cs) continue;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const cudaError_t ce = cudaStreamIsCapturing(s, &cap);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            if (cap != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
            const cudaError_t se = cudaStreamSynchronize(s);
            if (se != cudaSuccess) return se;
        }
        if (touched_def) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(nullptr, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
                return cudaErrorStreamCaptureUnsupported;
            }
            const cudaError_t se = cudaStreamSynchronize(nullptr);
            if (se != cudaSuccess) return se;
        }
        return cudaSuccess;
    };
    bool did_work = false;
    if (from != nullptr && from->gdn_state != nullptr) {
        SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base(from->gdn_state);
        if (entry != nullptr && entry->is_deltalog) {
            if (entry->device != cur_dev) return static_cast<int>(cudaErrorInvalidDevice);
            const cudaError_t de = drain_producer_streams(from->gdn_state);
            if (de != cudaSuccess) return static_cast<int>(de);
            const int64_t n_layers = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->touched_layers;
            if (n_layers > 0) {
                if (!cuda::gdn_deltalog_split4_flush_layers(
                        entry->state_base, static_cast<int64_t>(entry->state_stride),
                        static_cast<GdnDeltaLogLayerL8*>(entry->rings), entry->hk, entry->hv,
                        static_cast<int>(n_layers), cs)) {
                    const cudaError_t e = cudaGetLastError();
                    return static_cast<int>(e != cudaSuccess ? e : cudaErrorLaunchFailure);
                }
                did_work = true;
            }
        }
    }
    if (to != nullptr && to->gdn_state != nullptr && to != from) {
        SessionRingEntry* entry = GdnReplayRingPool::instance().find_by_base(to->gdn_state);
        if (entry != nullptr && entry->is_deltalog && entry->gdn_alloc_cap > 0) {
            if (entry->device != cur_dev) return static_cast<int>(cudaErrorInvalidDevice);
            const cudaError_t de = drain_producer_streams(to->gdn_state);
            if (de != cudaSuccess) return static_cast<int>(de);
            const int nl = static_cast<int>(entry->gdn_alloc_cap);
            gdn_deltalog_split4_reset_kernel<<<static_cast<unsigned>((nl + 63) / 64), 64u, 0, cs>>>(
                static_cast<GdnDeltaLogLayerL8*>(entry->rings), nl);
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) return static_cast<int>(le);
            did_work = true;
        }
    }
    if (did_work) {
        const cudaError_t se = cudaStreamSynchronize(cs);
        if (se != cudaSuccess) return static_cast<int>(se);
    }
    return 0;
}

void session_release_gdn_replay_ssm_agx(float* gdn_state_base) noexcept {
    session_release_gdn_state16_v2_agx(gdn_state_base);
    GdnReplayRingPool::instance().release(gdn_state_base);
}

}  // namespace strata::agx
