// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include <cuda_runtime.h>
#include "strata/core/cuda_capture_guard.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/amd_community.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

[[maybe_unused]] bool per_dev_cuda_props_sel(int dev, const cudaDeviceProp*& out) {
    constexpr int kMaxDevs = 64;
    static std::atomic<int> state[kMaxDevs]{};   // 0 = uninit, 1 = initing, 2 = ready
    static cudaDeviceProp props[kMaxDevs];
    if (dev < 0 || dev >= kMaxDevs) return false;
    int st = state[dev].load(std::memory_order_acquire);
    if (st == 2) {
        out = &props[dev];
        return true;
    }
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
    while ((st = state[dev].load(std::memory_order_acquire)) == 1) {
        std::this_thread::yield();
    }
    if (st != 2) return false;
    out = &props[dev];
    return true;
}

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;

#ifdef STRATA_Q4_OPT
#if !defined(__HIPCC__)
inline bool tp_score1_i8_enabled() {
    const char* q4 = std::getenv("STRATA_Q4_OPT");
    if (q4 != nullptr && q4[0] == '0') return false;
    const char* v = std::getenv("STRATA_QWEN4_TP_SCORE1_I8");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct TpF16ScoreTagEntry {
    int dev = -1;
    const float* scores = nullptr;
    const int* tiles = nullptr;
    int64_t max_blocks = 0;
    bool active = false;
};
constexpr int kTpF16TagCap = 64;
std::atomic<int> g_tp_f16_tag_active{0};
std::atomic_flag g_tp_f16_tag_lock = ATOMIC_FLAG_INIT;
TpF16ScoreTagEntry g_tp_f16_tags[kTpF16TagCap];

inline void tp_f16_tag_lock() {
    while (g_tp_f16_tag_lock.test_and_set(std::memory_order_acquire)) {}
}
inline void tp_f16_tag_unlock() {
    g_tp_f16_tag_lock.clear(std::memory_order_release);
}
inline void tp_f16_tag_set(int dev, const float* scores, const int* tiles, int64_t max_blocks) {
    if (scores == nullptr) return;
    tp_f16_tag_lock();
    int free_slot = -1;
    for (int i = 0; i < kTpF16TagCap; ++i) {
        if (g_tp_f16_tags[i].active && g_tp_f16_tags[i].dev == dev && g_tp_f16_tags[i].scores == scores) {
            g_tp_f16_tags[i].tiles = tiles;
            g_tp_f16_tags[i].max_blocks = max_blocks;
            tp_f16_tag_unlock();
            return;
        }
        if (!g_tp_f16_tags[i].active && free_slot < 0) free_slot = i;
    }
    if (free_slot < 0) free_slot = 0;
    const bool was_active = g_tp_f16_tags[free_slot].active;
    g_tp_f16_tags[free_slot] = {dev, scores, tiles, max_blocks, true};
    if (!was_active) g_tp_f16_tag_active.fetch_add(1, std::memory_order_release);
    tp_f16_tag_unlock();
}
inline void tp_f16_tag_clear_current(const float* scores) {
    if (scores == nullptr || g_tp_f16_tag_active.load(std::memory_order_acquire) == 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return; }
    tp_f16_tag_lock();
    for (int i = 0; i < kTpF16TagCap; ++i) {
        if (g_tp_f16_tags[i].active && g_tp_f16_tags[i].dev == dev && g_tp_f16_tags[i].scores == scores) {
            g_tp_f16_tags[i].active = false;
            g_tp_f16_tag_active.fetch_sub(1, std::memory_order_release);
            break;
        }
    }
    tp_f16_tag_unlock();
}
inline bool tp_f16_tag_get_current(const float* scores, int64_t max_blocks, const int*& tiles_out) {
    tiles_out = nullptr;
    if (scores == nullptr || g_tp_f16_tag_active.load(std::memory_order_acquire) == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    bool found = false;
    tp_f16_tag_lock();
    for (int i = 0; i < kTpF16TagCap; ++i) {
        if (g_tp_f16_tags[i].active && g_tp_f16_tags[i].dev == dev && g_tp_f16_tags[i].scores == scores &&
            g_tp_f16_tags[i].max_blocks == max_blocks) {
            tiles_out = g_tp_f16_tags[i].tiles;
            found = true;
            break;
        }
    }
    tp_f16_tag_unlock();
    return found;
}
#endif
__device__ __constant__ uint32_t kE4M3MagBits[128] = {
    0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u, 0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
    0x3c800000u, 0x3c900000u, 0x3ca00000u, 0x3cb00000u, 0x3cc00000u, 0x3cd00000u, 0x3ce00000u, 0x3cf00000u,
    0x3d000000u, 0x3d100000u, 0x3d200000u, 0x3d300000u, 0x3d400000u, 0x3d500000u, 0x3d600000u, 0x3d700000u,
    0x3d800000u, 0x3d900000u, 0x3da00000u, 0x3db00000u, 0x3dc00000u, 0x3dd00000u, 0x3de00000u, 0x3df00000u,
    0x3e000000u, 0x3e100000u, 0x3e200000u, 0x3e300000u, 0x3e400000u, 0x3e500000u, 0x3e600000u, 0x3e700000u,
    0x3e800000u, 0x3e900000u, 0x3ea00000u, 0x3eb00000u, 0x3ec00000u, 0x3ed00000u, 0x3ee00000u, 0x3ef00000u,
    0x3f000000u, 0x3f100000u, 0x3f200000u, 0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
    0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u, 0x3fc00000u, 0x3fd00000u, 0x3fe00000u, 0x3ff00000u,
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
    0x40800000u, 0x40900000u, 0x40a00000u, 0x40b00000u, 0x40c00000u, 0x40d00000u, 0x40e00000u, 0x40f00000u,
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
    0x41800000u, 0x41900000u, 0x41a00000u, 0x41b00000u, 0x41c00000u, 0x41d00000u, 0x41e00000u, 0x41f00000u,
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
    0x42800000u, 0x42900000u, 0x42a00000u, 0x42b00000u, 0x42c00000u, 0x42d00000u, 0x42e00000u, 0x42f00000u,
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
    0x43800000u, 0x43900000u, 0x43a00000u, 0x43b00000u, 0x43c00000u, 0x43d00000u, 0x43e00000u, 0x7fc00000u,
};

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t pair = static_cast<uint16_t>(u);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
#else
    const uint32_t sign = (static_cast<uint32_t>(u) & 0x80u) << 24;
    return __uint_as_float(sign | kE4M3MagBits[u & 0x7fu]);
#endif
}

__device__ __forceinline__ float4 e4m3x4_to_f4_dev(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t lo = static_cast<uint16_t>(u & 0xffffu);
    const uint16_t hi = static_cast<uint16_t>(u >> 16);
    uint32_t h01, h23;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    return make_float4(a.x, a.y, b.x, b.y);
#else
    return make_float4(e4m3_to_f32_dev(static_cast<uint8_t>(u & 0xffu)),
                       e4m3_to_f32_dev(static_cast<uint8_t>((u >> 8) & 0xffu)),
                       e4m3_to_f32_dev(static_cast<uint8_t>((u >> 16) & 0xffu)),
                       e4m3_to_f32_dev(static_cast<uint8_t>((u >> 24) & 0xffu)));
#endif
}

__device__ __forceinline__ uint4 e4m3x8_to_f16x8_dev(uint64_t u8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t b0 = static_cast<uint16_t>(u8 & 0xffffu);
    const uint16_t b1 = static_cast<uint16_t>((u8 >> 16) & 0xffffu);
    const uint16_t b2 = static_cast<uint16_t>((u8 >> 32) & 0xffffu);
    const uint16_t b3 = static_cast<uint16_t>((u8 >> 48) & 0xffffu);
    uint32_t h0, h1, h2, h3;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(b0));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(b1));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"(b3));
    return make_uint4(h0, h1, h2, h3);
#else
    const float4 lo = e4m3x4_to_f4_dev(static_cast<uint32_t>(u8 & 0xffffffffull));
    const float4 hi = e4m3x4_to_f4_dev(static_cast<uint32_t>(u8 >> 32));
    const __half2 h0 = __floats2half2_rn(lo.x, lo.y);
    const __half2 h1 = __floats2half2_rn(lo.z, lo.w);
    const __half2 h2 = __floats2half2_rn(hi.x, hi.y);
    const __half2 h3 = __floats2half2_rn(hi.z, hi.w);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
#endif
}

template <bool FP16, bool FP8 = false>
__device__ __forceinline__ float4 load_pooled_f4(const float* p, size_t f4_idx) {
    if constexpr (FP8) {
        return e4m3x4_to_f4_dev(reinterpret_cast<const uint32_t*>(p)[f4_idx]);
    } else if constexpr (FP16) {
        const uint2 u = reinterpret_cast<const uint2*>(p)[f4_idx];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return reinterpret_cast<const float4*>(p)[f4_idx];
    }
}

template <bool FP16, bool FP8 = false>
__device__ __forceinline__ float load_pooled_f1(const float* p, size_t f1_idx) {
    if constexpr (FP8) return e4m3_to_f32_dev(reinterpret_cast<const uint8_t*>(p)[f1_idx]);
    else if constexpr (FP16) return __half2float(reinterpret_cast<const __half*>(p)[f1_idx]);
    else return p[f1_idx];
}

template <bool FP16, bool FP8 = false>
__device__ __forceinline__ float4 load_pooled_f4_paged(const float* p, const int32_t* page_table, int64_t b, int lane) {
    const int32_t pb = page_table ? page_table[b] : (int32_t) b;
    if (pb < 0) return make_float4(0.f, 0.f, 0.f, 0.f);
    return load_pooled_f4<FP16, FP8>(p, (size_t) pb * (IDX_DIM / 4) + lane);
}
#else
template <bool FP16>
__device__ __forceinline__ float4 load_pooled_f4(const float* p, size_t f4_idx) {
    if constexpr (!FP16) {
        return reinterpret_cast<const float4*>(p)[f4_idx];
    } else {
        const uint2 u = reinterpret_cast<const uint2*>(p)[f4_idx];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        return make_float4(a.x, a.y, b.x, b.y);
    }
}

template <bool FP16>
__device__ __forceinline__ float load_pooled_f1(const float* p, size_t f1_idx) {
    if constexpr (!FP16) return p[f1_idx];
    else return __half2float(reinterpret_cast<const __half*>(p)[f1_idx]);
}
#endif
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
#ifdef STRATA_Q4_OPT
// Exact __fmul_rn + __fmaf_rn contraction shared by GVR guess, GVR scan,
// shared-prefix dedup, reference paged/linear scorers, and exact fallback (0-ULP identical).
__device__ __forceinline__ float qsa_dot4_fma(const float4 k4, const float4 q4) {
    float d = __fmul_rn(k4.x, q4.x);
    d = __fmaf_rn(k4.y, q4.y, d);
    d = __fmaf_rn(k4.z, q4.z, d);
    d = __fmaf_rn(k4.w, q4.w, d);
    return d;
}

__device__ __forceinline__ float qsa_warp_score_qptr(const float4 k4, const float* __restrict__ q_lane) {
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q_lane + h * IDX_DIM);
        float d = qsa_dot4_fma(k4, q4);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

__device__ __forceinline__ uint64_t gvr_key64(float score, uint32_t block_idx) {
    return (static_cast<uint64_t>(order_key(score)) << 32) | static_cast<uint64_t>(~block_idx);
}
#endif

#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
#ifdef STRATA_Q4_OPT
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[kStepPos] / R) : n_bid;
    const bool use_dead = (b == n_bid) || (DEFER_UNCOMM && b >= b_comm);
    const float4 k4 = use_dead ? *reinterpret_cast<const float4*>(dead + lane * 4)
                               : load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = qsa_warp_score_qptr(k4, q);
    if (lane == 0) {
        if ((b == n_bid && n_kv % R != 0) || (DEFER_UNCOMM && b >= b_comm && b < n_bid)) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
#else
    const float4 k4 = (b == n_bid) ? *reinterpret_cast<const float4*>(dead + lane * 4)
                                   : load_pooled_f4<FP16>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
#endif
}

// Lever 2: Dynamic Tau-Pruning environment configuration
inline float qsa_tau_prune() {
    static const float val = [] {
        const char* v = std::getenv("STRATA_QSA_TAU_PRUNE");
        if (v == nullptr || *v == '\0') return 0.0f;   // opt-in: disabled by default
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) return 0.0f;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0) return 0.05f;
        return (float) std::atof(v);
    }();
    return val;
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids,
                                                            float tau_prune = 0.0f) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    __shared__ float s_max_score;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;

    // Lever 2: Dynamic Tau-Pruning: identify max score across non-tail blocks
    if (tau_prune > 0.0f) {
        float my_max = 0.0f;
        for (int64_t b = b0; b < b1 && b < n_bid; ++b) {
            const float s = sc[b];
            if (s > my_max) my_max = s;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, my_max, off);
            if (o > my_max) my_max = o;
        }
        if ((t & 31) == 0) s_a[t >> 5] = __float_as_int(my_max);
        __syncthreads();
        if (t < 32) {
            float gm = (t < (TOPK_T >> 5)) ? __int_as_float(s_a[t]) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, gm, off);
                if (o > gm) gm = o;
            }
            if (t == 0) s_max_score = gm;
        }
        __syncthreads();
    } else {
        if (t == 0) s_max_score = 0.0f;
        __syncthreads();
    }
    const float tau_cut = (tau_prune > 0.0f && s_max_score > 0.0f) ? (s_max_score * tau_prune) : -1.0f;

    auto is_cold = [&](int64_t b) -> bool {
        if (tau_cut <= 0.0f || b >= n_bid) return false;
        if (b < 256) return false; // Attention sinks 0..1023 are always kept
        return sc[b] < tau_cut;
    };
    auto weight = [&](int64_t b) -> int {
        if (is_cold(b)) return 0;
        return b < n_bid ? R : (int) (n_kv - n_bid * R);
    };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
        s_b[0] = a;
    }
    __syncthreads();
    const int total_sel = s_b[0];
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
    __syncthreads();
    if (total_sel < width) {
        for (int64_t j = total_sel + t; j < width; j += TOPK_T) {
            out[j] = -1;
        }
    }
}


// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_SEL_SM80 1
#else
#define STRATA_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if STRATA_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_SEL_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

#if !defined(__HIPCC__)
template <bool USE_BF16>
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
#if !STRATA_SEL_SM80
    (void) a; (void) b;
    return 0u;
#else
    uint32_t r;
    if constexpr (USE_BF16) {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    }
    return r;
#endif
}
// Exact 22-bit Ozaki FP16 pair split: x ~= hi + lo / 2048.0f, with |hi| <= 65504 and |x - hi| < 16 -> |(x - hi) * 2048| < 32768.
// Finite guard avoids inf - inf -> NaN if |x| >= 65520 or x is non-finite.
constexpr float kOzakiF16Scale = 2048.0f;
constexpr float kOzakiF16InvScale = 1.0f / 2048.0f;
__device__ __forceinline__ void pack_ozaki_fp16x2(float a, float b, uint32_t& hi, uint32_t& lo) {
#if !STRATA_SEL_SM80
    (void) a; (void) b;
    hi = 0u; lo = 0u;
#else
    uint32_t h;
    float ha, hb;
    asm("{\n\t"
        "  .reg .b16 h0, h1;\n\t"
        "  cvt.rn.f16x2.f32 %0, %4, %3;\n\t"
        "  mov.b32 {h0, h1}, %0;\n\t"
        "  cvt.f32.f16 %1, h0;\n\t"
        "  cvt.f32.f16 %2, h1;\n\t"
        "}"
        : "=r"(h), "=f"(ha), "=f"(hb)
        : "f"(a), "f"(b));
    const float ra = (fabsf(ha) <= 65504.0f) ? (a - ha) * kOzakiF16Scale : 0.0f;
    const float rb = (fabsf(hb) <= 65504.0f) ? (b - hb) * kOzakiF16Scale : 0.0f;
    uint32_t l;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(l) : "f"(ra), "f"(rb));
    hi = h;
    lo = l;
#endif
}
template <bool USE_BF16>
__device__ __forceinline__ void mma_f16_k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if !STRATA_SEL_SM80
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#else
    if constexpr (USE_BF16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#endif
}

constexpr int TC2_ITER = 8;               // 32-block tiles per CTA for v2 (256 blocks per CTA; q_idx loaded once)

constexpr int TC2_BK = IDX_DIM / 2;       // 64 dims per SMEM half-stage -> 16,384 B <= 32 KiB carveout!
union SmemTcV2 {
    uint2 sK[TC_NB][TC2_BK];                   // 16,384 B (3xTF32 half-K): {bh, bl} XOR-swizzled by (row & 3) << 2
    float red[IDX_HEADS][TC_QT][TC_NB + 1];    //  8,448 B (epilogue): per-head ReLU partial scores
};

// V2 exact 3xTF32 tensor-core block scorer (sm_80+, default ON, opt-out STRATA_SELECT_TC_V2=0):
// Bit-for-bit identical scores to block_scores_tc_kernel:
//   (1) early CTA exit before loading q_idx when b_first >= hi_nbid;
//   (2) 1 warp = 1 indexer head holding its 16-query slice in registers (0 sQ SMEM, 0 spills, 4x fewer Q cvt.rna.tf32);
//   (3) half-K pre-split uint2 sK[32][64] = {bh, bl} XOR-swizzled (16.4 KB SMEM <= 32 KiB carveout -> 3+ CTAs/SM);
//   (4) grid (qtiles, btiles) with TC2_ITER=8 for L2 key sharing + 100% coalesced 128-B output stores.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 3)
#else
__global__ void __launch_bounds__(128, 2)
#endif
block_scores_tc_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                          const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                          float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float qv[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f;
            qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f;
            qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
#else
    uint32_t qh[16][4], ql[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float f0 = r0 ? qa[8 * s] : 0.f;
            const float f1 = r1 ? qb[8 * s] : 0.f;
            const float f2 = r0 ? qa[8 * s + 4] : 0.f;
            const float f3 = r1 ? qb[8 * s + 4] : 0.f;
            qh[s][0] = tf32_hi(f0); ql[s][0] = tf32_hi(f0 - __uint_as_float(qh[s][0]));
            qh[s][1] = tf32_hi(f1); ql[s][1] = tf32_hi(f1 - __uint_as_float(qh[s][1]));
            qh[s][2] = tf32_hi(f2); ql[s][2] = tf32_hi(f2 - __uint_as_float(qh[s][2]));
            qh[s][3] = tf32_hi(f3); ql[s][3] = tf32_hi(f3 - __uint_as_float(qh[s][3]));
        }
    }
#endif
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int i = t; i < TC_NB * (TC2_BK / 4); i += 128) {
                const int r = i >> 4, c = i & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid && b0 + r < max_blocks)
                    v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM + kh * TC2_BK)[c];
                const int c_swz = (c ^ (r & 3)) * 4;
                const uint32_t h0 = tf32_hi(v.x), h1 = tf32_hi(v.y), h2 = tf32_hi(v.z), h3 = tf32_hi(v.w);
                const uint32_t l0 = tf32_hi(v.x - __uint_as_float(h0)), l1 = tf32_hi(v.y - __uint_as_float(h1));
                const uint32_t l2 = tf32_hi(v.z - __uint_as_float(h2)), l3 = tf32_hi(v.w - __uint_as_float(h3));
                uint2* dst = &U.sK[r][c_swz];
                dst[0] = make_uint2(h0, l0);
                dst[1] = make_uint2(h1, l1);
                dst[2] = make_uint2(h2, l2);
                dst[3] = make_uint2(h3, l3);
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sg = kh * 8 + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint32_t ah_s[4], al_s[4];
                ah_s[0] = tf32_hi(qv[sg][0]); ah_s[1] = tf32_hi(qv[sg][1]);
                ah_s[2] = tf32_hi(qv[sg][2]); ah_s[3] = tf32_hi(qv[sg][3]);
                al_s[0] = tf32_hi(qv[sg][0] - __uint_as_float(ah_s[0]));
                al_s[1] = tf32_hi(qv[sg][1] - __uint_as_float(ah_s[1]));
                al_s[2] = tf32_hi(qv[sg][2] - __uint_as_float(ah_s[2]));
                al_s[3] = tf32_hi(qv[sg][3] - __uint_as_float(ah_s[3]));
#endif
                const int swz = (gid & 3) << 2;
                const int c0 = (8 * s + tig) ^ swz, c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint2* kr = &U.sK[n * 8 + gid][0];
                    const uint2 k0 = kr[c0], k1 = kr[c1];
                    const uint32_t bh[2] = {k0.x, k1.x};
                    const uint32_t bl[2] = {k0.y, k1.y};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    mma_tf32(acc[n], al_s, bh);
                    mma_tf32(acc[n], ah_s, bl);
                    mma_tf32(acc[n], ah_s, bh);
#else
                    mma_tf32(acc[n], ql[sg], bh);
                    mma_tf32(acc[n], qh[sg], bl);
                    mma_tf32(acc[n], qh[sg], bh);
#endif
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            U.red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            U.red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            U.red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            U.red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

constexpr int TCF_QT = 32;                // 2 m16 tiles per warp -> halves pooled global memory bandwidth
constexpr int TCF_NB = 32;                // 4 n8 tiles per warp
constexpr int TCF_ITER = 8;               // 256 blocks per CTA
union SmemTcV2F16 {
    uint32_t sK[TCF_NB][IDX_DIM / 2];          //  8,192 B (packed f16x2/bf16x2, XOR-swizzled by (r & 7) << 2)
    float red[IDX_HEADS][TCF_QT][TCF_NB + 8];  // 20,480 B (epilogue: stride 40, 0-way STS.64)
};

// Opt-in FP16/BF16 Tensor Core block scorer (STRATA_SELECT_F16=1 FP16 / =2 BF16, sm_80+):
// 2x TC throughput (m16n8k16 vs m16n8k8 TF32) + 2x larger query tile (TCF_QT=32 -> 2x fewer pooled loads),
// 20.5 KB SMEM -> 4 blocks/SM, STACK:0.
template <bool USE_BF16>
__global__ void __launch_bounds__(128, 3)
block_scores_tc_v2_f16_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                              float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<USE_BF16>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<USE_BF16>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<USE_BF16>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<USE_BF16>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            const uint32_t p0 = pack_f16x2<USE_BF16>(v.x, v.y);
            const uint32_t p1 = pack_f16x2<USE_BF16>(v.z, v.w);
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = make_uint2(p0, p1);
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int swz = gid << 2;
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                mma_f16_k16<USE_BF16>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<USE_BF16>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&U.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

union SmemTcV2Fp16x3 {
    uint2 sK[TC_NB][IDX_DIM / 2];              // 16,384 B (full K=128 {kh, kl} f16x2, XOR-swizzled by (r & 3) << 2)
    float red[IDX_HEADS][TC_QT][TC_NB + 8];    // 10,240 B (epilogue: stride 40 -> 0-way STS.64 & LDS)
};

// Ozaki 3xFP16 Tensor Core block scorer (STRATA_SELECT_F16=3, default on desktop sm_120, sm_80+ capable):
// Same 22-bit mantissa precision as 3xTF32 (q*k ~= qh*kh + (qh*kl + ql*kh)/2048 with separate acc_lo -> zero swamping),
// at 2x peak TC throughput (m16n8k16 vs m16n8k8), single K-stage (all K=128 fits in 16 KiB SMEM -> half the barriers),
// zero Q reconversion inside the tile loop, and 0-spill <=128-reg footprint (4 CTAs/SM on sm_120).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128, 3)
#endif
block_scores_tc_v2_fp16x3_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                 float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Fp16x3 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const int64_t row_a = q0 + gid;
        const int64_t row_b = q0 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            pack_ozaki_fp16x2(va0.x, va0.y, aq_hi[s][0], aq_lo[s][0]);
            pack_ozaki_fp16x2(vb0.x, vb0.y, aq_hi[s][1], aq_lo[s][1]);
            pack_ozaki_fp16x2(va1.x, va1.y, aq_hi[s][2], aq_lo[s][2]);
            pack_ozaki_fp16x2(vb1.x, vb1.y, aq_hi[s][3], aq_lo[s][3]);
        }
    }

    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int i = t; i < TC_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            uint32_t kh0, kl0, kh1, kl1;
            pack_ozaki_fp16x2(v.x, v.y, kh0, kl0);
            pack_ozaki_fp16x2(v.z, v.w, kh1, kl1);
            // Pair {8*s+tig, 8*s+4+tig} across lane^2 so LDS.64 feeds HMMA directly with 0 MOVs:
            // sK[r][8*s + 0..3] holds kh pairs, sK[r][8*s + 4..7] holds kl pairs (0-way STS.128 & LDS.64).
            const bool is_lo = (c & 2) != 0;
            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, is_lo ? kh0 : kl0, 2);
            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, is_lo ? kh1 : kl1, 2);
            const uint4 packed = is_lo ? make_uint4(recv0, kl0, recv1, kl1) : make_uint4(kh0, recv0, kh1, recv1);
            const int col_swz = (2 * c) ^ ((r & 3) << 2);
            *reinterpret_cast<uint4*>(&U.sK[r][col_swz]) = packed;
        }
        __syncthreads();
        float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_hi[n][0] = acc_hi[n][1] = acc_hi[n][2] = acc_hi[n][3] = 0.f;
            acc_lo[n][0] = acc_lo[n][1] = acc_lo[n][2] = acc_lo[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c_hi = (8 * s + tig) ^ ((gid & 3) << 2);
            const int c_lo = c_hi ^ 4;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2* kr = &U.sK[n * 8 + gid][0];
                const uint2 kh = kr[c_hi];
                const uint2 kl = kr[c_lo];
                mma_f16_k16<false>(acc_lo[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kl.x, kl.y);
                mma_f16_k16<false>(acc_hi[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kh.x, kh.y);
                mma_f16_k16<false>(acc_lo[n], aq_lo[s][0], aq_lo[s][1], aq_lo[s][2], aq_lo[s][3], kh.x, kh.y);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float v0 = fmaf(acc_lo[n][0], kOzakiF16InvScale, acc_hi[n][0]);
            const float v1 = fmaf(acc_lo[n][1], kOzakiF16InvScale, acc_hi[n][1]);
            const float v2 = fmaf(acc_lo[n][2], kOzakiF16InvScale, acc_hi[n][2]);
            const float v3 = fmaf(acc_lo[n][3], kOzakiF16InvScale, acc_hi[n][3]);
            *reinterpret_cast<float2*>(&U.red[h][gid][c])     = make_float2(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) = make_float2(fmaxf(v2, 0.0f), fmaxf(v3, 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

#ifdef STRATA_Q4_OPT
// Opt-in 32-query FP8 E4M3 Tensor Core QSA indexer scorer (STRATA_QWEN4_QSA_IDX_Q32=1, sm_89+):
// Adapted from Apache-2.0 chenwainuo/qwen4_fast 32-query high-reuse mma_m16n8k32_fp8 indexer design.
// 32 queries per CTA (2 m16 tiles per warp -> 2x fewer pooled DRAM reads vs TC_QT=16, 4x vs Q=8),
// single-pass coalesced pooled load with per-row dynamic E4M3 scaling (amax/448), 4 K-steps of
// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 per D=128 (12x fewer MMAs than 3xTF32),
// 0-way bank-conflict XOR-swizzled 4 KiB sK unioned with 20 KiB epilogue red, STACK:0 LOCAL:0.
constexpr int Q32_QT = 32;
constexpr int Q32_NB = 32;
constexpr int Q32_ITER = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint32_t r;
    asm("{\n\t"
        "  .reg .b16 lo, hi;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
        "  mov.b32 %0, {lo, hi};\n\t"
        "}"
        : "=r"(r)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
    return r;
}

__device__ __forceinline__ void mma_e4m3_k32(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

struct SmemTcQ32Fp8 {
    union {
        uint32_t sK[Q32_NB][IDX_DIM / 4];          //  4,096 B (packed e4m3x4, XOR-swizzled by (r & 7) << 2)
        float red[IDX_HEADS][Q32_QT][Q32_NB + 8];  // 20,480 B (epilogue: stride 40, 0-way STS.64)
    } u;
    float sKScale[Q32_NB];                         //    128 B (per-block E4M3 dequant scale = amax / 448.0f)
};

template <bool POOLED_FP16, bool POOLED_FP8 = false>
__global__ void __launch_bounds__(128, 3)
block_scores_tc_q32_fp8_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                               const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                               float* __restrict__ out) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcQ32Fp8 S;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * Q32_QT;
    const int64_t b_first = (int64_t) blockIdx.y * Q32_ITER * Q32_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq[2][4][4];
    float q_scale[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float4* qa4 = reinterpret_cast<const float4*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float4* qb4 = reinterpret_cast<const float4*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        float amax_a = 0.0f, amax_b = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (ra) {
                const float4 v0 = qa4[8 * s + tig];
                const float4 v1 = qa4[8 * s + 4 + tig];
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            if (rb) {
                const float4 v0 = qb4[8 * s + tig];
                const float4 v1 = qb4[8 * s + 4 + tig];
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
        }
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
        const float inv_a = (amax_a > 1e-35f) ? (448.0f / amax_a) : 0.0f;
        const float inv_b = (amax_b > 1e-35f) ? (448.0f / amax_b) : 0.0f;
        q_scale[m][0] = (amax_a > 1e-35f) ? (amax_a * (1.0f / 448.0f)) : 0.0f;
        q_scale[m][1] = (amax_b > 1e-35f) ? (amax_b * (1.0f / 448.0f)) : 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 va0 = ra ? qa4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb0 = rb ? qb4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 va1 = ra ? qa4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb1 = rb ? qb4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            aq[m][s][0] = pack_e4m3x4(va0.x * inv_a, va0.y * inv_a, va0.z * inv_a, va0.w * inv_a);
            aq[m][s][1] = pack_e4m3x4(vb0.x * inv_b, vb0.y * inv_b, vb0.z * inv_b, vb0.w * inv_b);
            aq[m][s][2] = pack_e4m3x4(va1.x * inv_a, va1.y * inv_a, va1.z * inv_a, va1.w * inv_a);
            aq[m][s][3] = pack_e4m3x4(vb1.x * inv_b, vb1.y * inv_b, vb1.z * inv_b, vb1.w * inv_b);
        }
    }

    const int kr = t >> 2, kq = t & 3;
    const int kswz = (kr & 7) << 2;
    const float qs0a = q_scale[0][0], qs0b = q_scale[0][1];
    const float qs1a = q_scale[1][0], qs1b = q_scale[1][1];

    for (int it = 0; it < Q32_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * Q32_ITER + it) * Q32_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
        {
            const bool valid_k = (b0 + kr) < b_lim;
            const size_t kbase = (size_t) (b0 + kr) * (IDX_DIM / 4);
            if constexpr (POOLED_FP8) {
                const uint32_t* kbase32 = reinterpret_cast<const uint32_t*>(pooled) + kbase;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    S.u.sK[kr][(8 * s + kq) ^ kswz]     = valid_k ? kbase32[8 * s + kq]     : 0u;
                    S.u.sK[kr][(8 * s + 4 + kq) ^ kswz] = valid_k ? kbase32[8 * s + 4 + kq] : 0u;
                }
            } else {
                float4 kv0[4], kv1[4];
                float amax_k = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    kv0[s] = valid_k ? load_pooled_f4<POOLED_FP16>(pooled, kbase + 8 * s + kq)     : make_float4(0.f, 0.f, 0.f, 0.f);
                    kv1[s] = valid_k ? load_pooled_f4<POOLED_FP16>(pooled, kbase + 8 * s + 4 + kq) : make_float4(0.f, 0.f, 0.f, 0.f);
                    amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv0[s].x), fabsf(kv0[s].y)), fmaxf(fabsf(kv0[s].z), fabsf(kv0[s].w))));
                    amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv1[s].x), fabsf(kv1[s].y)), fmaxf(fabsf(kv1[s].z), fabsf(kv1[s].w))));
                }
                amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 1));
                amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 2));
                const float inv_k = (amax_k > 1e-35f) ? (448.0f / amax_k) : 0.0f;
                if (kq == 0) S.sKScale[kr] = (amax_k > 1e-35f) ? (amax_k * (1.0f / 448.0f)) : 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    S.u.sK[kr][(8 * s + kq) ^ kswz]     = pack_e4m3x4(kv0[s].x * inv_k, kv0[s].y * inv_k, kv0[s].z * inv_k, kv0[s].w * inv_k);
                    S.u.sK[kr][(8 * s + 4 + kq) ^ kswz] = pack_e4m3x4(kv1[s].x * inv_k, kv1[s].y * inv_k, kv1[s].z * inv_k, kv1[s].w * inv_k);
                }
            }
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int swz = gid << 2;
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* krow = &S.u.sK[n * 8 + gid][0];
                const uint32_t k0 = krow[c0], k1 = krow[c1];
                mma_e4m3_k32(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_e4m3_k32(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float ks0 = POOLED_FP8 ? 1.0f : S.sKScale[c];
            const float ks1 = POOLED_FP8 ? 1.0f : S.sKScale[c + 1];
            *reinterpret_cast<float2*>(&S.u.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f) * (qs0a * ks0),
                            fmaxf(acc0[n][1], 0.0f) * (qs0a * ks1));
            *reinterpret_cast<float2*>(&S.u.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f) * (qs0b * ks0),
                            fmaxf(acc0[n][3], 0.0f) * (qs0b * ks1));
            *reinterpret_cast<float2*>(&S.u.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f) * (qs1a * ks0),
                            fmaxf(acc1[n][1], 0.0f) * (qs1a * ks1));
            *reinterpret_cast<float2*>(&S.u.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f) * (qs1b * ks0),
                            fmaxf(acc1[n][3], 0.0f) * (qs1b * ks1));
        }
        __syncthreads();
        for (int e = t; e < Q32_QT * Q32_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += S.u.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

// Opt-in 32-query INT8 Tensor Core QSA indexer scorer (STRATA_QWEN4_QSA_IDX_I8=1, sm_80+):
// Runs full-rate mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 on both Ampere (284 TOPS vs 71 TF HMMA.F32 = 4.0x)
// and Ada (660.6 TOPS vs 330.3 TF FP8 QMMA = 2.0x), 4 K-steps per D=128 with exact int32 accumulation (zero overflow:
// 128 * 127 * 127 = 2,064,512 << INT32_MAX), per-row symmetric INT8 scaling (amax/127), 0-way XOR-swizzled 4 KiB sK
// unioned with 20 KiB epilogue red (20,608 B SMEM, STACK:0 LOCAL:0 on sm_86 and sm_89).
#if STRATA_SEL_SM80
__device__ __forceinline__ uint32_t pack_s8x4_q32(float f0, float f1, float f2, float f3) {
    auto c8 = [](int v) -> uint32_t { return static_cast<uint32_t>(v < -127 ? -127 : (v > 127 ? 127 : v)) & 0xffu; };
    const uint32_t b0 = c8(__float2int_rn(f0)), b1 = c8(__float2int_rn(f1));
    const uint32_t b2 = c8(__float2int_rn(f2)), b3 = c8(__float2int_rn(f3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void mma_s8_k32(int32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

template <bool POOLED_FP16, bool POOLED_FP8 = false>
__global__ void __launch_bounds__(128, 3)
block_scores_tc_q32_i8_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                              float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcQ32Fp8 S;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * Q32_QT;
    const int64_t b_first = (int64_t) blockIdx.y * Q32_ITER * Q32_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    uint32_t aq[2][4][4];
    float q_scale[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float4* qa4 = reinterpret_cast<const float4*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float4* qb4 = reinterpret_cast<const float4*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        float amax_a = 0.0f, amax_b = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (ra) {
                const float4 v0 = qa4[8 * s + tig];
                const float4 v1 = qa4[8 * s + 4 + tig];
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            if (rb) {
                const float4 v0 = qb4[8 * s + tig];
                const float4 v1 = qb4[8 * s + 4 + tig];
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
        }
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
        const float inv_a = (amax_a > 1e-35f) ? (127.0f / amax_a) : 0.0f;
        const float inv_b = (amax_b > 1e-35f) ? (127.0f / amax_b) : 0.0f;
        q_scale[m][0] = (amax_a > 1e-35f) ? (amax_a * (1.0f / 127.0f)) : 0.0f;
        q_scale[m][1] = (amax_b > 1e-35f) ? (amax_b * (1.0f / 127.0f)) : 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 va0 = ra ? qa4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb0 = rb ? qb4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 va1 = ra ? qa4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb1 = rb ? qb4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            aq[m][s][0] = pack_s8x4_q32(va0.x * inv_a, va0.y * inv_a, va0.z * inv_a, va0.w * inv_a);
            aq[m][s][1] = pack_s8x4_q32(vb0.x * inv_b, vb0.y * inv_b, vb0.z * inv_b, vb0.w * inv_b);
            aq[m][s][2] = pack_s8x4_q32(va1.x * inv_a, va1.y * inv_a, va1.z * inv_a, va1.w * inv_a);
            aq[m][s][3] = pack_s8x4_q32(vb1.x * inv_b, vb1.y * inv_b, vb1.z * inv_b, vb1.w * inv_b);
        }
    }

    const int kr = t >> 2, kq = t & 3;
    const int kswz = (kr & 7) << 2;
    const float qs0a = q_scale[0][0], qs0b = q_scale[0][1];
    const float qs1a = q_scale[1][0], qs1b = q_scale[1][1];

    for (int it = 0; it < Q32_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * Q32_ITER + it) * Q32_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
        {
            const bool valid_k = (b0 + kr) < b_lim;
            const size_t kbase = (size_t) (b0 + kr) * (IDX_DIM / 4);
            float4 kv0[4], kv1[4];
            float amax_k = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                kv0[s] = valid_k ? load_pooled_f4<POOLED_FP16, POOLED_FP8>(pooled, kbase + 8 * s + kq)     : make_float4(0.f, 0.f, 0.f, 0.f);
                kv1[s] = valid_k ? load_pooled_f4<POOLED_FP16, POOLED_FP8>(pooled, kbase + 8 * s + 4 + kq) : make_float4(0.f, 0.f, 0.f, 0.f);
                amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv0[s].x), fabsf(kv0[s].y)), fmaxf(fabsf(kv0[s].z), fabsf(kv0[s].w))));
                amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv1[s].x), fabsf(kv1[s].y)), fmaxf(fabsf(kv1[s].z), fabsf(kv1[s].w))));
            }
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 1));
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 2));
            const float inv_k = (amax_k > 1e-35f) ? (127.0f / amax_k) : 0.0f;
            if (kq == 0) S.sKScale[kr] = (amax_k > 1e-35f) ? (amax_k * (1.0f / 127.0f)) : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                S.u.sK[kr][(8 * s + kq) ^ kswz]     = pack_s8x4_q32(kv0[s].x * inv_k, kv0[s].y * inv_k, kv0[s].z * inv_k, kv0[s].w * inv_k);
                S.u.sK[kr][(8 * s + 4 + kq) ^ kswz] = pack_s8x4_q32(kv1[s].x * inv_k, kv1[s].y * inv_k, kv1[s].z * inv_k, kv1[s].w * inv_k);
            }
        }
        __syncthreads();
        int32_t acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int swz = gid << 2;
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* krow = &S.u.sK[n * 8 + gid][0];
                const uint32_t k0 = krow[c0], k1 = krow[c1];
                mma_s8_k32(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_s8_k32(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float ks0 = S.sKScale[c];
            const float ks1 = S.sKScale[c + 1];
            *reinterpret_cast<float2*>(&S.u.red[h][gid][c]) =
                make_float2(static_cast<float>(acc0[n][0] > 0 ? acc0[n][0] : 0) * (qs0a * ks0),
                            static_cast<float>(acc0[n][1] > 0 ? acc0[n][1] : 0) * (qs0a * ks1));
            *reinterpret_cast<float2*>(&S.u.red[h][gid + 8][c]) =
                make_float2(static_cast<float>(acc0[n][2] > 0 ? acc0[n][2] : 0) * (qs0b * ks0),
                            static_cast<float>(acc0[n][3] > 0 ? acc0[n][3] : 0) * (qs0b * ks1));
            *reinterpret_cast<float2*>(&S.u.red[h][16 + gid][c]) =
                make_float2(static_cast<float>(acc1[n][0] > 0 ? acc1[n][0] : 0) * (qs1a * ks0),
                            static_cast<float>(acc1[n][1] > 0 ? acc1[n][1] : 0) * (qs1a * ks1));
            *reinterpret_cast<float2*>(&S.u.red[h][16 + gid + 8][c]) =
                make_float2(static_cast<float>(acc1[n][2] > 0 ? acc1[n][2] : 0) * (qs1b * ks0),
                            static_cast<float>(acc1[n][3] > 0 ? acc1[n][3] : 0) * (qs1b * ks1));
        }
        __syncthreads();
        for (int e = t; e < Q32_QT * Q32_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += S.u.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

inline bool qsa_idx_q32_i8_enabled() {
    const char* q4 = std::getenv("STRATA_Q4_OPT");
    if (q4 != nullptr && q4[0] == '0') return false;
    const char* v = std::getenv("STRATA_QWEN4_QSA_IDX_I8");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
#endif   // STRATA_Q4_OPT
#endif   // !__HIPCC__

#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t nq,
                                                              int64_t max_blocks, int64_t reach,
                                                              float* __restrict__ out) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#ifdef STRATA_Q4_OPT
            if (b0 + r < hi_nbid) v = load_pooled_f4<FP16, FP8>(pooled, (size_t) (b0 + r) * (IDX_DIM / 4) + c);
#else
            if (b0 + r < hi_nbid) v = load_pooled_f4<FP16>(pooled, (size_t) (b0 + r) * (IDX_DIM / 4) + c);
#endif
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

#if defined(__HIPCC__)
// ---- gfx12 (RDNA4: gfx1200 / gfx1201) scorer on v_wmma_f32_16x16x16_bf16 (wave32).  Same GEMM as above: for a tile of 16
// queries, every block's score is sum over the 4 indexer heads of relu(q_h . k), K = 128.  FP32-level accuracy from a
// three-way bf16 split of both operands (x = hi + mid + lo EXACTLY - the top 8, next 8 and last 8 bits of the fp32
// mantissa, so bf16's fp32-sized exponent range needs no scaling) and the six products of order <= 2, smallest first;
// like the TF32 kernel it sums in another order than the warp kernel (not bitwise).  The tail block n_bid is the warp
// kernel's arithmetic (block_scores_tail_kernel).
//   D = A x B with A = 16 key blocks (row l%16 of a lane, k = 8*(l/16)+i), B = 16 queries (column l%16, same k):
//   a lane ends up with 8 consecutive blocks of ONE query, written as one run.  No LDS for keys: a lane reads its
//   32-byte slice of the key row from global (the 16 query tiles of a launch re-read them from L2); the queries are
//   split once per CTA into LDS.
// gfx11 (RDNA3 / RDNA3.5) has the same instruction with another fragment layout: a lane holds all 16 k of its row
// (A) or column (B) - lanes 16..31 repeat lanes 0..15 - and D[2i + l/16][l%16]; SEL_KL is the k per lane, SEL_KOFF(g)
// the first, SEL_ROW(i, g) the D row of element i.  Same products, same order per element as on gfx12.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_SEL_GFX12 1
#define STRATA_SEL_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 1
#else
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 0
#endif
#if STRATA_SEL_GFX11
constexpr int SEL_KL = 16;
#define SEL_KOFF(g) 0
#define SEL_ROW(i, g) (2 * (i) + (g))
#else
constexpr int SEL_KL = 8;
#define SEL_KOFF(g) ((g) * 8)
#define SEL_ROW(i, g) ((g) * 8 + (i))
#endif
typedef short sel_s8 __attribute__((ext_vector_type(SEL_KL)));
typedef float sel_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t sel_u4 __attribute__((ext_vector_type(SEL_KL / 2)));
constexpr int WQT = 16;                    // queries per CTA (the N of one WMMA)
constexpr int WITER = 4;                   // key tiles per warp (the CTA covers 4 warps * WITER * 16 blocks)
constexpr int WQS = IDX_DIM + 8;           // bf16 elements per LDS row: 272 bytes, conflict-free 16-byte reads

__device__ __forceinline__ sel_f8 wmma_bf16(const sel_s8& a, const sel_s8& b, const sel_f8& c) {
#if STRATA_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif STRATA_SEL_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    __trap();
    return c;
#endif
}
// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)
__device__ __forceinline__ void split3(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = __float_as_uint(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);                   // exact
    mid = __float_as_uint(r1) & 0xffff0000u;
    lo = __float_as_uint(r1 - __uint_as_float(mid)) & 0xffff0000u;   // exact: at most 8 significant bits left
}
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t a, uint32_t b) {   // low half = a's bf16, high half = b's
#if STRATA_SEL_GFX12 || STRATA_SEL_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

template <bool FP16 = false>
__global__ void __launch_bounds__(128) block_scores_wmma_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    __shared__ __align__(16) uint16_t sq[3][IDX_HEADS][WQT][WQS];   // hi / mid / lo, [head][query][dim]
    __shared__ int s_nbid[WQT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WQT;
    for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM)[h * (IDX_DIM / 4) + c];
        const float x[4] = {v.x, v.y, v.z, v.w};
        uint32_t hb[4], mb[4], lb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) split3(x[j], hb[j], mb[j], lb[j]);
        *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) = make_uint2(pack_bf16x2(hb[0], hb[1]), pack_bf16x2(hb[2], hb[3]));
        *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) = make_uint2(pack_bf16x2(mb[0], mb[1]), pack_bf16x2(mb[2], mb[3]));
        *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) = make_uint2(pack_bf16x2(lb[0], lb[1]), pack_bf16x2(lb[2], lb[3]));
    }
    if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < WQT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t qi = q0 + l16;
    const int nb_q = s_nbid[l16];
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;          // warp-uniform; later tiles start higher
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const size_t kp_f4 = (size_t) ((rv ? row : 0) * IDX_DIM + SEL_KOFF(g)) / 4;
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept apart and added once at the end: a
        // correction summed into the big accumulator is rounded to ITS ulp at every one of the 48 steps (measured: 8e-7
        // of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float x[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL / 4; ++j) {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (rv) kv = load_pooled_f4<FP16>(pooled, kp_f4 + kk * 4 + j);
                x[4 * j] = kv.x; x[4 * j + 1] = kv.y; x[4 * j + 2] = kv.z; x[4 * j + 3] = kv.w;
            }
            uint32_t hb[SEL_KL], mb[SEL_KL], lb[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL; ++j) split3(x[j], hb[j], mb[j], lb[j]);
            sel_u4 ah, am, al;
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) {
                ah[j] = pack_bf16x2(hb[2 * j], hb[2 * j + 1]);
                am[j] = pack_bf16x2(mb[2 * j], mb[2 * j + 1]);
                al[j] = pack_bf16x2(lb[2 * j], lb[2 * j + 1]);
            }
            const sel_s8 Ah = __builtin_bit_cast(sel_s8, ah), Am = __builtin_bit_cast(sel_s8, am),
                         Al = __builtin_bit_cast(sel_s8, al);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8 Bh = *reinterpret_cast<const sel_s8*>(&sq[0][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bm = *reinterpret_cast<const sel_s8*>(&sq[1][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bl = *reinterpret_cast<const sel_s8*>(&sq[2][h][l16][kk * 16 + SEL_KOFF(g)]);
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane: query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}


// ---- R9700 (gfx1201, STRATA_R9700_Q4=1): FP16 WMMA block scorers (32,768 B LDS -> 2 CTAs/CU!) ----
// 1-slice FP16 WMMA: WQT=32 (8 waves = 2 Q-tiles x 4 B-tiles), 1 WMMA vs 6 BF16 WMMAs (6x less compute!),
// 0-bank-conflict XOR-swizzled sq[4][32][128] (exact 32,768 B, register-only nb_q/hi_nbid via warp shuffle!).
// 2-slice FP16 WMMA (exact mode / fallback): WQT=16 (4 waves), hi+lo FP16 (21-bit FP32-exact), 3 WMMAs, exact 32,768 B LDS.
typedef _Float16 sel_h8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ sel_f8 wmma_f16(const sel_h8& a, const sel_h8& b, const sel_f8& c) {
#if STRATA_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __trap();
    return c;
#endif
}

constexpr int WQT_R97 = 32;
constexpr int WITER_R97 = 8;

__global__ void __launch_bounds__(256) pooled_to_f16_r9700_kernel(
    const float* __restrict__ pooled, _Float16* __restrict__ dst, int64_t n_vec8) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec8) return;
    const float4* sp = reinterpret_cast<const float4*>(pooled) + 2 * i;
    const float4 v0 = sp[0], v1 = sp[1];
    sel_h8 hv;
    hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
    hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
    hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
    hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
    hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
    hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
    hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
    hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
    reinterpret_cast<sel_h8*>(dst)[i] = hv;
}

__global__ void __launch_bounds__(256, 2) block_scores_wmma_f16_r9700_kernel(
    const _Float16* __restrict__ pooled_f16, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
    float* __restrict__ out) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

    for (int i = t; i < WQT_R97 * IDX_HEADS * (IDX_DIM / 8); i += 256) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        sel_h8 hv;
        hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
        hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
        hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
        hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
        hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
        hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
        hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
        hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
        *reinterpret_cast<sel_h8*>(&sq[h][qr][(c8 ^ (qr & 7)) * 8]) = hv;
    }
    __syncthreads();

    // Every warp covers ALL 32 queries (2 Q-tiles) against its own 16-block tile -> 2x reuse of every Bh_k global load!
    const int64_t qi_l = q0 + lane;
    const int nb_ql = qi_l < nq ? steps[qi_l * kStepCount + kStepNBid] : 0;
    int hi_nbid = nb_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    if (hi_nbid <= 0) return;

    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const _Float16* kp = pooled_f16 + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc1[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        const sel_h8 Bh_zero = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
        sel_h8 Bh_cur = rv ? *reinterpret_cast<const sel_h8*>(kp) : Bh_zero;
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            const sel_h8 Bh_k = Bh_cur;
            if (kk + 1 < IDX_DIM / 16) Bh_cur = rv ? *reinterpret_cast<const sel_h8*>(kp + (kk + 1) * 16) : Bh_zero;
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah0 = *reinterpret_cast<const sel_h8*>(&sq[h][l16][c8]);
                acc0[h] = wmma_f16(Ah0, Bh_k, acc0[h]);
                if (has_q1) {
                    const sel_h8 Ah1 = *reinterpret_cast<const sel_h8*>(&sq[h][16 + l16][c8]);
                    acc1[h] = wmma_f16(Ah1, Bh_k, acc1[h]);
                }
            }
        }
        const int64_t b = b0 + l16;
        if (b < max_blocks && b < hi_nbid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int nb0 = __shfl_sync(0xffffffffu, nb_ql, 8 * g + i);
                const int64_t qi0 = q0 + 8 * g + i;
                if (qi0 < nq && b < nb0) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc0[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi0 * max_blocks + b] = score;
                }
            }
            if (has_q1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int nb1 = __shfl_sync(0xffffffffu, nb_ql, 16 + 8 * g + i);
                    const int64_t qi1 = q0 + 16 + 8 * g + i;
                    if (qi1 < nq && b < nb1) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < IDX_HEADS; ++h) {
                            const float d = acc1[h][i];
                            score += d > 0.0f ? d : 0.0f;
                        }
                        out[qi1 * max_blocks + b] = score;
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#endif
}

__global__ void __launch_bounds__(128, 2) block_scores_wmma_f16_2s_r9700_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
    float* __restrict__ out) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[2][IDX_HEADS][WQT][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT;

    for (int i = t; i < WQT * IDX_HEADS * (IDX_DIM / 8); i += 128) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        const float xf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        sel_h8 hi_v, lo_v;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xc = fminf(fmaxf(xf[j], -65504.f), 65504.f);
            const _Float16 h0 = (_Float16) xc;
            hi_v[j] = h0;
            lo_v[j] = (_Float16) (xc - (float) h0);
        }
        const int off = (c8 ^ (qr & 7)) * 8;
        *reinterpret_cast<sel_h8*>(&sq[0][h][qr][off]) = hi_v;
        *reinterpret_cast<sel_h8*>(&sq[1][h][qr][off]) = lo_v;
    }
    __syncthreads();

    const int64_t qi_l = q0 + l16;
    const int nb_ql = qi_l < nq ? steps[qi_l * kStepCount + kStepNBid] : 0;
    int hi_nbid = nb_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    if (hi_nbid <= 0) return;

    int nb_m[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) nb_m[i] = __shfl_sync(0xffffffffu, nb_ql, 8 * g + i);

    const int l16_swz = l16 & 7;
    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float4 k0 = make_float4(0.f, 0.f, 0.f, 0.f), k1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (rv) {
                const float4* kp4 = reinterpret_cast<const float4*>(kp + kk * 16);
                k0 = kp4[0];
                k1 = kp4[1];
            }
            const float kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            sel_h8 Bh_k, Bl_k;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float kc = fminf(fmaxf(kf[j], -65504.f), 65504.f);
                const _Float16 h0 = (_Float16) kc;
                Bh_k[j] = h0;
                Bl_k[j] = (_Float16) (kc - (float) h0);
            }
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah_q = *reinterpret_cast<const sel_h8*>(&sq[0][h][l16][c8]);
                const sel_h8 Al_q = *reinterpret_cast<const sel_h8*>(&sq[1][h][l16][c8]);
                cor[h] = wmma_f16(Al_q, Bh_k, cor[h]);
                cor[h] = wmma_f16(Ah_q, Bl_k, cor[h]);
                acc[h] = wmma_f16(Ah_q, Bh_k, acc[h]);
            }
        }
        const int64_t b = b0 + l16;
        if (b < max_blocks && b < hi_nbid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t qi = q0 + 8 * g + i;
                if (qi >= nq || b >= nb_m[i]) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
#else
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#endif
}

// the WMMA kernel needs gfx12 (gfx1200/gfx1201) or gfx11 (gfx110x/gfx115x: the other fragment layout) code objects
bool sel_gfx12_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
                    strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)))
                      ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}

// RDNA2 (gfx1030-gfx1036): the FP32 tiled scorer's tiling measured there
bool sel_gfx103_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}
#endif  // __HIPCC__

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
#ifdef STRATA_Q4_OPT
        float d = qsa_dot4_fma(k4, q4);
#else
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the block scores as an FP32 tiled GEMM for cards without a matrix-core scorer (CUDA below sm_80; HIP, opt-in):
// rows (query, indexer head) x columns (blocks), K = 128 through shared memory, 2 queries x 4 heads x TN blocks per
// thread, relu per head summed in registers.  The warp kernel spends 5 shuffles per 4 products and reached ~1 TFLOPS
// on an RTX 2080 Ti; this one ~6.9 (256 queries: 4.5x at 4K, 6.8x at 120K-250K).  FP32 like the warp kernel in another
// summation order, so not bitwise (as the tensor-core scorer).  Blocks < n_bid only; the tail block is
// block_scores_tail_kernel's.
//
// The tiling (QT queries and NB blocks per CTA, KC of K per shared-memory pass, TN blocks per thread) only decides
// which thread computes which score: every score is still the fmaf chain over k = 0..127 in order and the same relu sum
// over the heads, so every tiling gives the same bytes (an RX 6900 XT, qsa_select_bench at 32K and 128K, 14 tilings,
// also with 60 and 72 of its 80 CUs: all byte-identical).  CUDA keeps the tiling it was written with (32/64/32/4);
// gfx103x runs 32/128/16/8, 15% faster there at 128K (0.695 -> 0.587 ms per 256 queries).
template <int QT, int NB, int KC, int TN, bool FP16 = false>
__global__ void __launch_bounds__(256) block_scores_simt_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    constexpr int ROWS = QT * IDX_HEADS, QS = ROWS + 4, KS = NB + 4, CX = NB / TN;
    static_assert((ROWS / 8) * CX == 256, "256 threads, 8 rows (2 queries x 4 heads) each");
    static_assert(TN % 4 == 0 && KC % 4 == 0 && IDX_DIM % KC == 0, "float4 loads");
    __shared__ __align__(16) float Qs[KC][QS];
    __shared__ __align__(16) float Ks[KC][KS];
    const int64_t q0 = (int64_t) blockIdx.y * QT, b0 = (int64_t) blockIdx.x * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;   // n_bid rises with the position
    const int tid = threadIdx.x, tx = tid % CX, ty = tid / CX;
    float acc[8][TN] = {};
    for (int kc = 0; kc < IDX_DIM; kc += KC) {
        for (int idx = tid; idx < ROWS * (KC / 4); idx += 256) {   // the query rows: ROWS x KC/4 float4
            const int r = idx / (KC / 4), k4 = idx % (KC / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                v = *reinterpret_cast<const float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + kc + k4 * 4);
            Qs[k4 * 4 + 0][r] = v.x; Qs[k4 * 4 + 1][r] = v.y; Qs[k4 * 4 + 2][r] = v.z; Qs[k4 * 4 + 3][r] = v.w;
        }
        for (int idx = tid; idx < NB * (KC / 4); idx += 256) {   // the pooled keys: NB x KC/4 float4
            const int c = idx / (KC / 4), k4 = idx % (KC / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach) v = load_pooled_f4<FP16>(pooled, (size_t) ((b0 + c) * IDX_DIM + kc) / 4 + k4);
            Ks[k4 * 4 + 0][c] = v.x; Ks[k4 * 4 + 1][c] = v.y; Ks[k4 * 4 + 2][c] = v.z; Ks[k4 * 4 + 3][c] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < KC; ++k) {
            float qr[8], kr[TN];
            *reinterpret_cast<float4*>(&qr[0]) = *reinterpret_cast<const float4*>(&Qs[k][ty * 8]);
            *reinterpret_cast<float4*>(&qr[4]) = *reinterpret_cast<const float4*>(&Qs[k][ty * 8 + 4]);
#pragma unroll
            for (int t = 0; t < TN; t += 4)
                *reinterpret_cast<float4*>(&kr[t]) = *reinterpret_cast<const float4*>(&Ks[k][tx * TN + t]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t q = q0 + ty * 2 + i;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int64_t b = b0 + tx * TN + j;
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc[i * 4 + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}

// The FP32 tiled scores and the tail block; false when the grid does not fit.  `rdna2_tiles`: gfx103x's tiling.
template <bool FP16 = false>
static bool block_scores_simt(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                              int64_t nq, int64_t max_blocks, int64_t reach, float* scores, cudaStream_t stream,
                              bool rdna2_tiles) {
    const int64_t qt = 32, nb = rdna2_tiles ? 128 : 64;
    const dim3 grid((unsigned) ((reach + nb - 1) / nb), (unsigned) ((nq + qt - 1) / qt));
    if (grid.y > 65535) return false;
    if (rdna2_tiles)
        block_scores_simt_kernel<32, 128, 16, 8, FP16><<<grid, 256, 0, stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else
        block_scores_simt_kernel<32, 64, 32, 4, FP16><<<grid, 256, 0, stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// block_scores_simt_kernel with larger tiles (QT queries x NB blocks, RI x CJ products per thread) and the next K
// chunk's loads in registers while the current one is used.  Every (row, block) dot is the same fmaf chain over
// k = 0..127 from 0, and the relu sum over the heads in the same order: the same bits as block_scores_simt_kernel.
// STRATA_SELECT_SIMT=2.
constexpr int S2_KC = 32;
template <int QT, int NB, bool FP16 = false>
__global__ void __launch_bounds__(256, 1) block_scores_simt2_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    constexpr int ROWS = QT * IDX_HEADS, RI = ROWS / 16, CJ = NB / 16, QS = ROWS + 4, KS = NB + 4;
    constexpr int QL = ROWS * S2_KC / 4 / 256, KL = NB * S2_KC / 4 / 256;   // float4 loads per thread
    static_assert(RI % 4 == 0 && CJ % 4 == 0 && QL >= 1 && KL >= 1, "tile");
    __shared__ __align__(16) float Qs[S2_KC][QS];
    __shared__ __align__(16) float Ks[S2_KC][KS];
    const int64_t q0 = (int64_t) blockIdx.y * QT, b0 = (int64_t) blockIdx.x * NB;
    const int64_t qlast = (q0 + QT < nq ? q0 + QT : nq) - 1;
    if (b0 >= steps[qlast * kStepCount + kStepNBid]) return;   // n_bid rises with the position
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    float acc[RI][CJ];
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < CJ; ++j) acc[i][j] = 0.0f;
    float4 qv[QL], kv[KL];
    auto load = [&](int kc) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            qv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q0 + (r >> 2) < nq)
                qv[i] = *reinterpret_cast<const float4*>(q_idx + (q0 * IDX_HEADS + r) * IDX_DIM + kc + k4 * 4);
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            kv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + c < reach) kv[i] = load_pooled_f4<FP16>(pooled, (size_t) ((b0 + c) * IDX_DIM + kc) / 4 + k4);
        }
    };
    load(0);
#pragma unroll 1
    for (int kc = 0; kc < IDX_DIM; kc += S2_KC) {
#pragma unroll
        for (int i = 0; i < QL; ++i) {
            const int idx = tid + i * 256, r = idx >> 3, k4 = idx & 7;
            Qs[k4 * 4 + 0][r] = qv[i].x; Qs[k4 * 4 + 1][r] = qv[i].y; Qs[k4 * 4 + 2][r] = qv[i].z; Qs[k4 * 4 + 3][r] = qv[i].w;
        }
#pragma unroll
        for (int i = 0; i < KL; ++i) {
            const int idx = tid + i * 256, c = idx >> 3, k4 = idx & 7;
            Ks[k4 * 4 + 0][c] = kv[i].x; Ks[k4 * 4 + 1][c] = kv[i].y; Ks[k4 * 4 + 2][c] = kv[i].z; Ks[k4 * 4 + 3][c] = kv[i].w;
        }
        __syncthreads();
        if (kc + S2_KC < IDX_DIM) load(kc + S2_KC);   // in flight during this chunk's products
#pragma unroll 4
        for (int k = 0; k < S2_KC; ++k) {
            float qr[RI], kr[CJ];
#pragma unroll
            for (int m = 0; m < RI / 4; ++m) {
                const float4 a = *reinterpret_cast<const float4*>(&Qs[k][ty * RI + 4 * m]);
                qr[4 * m] = a.x; qr[4 * m + 1] = a.y; qr[4 * m + 2] = a.z; qr[4 * m + 3] = a.w;
            }
#pragma unroll
            for (int g = 0; g < CJ / 4; ++g) {
                const float4 b = *reinterpret_cast<const float4*>(&Ks[k][g * 64 + tx * 4]);
                kr[4 * g] = b.x; kr[4 * g + 1] = b.y; kr[4 * g + 2] = b.z; kr[4 * g + 3] = b.w;
            }
#pragma unroll
            for (int i = 0; i < RI; ++i)
#pragma unroll
                for (int j = 0; j < CJ; ++j) acc[i][j] = fmaf(qr[i], kr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int qi = 0; qi < RI / 4; ++qi) {
        const int64_t q = q0 + ty * (RI / 4) + qi;
        if (q >= nq) continue;
        const int64_t n_bid = steps[q * kStepCount + kStepNBid];
#pragma unroll
        for (int j = 0; j < CJ; ++j) {
            const int64_t b = b0 + (j >> 2) * 64 + tx * 4 + (j & 3);
            if (b >= n_bid || b >= max_blocks) continue;
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc[qi * 4 + h][j];
                sc += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = sc;
        }
    }
}

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;
#if defined(__HIPCC__)
// AMD (RDNA, wave32): a 1,024-thread block may use 192 VGPRs per lane, so the keys of 66 blocks per thread fit - contexts
// up to 4 * 1024 * 66 = 270,336 cells (the 262,144 --max-context) keep the register kernel. NVIDIA's 64 registers per
// thread at 1,024 threads allow only TK_PER.
constexpr int TK_PER_MAX = 66;
#else
constexpr int TK_PER_MAX = TK_PER;
#endif

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids,
                                                              float tau_prune = 0.0f,
                                                              const BatchStepMeta* __restrict__ meta = nullptr) {
    if (meta != nullptr && (int) blockIdx.x >= meta->active_S) return;
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    __shared__ float s_max_score;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;

    if (tau_prune > 0.0f) {
        float my_max = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b < b1 && b < n_bid) {
                const float s = sc[b];
                if (s > my_max) my_max = s;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, my_max, o);
            if (other > my_max) my_max = other;
        }
        if (lane == 0) hist[warp][0] = __float_as_int(my_max);
        __syncthreads();
        if (t < 32) {
            float wm = (t < TK_T / 32) ? __int_as_float(hist[t][0]) : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, wm, o);
                if (other > wm) wm = other;
            }
            if (t == 0) s_max_score = wm;
        }
        __syncthreads();
    } else {
        if (t == 0) s_max_score = 0.0f;
        __syncthreads();
    }
    const float tau_cut = (tau_prune > 0.0f && s_max_score > 0.0f) ? (s_max_score * tau_prune) : -1.0f;

    auto is_cold = [&](int64_t b) -> bool {
        if (tau_cut <= 0.0f || b >= n_bid) return false;
        if (b < 256) return false;
        return sc[b] < tau_cut;
    };
    auto weight = [&](int64_t b) -> int {
        if (is_cold(b)) return 0;
        return b < n_bid ? R : (int) (n_kv - n_bid * R);
    };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        // the digit: the first bin from the top where the count above reaches `width` (bin 0 when none of 255..1
        // does).  Threads 0-255 (warps 0-7) prefix-sum the 256 bins in descending order instead of one thread
        // walking them: the same digit and count above.
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
    __syncthreads();
    const int actual_sel = tot;
    if (actual_sel < width) {
        for (int64_t j = actual_sel + t; j < width; j += TK_T) {
            out[j] = -1;
        }
    }
}

// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
// campaign3: also compiled on HIP (gfx11: plain shared/atomic code, no sm_90 features; the dispatch still needs
// reach > fit, i.e. the deep contexts where the ref radix was the only option on AMD).
#if !defined(__HIPCC__)
// 512-thread warp-striped coalesced register top-k with __match_any_sync histogram dedup (100% bit-exact to
// block_topk_kernel): 16 KB SMEM histogram, 0 spills, 2-3 CTAs/SM for PER=8/16/24/32.
template <int PER, int MIN_BLK>
__global__ void __launch_bounds__(512, MIN_BLK)
block_topk_reg512_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                         int64_t cap, int32_t* __restrict__ ids) {
    constexpr int NT = 512;
    constexpr int NWARPS = NT / 32;
    __shared__ int hist[NWARPS][256];
    __shared__ int s_warp[33];
    __shared__ int s_eq[NWARPS];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += NT) out[j] = j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int nb = n_bid + 1;
    const int w_tail = n_kv - n_bid * R;
    const int per = (nb + NT - 1) / NT;
    const int w0 = warp * (32 * per);
    const int w1 = (w0 + 32 * per < nb) ? (w0 + 32 * per) : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        key[j] = (b < w1) ? order_key(sc[b]) : 0u;
    }
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int bin = lane; bin < 256; bin += 32) hist[warp][bin] = 0;
        __syncwarp();   // the zeroes land before any lane of this warp adds to hist[warp] (as block_topk_reg_kernel; __match_any_sync orders no memory)
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (w0 + j * 32 >= w1) break;
            const int b = w0 + j * 32 + lane;
            const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            const int bin = (w > 0 && (key[j] & hi_mask) == (prefix & hi_mask)) ? (int) ((key[j] >> shift) & 255u) : -1;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[warp][bin], __popc(same) * R);
            if (bin >= 0 && b == n_bid) atomicAdd(&hist[warp][bin], w_tail - R);
#else
            if (w > 0 && (key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255u], w);
#endif
        }
        __syncthreads();
        if (t < 256) {
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < NWARPS; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_warp[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < NWARPS; ++w2) {
            const int g2 = s_warp[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_warp[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_warp[warp], run_eq = s_eq[warp];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
        const int my_gt = (w && key[j] > thr) ? w : 0;
        const int my_eq = (w && key[j] == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = b * R + c;
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}
#endif   // !__HIPCC__ (block_topk_reg512_kernel)

// 2-pass coalesced float4 12-bit radix + SMEM candidate-resolve top-k (100% bit-exact to block_topk_kernel):
// Pass 0: aligned float4 LDG.E.128 stream into 4096-bin 12-bit histogram + parallel warp/block descending scan.
// Pass 1: L2-cached aligned float4 stream compacting >d0 and ==d0 into SMEM, pure-SMEM 20-bit threshold resolve,
// exact lowest-index tie-break, SMEM bitonic sort, and ascending emit. Exact streaming fallback on degenerate inputs.
constexpr int W2_T = 512;
constexpr int W2_WARPS = W2_T / 32;
constexpr int W2_BINS = 4096;
constexpr int W2_MAX_CAND = 2048;
constexpr int W2_MAX_WIN = 1024;

union W2Smem {
    int hist[W2_BINS];                 // 16,384 B (Pass 0)
    struct {
        uint32_t ckey[W2_MAX_CAND];    //  8,192 B (Pass 1+)
        int32_t  cidx[W2_MAX_CAND];    //  8,192 B (Pass 1+)
    } c;
};

__device__ __forceinline__ void w2_bitonic_sort_u32(uint32_t* arr, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = arr[i], b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(W2_T, 2)
block_topk_wide_v2_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                          int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) W2Smem U;
    __shared__ uint32_t s_win[W2_MAX_WIN];   //  4,096 B
    __shared__ int s_h2[256];                //  1,024 B
    __shared__ int s_wscan[W2_WARPS];        //     64 B
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += W2_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 2) & 3u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n4 = (nb_valid - lead) >> 2;
    const int64_t tail0 = lead + (n4 << 2);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);

#pragma unroll
    for (int i = t; i < W2_BINS; i += W2_T) U.hist[i] = 0;
    __syncthreads();

    int zcnt = 0;
    if (t < lead) {
        const float v = sc[t];
        if (v == 0.0f) zcnt += R;
        else atomicAdd(&U.hist[order_key(v) >> 20], R);
    }
    for (int64_t i = t; i < n4; i += W2_T) {
        const float4 v = sc4[i];
        if (v.x == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.x) >> 20], R);
        if (v.y == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.y) >> 20], R);
        if (v.z == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.z) >> 20], R);
        if (v.w == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.w) >> 20], R);
    }
    if (zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> 20], zcnt);
    if (tail0 + t < nb_valid) atomicAdd(&U.hist[order_key(sc[tail0 + t]) >> 20], R);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&U.hist[order_key(sc[n_bid]) >> 20], w_tail - R);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (W2_BINS - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == W2_T - 1)) {
        int cum = before_t;
        int found = base_desc - 7;
        int found_before = cum;
        int found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin;
                found_before = cum;
                found_cnt = cnt;
                break;
            }
            cum += cnt;
        }
        s_d0 = found;
        s_above0 = found_before;
        s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    bool fast_ok = (width <= 2048) && (eq0 <= W2_MAX_CAND * R);
    if (fast_ok) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; }
        __syncthreads();

        auto push_item = [&](int64_t b, float val) {
            const uint32_t k = order_key(val);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < W2_MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = (int32_t) b;
                }
            }
        };

        if (t < lead) push_item(t, sc[t]);
        for (int64_t i = t; i < n4; i += W2_T) {
            const float4 v = sc4[i];
            const int64_t b = lead + (i << 2);
            push_item(b + 0, v.x);
            push_item(b + 1, v.y);
            push_item(b + 2, v.z);
            push_item(b + 3, v.w);
        }
        if (tail0 + t < nb_valid) push_item(tail0 + t, sc[tail0 + t]);
        __syncthreads();

        const int n_cand = s_n_cand;
        if (n_cand <= W2_MAX_CAND && s_n_gt <= W2_MAX_WIN) {
            uint32_t prefix = d0 << 20;
            int above = above0;
            const int shifts[3] = {12, 4, 0};
            const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
            const uint32_t hi_masks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = shifts[pass];
                const uint32_t mk = masks[pass];
                const uint32_t hmk = hi_masks[pass];
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += W2_T) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], weight(U.c.cidx[i]));
                }
                __syncthreads();
                int rbin = 0, v = 0, sx = 0;
                if (t < 256) {
                    rbin = 255 - t;
                    v = s_h2[rbin];
                    sx = v;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int sy = __shfl_up_sync(0xffffffffu, sx, o);
                        if (lane >= o) sx += sy;
                    }
                    if (lane == 31) s_wscan[warp] = sx;
                }
                __syncthreads();
                if (t < 256) {
                    int inc = sx;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) {
                        if (w2 < warp) inc += s_wscan[w2];
                    }
                    const int bef = above + inc - v;
                    if (bef < width && (above + inc >= width || t == 255)) {
                        s_digit = rbin;
                        s_above = bef;
                    }
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
            }

            const uint32_t thr = prefix;
            const int eq_budget = width - above;
            for (int i = t; i < n_cand; i += W2_T) {
                const uint32_t k = U.c.ckey[i];
                if (k > thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) U.c.cidx[i] << 3) | (uint32_t) weight(U.c.cidx[i]);
                } else if (k == thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            __syncthreads();

            const int n_gt_all = s_n_gt;
            const int n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= W2_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    for (int i = t; i < n_cand; i += W2_T) {
                        if (U.c.ckey[i] == thr) {
                            const int32_t b = U.c.cidx[i];
                            const int w = weight(b);
                            const int tk = eq_budget < w ? eq_budget : w;
                            s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                        }
                    }
                    __syncthreads();
                    if (t == 0) s_n_gt = n_gt_all + 1;
                    __syncthreads();
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    if (t == 0) s_n_eq = 0;
                    __syncthreads();
                    for (int i = t; i < n_cand; i += W2_T) {
                        if (U.c.ckey[i] == thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            const int32_t b = U.c.cidx[i];
                            s_win[n_gt_all + p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                        }
                    }
                    __syncthreads();
                    int eq_p2 = 1;
                    while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += W2_T) {
                        U.c.ckey[i] = (i < n_eq_all) ? s_win[n_gt_all + i] : 0xffffffffu;
                    }
                    __syncthreads();
                    w2_bitonic_sort_u32(U.c.ckey, eq_p2, t, W2_T);
                    if (t == 0) {
                        int rem = eq_budget;
                        int added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t entry = U.c.ckey[i];
                            const int w = (int) (entry & 7u);
                            const int tk = rem < w ? rem : w;
                            s_win[n_gt_all + added] = (entry & ~7u) | (uint32_t) tk;
                            rem -= tk;
                            ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }

                const int n_win = s_n_gt;
                int win_p2 = 1;
                while (win_p2 < n_win) win_p2 <<= 1;
                if (win_p2 < 2) win_p2 = 2;
                for (int i = n_win + t; i < win_p2; i += W2_T) s_win[i] = 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32(s_win, win_p2, t, W2_T);

                int c0 = (t < n_win) ? (int) (s_win[t] & 7u) : 0;
                int c1 = (t + W2_T < n_win) ? (int) (s_win[t + W2_T] & 7u) : 0;
                int p0 = c0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, p0, o);
                    if (lane >= o) p0 += y;
                }
                if (lane == 31) s_wscan[warp] = p0;
                __syncthreads();
                int wp0 = 0;
#pragma unroll
                for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                    if (w2 < warp) wp0 += s_wscan[w2];
                }
                const int off0 = wp0 + p0 - c0;
                const int tot0 = wp0 + p0;
                if (t == W2_T - 1) s_above = tot0;
                __syncthreads();
                const int base1 = s_above;
                if (t < n_win) {
                    const int32_t b = (int32_t) (s_win[t] >> 3);
                    for (int c = 0; c < c0; ++c) out[off0 + c] = b * R + c;
                }
                if (n_win > W2_T) {
                    int p1 = c1;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p1, o);
                        if (lane >= o) p1 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p1;
                    __syncthreads();
                    int wp1 = 0;
#pragma unroll
                    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                        if (w2 < warp) wp1 += s_wscan[w2];
                    }
                    const int off1 = base1 + wp1 + p1 - c1;
                    if (t + W2_T < n_win) {
                        const int32_t b = (int32_t) (s_win[t + W2_T] >> 3);
                        for (int c = 0; c < c1; ++c) out[off1 + c] = b * R + c;
                    }
                }
                return;
            }
        }
    }

    // Exact streaming fallback for degenerate distributions
    uint32_t prefix = d0 << 20;
    int above = above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        __syncthreads();
        for (int64_t b = t; b < nb_valid; b += W2_T) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], weight(b));
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t per = (nb_valid + W2_T - 1) / W2_T;
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb_valid && b < w0 + 32 * per; b += 32) {
        const uint32_t k = order_key(sc[b]);
        const int w = weight(b);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_h2[warp] = gt; s_h2[32 + warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < W2_WARPS; ++w2) {
            const int g2 = s_h2[w2], e2 = s_h2[32 + w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_h2[w2] = sb;
            s_h2[32 + w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_h2[warp], run_eq = s_h2[32 + warp];
    for (int64_t r0 = w0; r0 < nb_valid && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb_valid ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in (STRATA_QSA_TOPK_REG_NOSPILL=1, default 0):
// Spill-free (STACK: 0, LOCAL: 0), compact-instruction, float4 (LDG.128) certified 1-pass sample-filter +
// pure-SMEM radix candidate-resolve top-k kernel with exact 12/13-bit radix & streaming fallback:
//   - RADIX_BITS=12, NT_BLOCK=256 (<= 135K): 4096 bins, 2048 cands, 21.6 KB SMEM -> 4 CTAs/SM
//   - RADIX_BITS=13, NT_BLOCK=512 (>  135K): 8192 bins, 4096 cands, 38.0 KB SMEM -> 2 CTAs/SM (66.7% occ)
// Reads the score row ONCE via aligned float4 (LDG.128) in the certified fast path across 32K/131K/512K+,
// supporting tau_prune and BatchStepMeta with exact bit-identical top-k cell IDs and lowest-index tie-breaking.
constexpr int NS_MAX_WIN = 1024;

template <int RADIX_BITS>
union NsSmemT {
    static constexpr int BINS = 1 << RADIX_BITS;
    static constexpr int MAX_CAND = BINS / 2;
    int hist[BINS];
    struct {
        uint32_t ckey[MAX_CAND];
        int32_t  cidx[MAX_CAND];
    } c;
};

__device__ __forceinline__ void ns_warp_hist_add(int* hist, int bin, int lane) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const unsigned same = __match_any_sync(0xffffffffu, bin);
    if (bin >= 0 && lane == __ffs(same) - 1) {
        atomicAdd(&hist[bin], __popc(same) * R);
    }
#else
    if (bin >= 0) atomicAdd(&hist[bin], R);
#endif
}

template <bool HAS_TAU, int RADIX_BITS, int NT_BLOCK>
__global__ void __launch_bounds__(NT_BLOCK, HAS_TAU ? ((NT_BLOCK == 256) ? 3 : 1) : ((NT_BLOCK == 256) ? 4 : 2))
block_topk_nospill_kernel(const float* __restrict__ scores,
                          const int32_t* __restrict__ steps, int64_t max_blocks,
                          int64_t cap, int32_t* __restrict__ ids,
                          float tau_prune = 0.0f,
                          const BatchStepMeta* __restrict__ meta = nullptr) {
    if (meta != nullptr && (int) blockIdx.x >= meta->active_S) return;

    constexpr int NWARPS = NT_BLOCK / 32;
    constexpr int BINS = 1 << RADIX_BITS;
    constexpr int MAX_CAND = BINS / 2;
    constexpr int TOP_SHIFT = 32 - RADIX_BITS;
    constexpr int BINS_PER_T = BINS / NT_BLOCK;
    static_assert(RADIX_BITS == 12 || RADIX_BITS == 13, "supports 12-bit or 13-bit top radix");
    static_assert(BINS % NT_BLOCK == 0, "bins must divide threads");

    __shared__ __align__(16) NsSmemT<RADIX_BITS> U;
    __shared__ uint32_t s_win[NS_MAX_WIN];   //  4,096 B
    __shared__ int s_h2[256];                //  1,024 B
    __shared__ int s_wscan[16];              //     64 B
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_eq_pos, s_digit, s_above;
    __shared__ float s_max_score;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;

    if (width <= 0) return;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += NT_BLOCK) out[j] = static_cast<int32_t>(j);
        return;
    }

    const float* sc = scores + qi * max_blocks;
    const int w_tail = static_cast<int>(n_kv - n_bid * R);

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = static_cast<int64_t>(((16u - static_cast<unsigned>(addr & 15u)) >> 2) & 3u);
    if (lead > n_bid) lead = n_bid;
    const int64_t n4 = (n_bid - lead) >> 2;
    const int64_t tail0 = lead + (n4 << 2);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);

    float tau_cut = -1.0f;
    if constexpr (HAS_TAU) {
        float my_max = 0.0f;
        if (t < lead) {
            const float s = sc[t];
            if (s > my_max) my_max = s;
        }
        for (int64_t i = t; i < n4; i += NT_BLOCK) {
            const float4 v = sc4[i];
            if (v.x > my_max) my_max = v.x;
            if (v.y > my_max) my_max = v.y;
            if (v.z > my_max) my_max = v.z;
            if (v.w > my_max) my_max = v.w;
        }
        if (tail0 + t < n_bid) {
            const float s = sc[tail0 + t];
            if (s > my_max) my_max = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, my_max, o);
            if (other > my_max) my_max = other;
        }
        if (lane == 0) s_wscan[warp] = __float_as_int(my_max);
        __syncthreads();
        if (warp == 0) {
            float wm = (lane < NWARPS) ? __int_as_float(s_wscan[lane]) : 0.0f;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, wm, o);
                if (other > wm) wm = other;
            }
            if (lane == 0) s_max_score = wm;
        }
        __syncthreads();
        if (s_max_score > 0.0f) tau_cut = s_max_score * tau_prune;
    }

    auto is_cold = [&](int64_t b, float val) -> bool {
        if constexpr (!HAS_TAU) {
            (void) b; (void) val;
            return false;
        } else {
            return (tau_cut > 0.0f && b < n_bid && b >= 256 && val < tau_cut);
        }
    };
    auto weight_of = [&](int64_t b, float val) -> int {
        if (is_cold(b, val)) return 0;
        return b < n_bid ? R : w_tail;
    };

    // Helper: emit sorted s_win[0 .. n_win - 1] in ascending cell order (and -1 tail if HAS_TAU).
    auto emit_winners = [&](int n_win) {
        int base_off = 0;
        if (n_win > 0) {
            if (n_win > 1) {
                int win_p2 = 1;
                while (win_p2 < n_win) win_p2 <<= 1;
                for (int i = n_win + t; i < win_p2; i += NT_BLOCK) s_win[i] = 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32(s_win, win_p2, t, NT_BLOCK);
            }
            for (int chunk = 0; chunk < n_win; chunk += NT_BLOCK) {
                const int idx = chunk + t;
                const uint32_t entry = (idx < n_win) ? s_win[idx] : 0u;
                const int c_cnt = (idx < n_win) ? static_cast<int>(entry & 7u) : 0;
                int p_sum = c_cnt;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, p_sum, o);
                    if (lane >= o) p_sum += y;
                }
                if (lane == 31) s_wscan[warp] = p_sum;
                __syncthreads();
                int wp = 0;
#pragma unroll
                for (int w2 = 0; w2 < NWARPS; ++w2) {
                    if (w2 < warp) wp += s_wscan[w2];
                }
                const int my_off = base_off + wp + p_sum - c_cnt;
                const int chunk_tot = base_off + wp + p_sum;
                if (idx < n_win) {
                    const int32_t bi = static_cast<int32_t>(entry >> 3);
                    for (int c = 0; c < c_cnt; ++c) out[my_off + c] = bi * R + c;
                }
                if (t == NT_BLOCK - 1) s_above = chunk_tot;
                __syncthreads();
                base_off = s_above;
            }
        }
        if constexpr (HAS_TAU) {
            if (base_off < width) {
                for (int j = base_off + t; j < width; j += NT_BLOCK) out[j] = -1;
            }
        }
    };

    // Certified 1-Pass Sample-Filter Fast Path (for large contexts >= 32K where width <= 2048):
    // Samples 1024 evenly spaced blocks to choose a safe lower bound lo_key, then streams sc ONCE via
    // aligned float4 (LDG.128) collecting all blocks with key >= lo_key into SMEM U.c.
    // Mathematical exactness certificate: if total weight(key >= lo_key) >= width AND count <= MAX_CAND,
    // then EVERY winning block and EVERY tie at thr is guaranteed inside U.c -> exact pure-SMEM 4-pass resolve!
    if (width <= 2048 && n_bid >= 16384) {
        constexpr int SAMP_N = 1024;
        const int64_t stride = n_bid / SAMP_N;
        for (int i = t; i < SAMP_N; i += NT_BLOCK) {
            const int64_t b = static_cast<int64_t>(i) * stride;
            const float val = sc[b];
            U.c.ckey[i] = is_cold(b, val) ? 0u : order_key(val);
        }
        __syncthreads();
        w2_bitonic_sort_u32(U.c.ckey, SAMP_N, t, NT_BLOCK);

        const int n_win_est = (width + R - 1) / R;
        const int mu = static_cast<int>((static_cast<int64_t>(n_win_est) * SAMP_N + n_bid - 1) / n_bid);
        int isq = 1;
        while (isq * isq < mu) ++isq;
        int k_samp = mu + 4 * isq + 7;
        const int max_ksamp = static_cast<int>((static_cast<int64_t>(MAX_CAND) * 6) / (10 * stride));
        if (max_ksamp >= mu + 2 && k_samp > max_ksamp) k_samp = max_ksamp;
        if (k_samp < 1) k_samp = 1;
        if (k_samp >= SAMP_N) k_samp = SAMP_N - 1;
        const uint32_t lo_key = U.c.ckey[SAMP_N - k_samp];
        if (t == 0) { s_n_cand = 0; s_n_gt = 0; s_n_eq = 0; s_eq_pos = 0; }
        __syncthreads();

        int my_ge_cells = 0;
        auto filter_one = [&](int64_t b, float val, int w) {
            if (w <= 0) return;
            const uint32_t k = order_key(val);
            if (k >= lo_key) {
                my_ge_cells += w;
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = static_cast<int32_t>(b);
                }
            }
        };

        if (t < lead) filter_one(t, sc[t], weight_of(t, sc[t]));
        for (int64_t i = t; i < n4; i += NT_BLOCK) {
            const float4 v = sc4[i];
            const int64_t b = lead + (i << 2);
            filter_one(b + 0, v.x, weight_of(b + 0, v.x));
            filter_one(b + 1, v.y, weight_of(b + 1, v.y));
            filter_one(b + 2, v.z, weight_of(b + 2, v.z));
            filter_one(b + 3, v.w, weight_of(b + 3, v.w));
        }
        if (tail0 + t < n_bid) {
            const int64_t b = tail0 + t;
            filter_one(b, sc[b], weight_of(b, sc[b]));
        }
        if (t == 0 && w_tail > 0) filter_one(n_bid, sc[n_bid], w_tail);

#pragma unroll
        for (int o = 16; o > 0; o >>= 1) my_ge_cells += __shfl_xor_sync(0xffffffffu, my_ge_cells, o);
        if (lane == 0) s_wscan[warp] = my_ge_cells;
        __syncthreads();
        if (t == 0) {
            int tot_ge = 0;
            for (int w2 = 0; w2 < NWARPS; ++w2) tot_ge += s_wscan[w2];
            s_above0 = tot_ge;
        }
        __syncthreads();

        const int n_cand = s_n_cand;
        const int tot_ge = s_above0;
        if (tot_ge >= width && n_cand <= MAX_CAND) {
            uint32_t prefix = 0u;
            int above = 0;
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int sh = 24 - 8 * pass;
                const uint32_t hmk = (pass == 0) ? 0u : (0xffffffffu << (sh + 8));
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += NT_BLOCK) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) {
                        const int32_t bi = U.c.cidx[i];
                        const int wb = (bi < n_bid) ? R : w_tail;
                        atomicAdd(&s_h2[(k >> sh) & 255u], wb);
                    }
                }
                __syncthreads();
                int rbin = 0, v = 0, sx = 0;
                if (t < 256) {
                    rbin = 255 - t;
                    v = s_h2[rbin];
                    sx = v;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int sy = __shfl_up_sync(0xffffffffu, sx, o);
                        if (lane >= o) sx += sy;
                    }
                    if (lane == 31) s_wscan[warp] = sx;
                }
                __syncthreads();
                if (t < 256) {
                    int inc = sx;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) {
                        if (w2 < warp) inc += s_wscan[w2];
                    }
                    const int bef = above + inc - v;
                    if (bef < width && (above + inc >= width || t == 255)) {
                        s_digit = rbin;
                        s_above = bef;
                    }
                }
                __syncthreads();
                prefix |= (static_cast<uint32_t>(s_digit) << sh);
                above = s_above;
            }

            const uint32_t thr = prefix;
            const int eq_budget = width - above;
            for (int i = t; i < n_cand; i += NT_BLOCK) {
                const uint32_t k = U.c.ckey[i];
                if (k > thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < NS_MAX_WIN) {
                        const int32_t bi = U.c.cidx[i];
                        const int wb = (bi < n_bid) ? R : w_tail;
                        s_win[p] = (static_cast<uint32_t>(bi) << 3) | static_cast<uint32_t>(wb);
                    }
                } else if (k == thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            __syncthreads();

            const int n_gt_all = s_n_gt;
            const int n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= NS_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    for (int i = t; i < n_cand; i += NT_BLOCK) {
                        if (U.c.ckey[i] == thr) {
                            const int32_t bi = U.c.cidx[i];
                            const int wb = (bi < n_bid) ? R : w_tail;
                            const int tk = eq_budget < wb ? eq_budget : wb;
                            s_win[n_gt_all] = (static_cast<uint32_t>(bi) << 3) | static_cast<uint32_t>(tk);
                        }
                    }
                    __syncthreads();
                    if (t == 0) s_n_gt = n_gt_all + 1;
                    __syncthreads();
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    for (int i = t; i < n_cand; i += NT_BLOCK) {
                        if (U.c.ckey[i] == thr) {
                            const int p = atomicAdd(&s_eq_pos, 1);
                            const int32_t bi = U.c.cidx[i];
                            const int wb = (bi < n_bid) ? R : w_tail;
                            s_win[n_gt_all + p] = (static_cast<uint32_t>(bi) << 3) | static_cast<uint32_t>(wb);
                        }
                    }
                    __syncthreads();
                    int eq_p2 = 1;
                    while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += NT_BLOCK) {
                        U.c.ckey[i] = (i < n_eq_all) ? s_win[n_gt_all + i] : 0xffffffffu;
                    }
                    __syncthreads();
                    w2_bitonic_sort_u32(U.c.ckey, eq_p2, t, NT_BLOCK);
                    if (t == 0) {
                        int rem = eq_budget;
                        int added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t entry = U.c.ckey[i];
                            const int wb = static_cast<int>(entry & 7u);
                            const int tk = rem < wb ? rem : wb;
                            s_win[n_gt_all + added] = (entry & ~7u) | static_cast<uint32_t>(tk);
                            rem -= tk;
                            ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }
                emit_winners(s_n_gt);
                return;
            }
        }
        __syncthreads();
    }

    // Pass 0 (Exact 12/13-bit Radix Path for < 32K or when sample certificate did not fire):
#pragma unroll
    for (int i = t; i < BINS; i += NT_BLOCK) U.hist[i] = 0;
    __syncthreads();

    int zcnt = 0;
    if (t < lead) {
        const float v = sc[t];
        if (!is_cold(t, v)) {
            if (__float_as_uint(v) == 0u) zcnt += R;
            else atomicAdd(&U.hist[order_key(v) >> TOP_SHIFT], R);
        }
    }
    for (int64_t base = 0; base < n4; base += NT_BLOCK) {
        const int64_t i = base + t;
        int b0 = -1, b1 = -1, b2 = -1, b3 = -1;
        if (i < n4) {
            const float4 v = sc4[i];
            const int64_t idx = lead + (i << 2);
            if (!is_cold(idx + 0, v.x)) {
                if (__float_as_uint(v.x) == 0u) zcnt += R; else b0 = static_cast<int>(order_key(v.x) >> TOP_SHIFT);
            }
            if (!is_cold(idx + 1, v.y)) {
                if (__float_as_uint(v.y) == 0u) zcnt += R; else b1 = static_cast<int>(order_key(v.y) >> TOP_SHIFT);
            }
            if (!is_cold(idx + 2, v.z)) {
                if (__float_as_uint(v.z) == 0u) zcnt += R; else b2 = static_cast<int>(order_key(v.z) >> TOP_SHIFT);
            }
            if (!is_cold(idx + 3, v.w)) {
                if (__float_as_uint(v.w) == 0u) zcnt += R; else b3 = static_cast<int>(order_key(v.w) >> TOP_SHIFT);
            }
        }
        ns_warp_hist_add(U.hist, b0, lane);
        ns_warp_hist_add(U.hist, b1, lane);
        ns_warp_hist_add(U.hist, b2, lane);
        ns_warp_hist_add(U.hist, b3, lane);
    }
    if (tail0 + t < n_bid) {
        const int64_t b = tail0 + t;
        const float v = sc[b];
        if (!is_cold(b, v)) {
            if (__float_as_uint(v) == 0u) zcnt += R;
            else atomicAdd(&U.hist[order_key(v) >> TOP_SHIFT], R);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) zcnt += __shfl_xor_sync(0xffffffffu, zcnt, o);
    if (lane == 0 && zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> TOP_SHIFT], zcnt);
    if (t == 0 && w_tail > 0) {
        atomicAdd(&U.hist[order_key(sc[n_bid]) >> TOP_SHIFT], w_tail);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (BINS - 1) - BINS_PER_T * t;
#pragma unroll
    for (int j = 0; j < BINS_PER_T; ++j) local += U.hist[base_desc - j];
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < NWARPS; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == NT_BLOCK - 1)) {
        int cum = before_t;
        int found = 0;
        int found_before = cum;
        int found_cnt = 0;
#pragma unroll
        for (int j = 0; j < BINS_PER_T; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width || bin == 0) {
                found = bin;
                found_before = cum;
                found_cnt = cnt;
                break;
            }
            cum += cnt;
        }
        s_d0 = found;
        s_above0 = found_before;
        s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = static_cast<uint32_t>(s_d0);
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    // Pass 1: Coalesced float4 compaction + pure-SMEM remaining-bit threshold resolve.
    const bool fast_ok = (width <= 2048) && (eq0 <= MAX_CAND * R);
    if (fast_ok) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; s_eq_pos = 0; }
        __syncthreads();

        auto push_item = [&](int64_t b, float val, int w) {
            if (w <= 0) return;
            const uint32_t k = order_key(val);
            const uint32_t hi = k >> TOP_SHIFT;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < NS_MAX_WIN) s_win[p] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(w);
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = static_cast<int32_t>(b);
                }
            }
        };

        if (t < lead) push_item(t, sc[t], weight_of(t, sc[t]));
        for (int64_t i = t; i < n4; i += NT_BLOCK) {
            const float4 v = sc4[i];
            const int64_t b = lead + (i << 2);
            push_item(b + 0, v.x, weight_of(b + 0, v.x));
            push_item(b + 1, v.y, weight_of(b + 1, v.y));
            push_item(b + 2, v.z, weight_of(b + 2, v.z));
            push_item(b + 3, v.w, weight_of(b + 3, v.w));
        }
        if (tail0 + t < n_bid) {
            const int64_t b = tail0 + t;
            push_item(b, sc[b], weight_of(b, sc[b]));
        }
        if (t == 0 && w_tail > 0) {
            push_item(n_bid, sc[n_bid], w_tail);
        }
        __syncthreads();

        const int n_cand = s_n_cand;
        if (n_cand <= MAX_CAND && s_n_gt <= NS_MAX_WIN) {
            uint32_t prefix = d0 << TOP_SHIFT;
            int above = above0;
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                constexpr int sh0 = TOP_SHIFT - 8;
                constexpr int sh1 = TOP_SHIFT - 16;
                const int sh = (pass == 0) ? sh0 : ((pass == 1) ? sh1 : 0);
                const uint32_t mk = (pass < 2) ? 0xffu : ((1u << sh1) - 1u);
                const uint32_t hmk = (pass == 0) ? (~((1u << TOP_SHIFT) - 1u))
                                   : ((pass == 1) ? (~((1u << sh0) - 1u)) : (~((1u << sh1) - 1u)));
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += NT_BLOCK) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) {
                        const int32_t bi = U.c.cidx[i];
                        const int wb = (bi < n_bid) ? R : w_tail;
                        atomicAdd(&s_h2[(k >> sh) & mk], wb);
                    }
                }
                __syncthreads();
                int rbin = 0, v = 0, sx = 0;
                if (t < 256) {
                    rbin = 255 - t;
                    v = s_h2[rbin];
                    sx = v;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int sy = __shfl_up_sync(0xffffffffu, sx, o);
                        if (lane >= o) sx += sy;
                    }
                    if (lane == 31) s_wscan[warp] = sx;
                }
                __syncthreads();
                if (t < 256) {
                    int inc = sx;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) {
                        if (w2 < warp) inc += s_wscan[w2];
                    }
                    const int bef = above + inc - v;
                    if (bef < width && (above + inc >= width || t == 255)) {
                        s_digit = rbin;
                        s_above = bef;
                    }
                }
                __syncthreads();
                prefix |= (static_cast<uint32_t>(s_digit) << sh);
                above = s_above;
            }

            const uint32_t thr = prefix;
            const int eq_budget = width - above;
            for (int i = t; i < n_cand; i += NT_BLOCK) {
                const uint32_t k = U.c.ckey[i];
                if (k > thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < NS_MAX_WIN) {
                        const int32_t bi = U.c.cidx[i];
                        const int wb = (bi < n_bid) ? R : w_tail;
                        s_win[p] = (static_cast<uint32_t>(bi) << 3) | static_cast<uint32_t>(wb);
                    }
                } else if (k == thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            __syncthreads();

            const int n_gt_all = s_n_gt;
            const int n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= NS_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    for (int i = t; i < n_cand; i += NT_BLOCK) {
                        if (U.c.ckey[i] == thr) {
                            const int32_t bi = U.c.cidx[i];
                            const int wb = (bi < n_bid) ? R : w_tail;
                            const int tk = eq_budget < wb ? eq_budget : wb;
                            s_win[n_gt_all] = (static_cast<uint32_t>(bi) << 3) | static_cast<uint32_t>(tk);
                        }
                    }
                    __syncthreads();
                    if (t == 0) s_n_gt = n_gt_all + 1;
                    __syncthreads();
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    for (int i = t; i < n_cand; i += NT_BLOCK) {
                        if (U.c.ckey[i] == thr) {
                            const int p = atomicAdd(&s_eq_pos, 1);
                            const int32_t bi = U.c.cidx[i];
                            const int wb = (bi < n_bid) ? R : w_tail;
                            s_win[n_gt_all + p] = (static_cast<uint32_t>(bi) << 3) | static_cast<uint32_t>(wb);
                        }
                    }
                    __syncthreads();
                    int eq_p2 = 1;
                    while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += NT_BLOCK) {
                        U.c.ckey[i] = (i < n_eq_all) ? s_win[n_gt_all + i] : 0xffffffffu;
                    }
                    __syncthreads();
                    w2_bitonic_sort_u32(U.c.ckey, eq_p2, t, NT_BLOCK);
                    if (t == 0) {
                        int rem = eq_budget;
                        int added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t entry = U.c.ckey[i];
                            const int wb = static_cast<int>(entry & 7u);
                            const int tk = rem < wb ? rem : wb;
                            s_win[n_gt_all + added] = (entry & ~7u) | static_cast<uint32_t>(tk);
                            rem -= tk;
                            ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }
                emit_winners(s_n_gt);
                return;
            }
        }
    }

    // Exact streaming fallback for degenerate distributions (e.g. all-equal scores or width > 2048).
    uint32_t prefix = d0 << TOP_SHIFT;
    int above = above0;
    for (int pass = 0; pass < 3; ++pass) {
        constexpr int sh0 = TOP_SHIFT - 8;
        constexpr int sh1 = TOP_SHIFT - 16;
        const int sh = (pass == 0) ? sh0 : ((pass == 1) ? sh1 : 0);
        const uint32_t mk = (pass < 2) ? 0xffu : ((1u << sh1) - 1u);
        const uint32_t hmk = (pass == 0) ? (~((1u << TOP_SHIFT) - 1u))
                           : ((pass == 1) ? (~((1u << sh0) - 1u)) : (~((1u << sh1) - 1u)));
        if (t < 256) s_h2[t] = 0;
        __syncthreads();
        auto add_fb = [&](int64_t b, float val, int w) {
            if (w <= 0) return;
            const uint32_t k = order_key(val);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], w);
        };
        if (t < lead) add_fb(t, sc[t], weight_of(t, sc[t]));
        for (int64_t i = t; i < n4; i += NT_BLOCK) {
            const float4 v = sc4[i];
            const int64_t b = lead + (i << 2);
            add_fb(b + 0, v.x, weight_of(b + 0, v.x));
            add_fb(b + 1, v.y, weight_of(b + 1, v.y));
            add_fb(b + 2, v.z, weight_of(b + 2, v.z));
            add_fb(b + 3, v.w, weight_of(b + 3, v.w));
        }
        if (tail0 + t < n_bid) {
            const int64_t b = tail0 + t;
            add_fb(b, sc[b], weight_of(b, sc[b]));
        }
        if (t == 0 && w_tail > 0) add_fb(n_bid, sc[n_bid], w_tail);
        __syncthreads();
        if (t == 0) {
            int cum = above, d = static_cast<int>(mk);
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (static_cast<uint32_t>(s_digit) << sh);
        above = s_above;
    }

    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t nb_valid = (w_tail > 0) ? (n_bid + 1) : n_bid;
    const int64_t per = (nb_valid + NT_BLOCK - 1) / NT_BLOCK;
    const int64_t w0 = static_cast<int64_t>(warp) * 32 * per;
    const int64_t w_end = (w0 + 32 * per < nb_valid) ? (w0 + 32 * per) : nb_valid;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < w_end; b += 32) {
        const float val = sc[b];
        const int w = weight_of(b, val);
        if (w <= 0) continue;
        const uint32_t k = order_key(val);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_h2[warp] = gt; s_h2[32 + warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < NWARPS; ++w2) {
            const int g2 = s_h2[w2], e2 = s_h2[32 + w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_h2[w2] = sb;
            s_h2[32 + w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
        s_above = sb;
    }
    __syncthreads();
    int run_sel = s_h2[warp], run_eq = s_h2[32 + warp];
    for (int64_t r0 = w0; r0 < w_end; r0 += 32) {
        const int64_t b = r0 + lane;
        const float val = (b < w_end) ? sc[b] : 0.0f;
        const int w = (b < w_end) ? weight_of(b, val) : 0;
        const uint32_t k = (w > 0) ? order_key(val) : 0u;
        const int my_gt = (w > 0 && k > thr) ? w : 0;
        const int my_eq = (w > 0 && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = static_cast<int32_t>(b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
    if constexpr (HAS_TAU) {
        __syncthreads();
        const int actual_sel = s_above;
        if (actual_sel < width) {
            for (int j = actual_sel + t; j < width; j += NT_BLOCK) out[j] = -1;
        }
    }
}

static bool qsa_topk_reg_nospill_on() {
    const char* v = std::getenv("STRATA_QSA_TOPK_REG_NOSPILL");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

static void launch_block_topk_nospill(const float* scores, const int32_t* steps, int64_t nq,
                                      int64_t max_blocks, int64_t cap, int32_t* ids,
                                      float tau_prune, const BatchStepMeta* meta, cudaStream_t st,
                                      int64_t reach_blocks) {
    if (nq <= 0 || scores == nullptr || steps == nullptr || ids == nullptr) return;
    const bool wide_ctx = (reach_blocks > static_cast<int64_t>(TK_T) * TK_PER);
    if (wide_ctx) {
        if (tau_prune > 0.0f) {
            block_topk_nospill_kernel<true, 13, 512><<<static_cast<unsigned>(nq), 512, 0, st>>>(
                scores, steps, max_blocks, cap, ids, tau_prune, meta);
        } else {
            block_topk_nospill_kernel<false, 13, 512><<<static_cast<unsigned>(nq), 512, 0, st>>>(
                scores, steps, max_blocks, cap, ids, 0.0f, meta);
        }
    } else {
        if (tau_prune > 0.0f) {
            block_topk_nospill_kernel<true, 12, 256><<<static_cast<unsigned>(nq), 256, 0, st>>>(
                scores, steps, max_blocks, cap, ids, tau_prune, meta);
        } else {
            block_topk_nospill_kernel<false, 12, 256><<<static_cast<unsigned>(nq), 256, 0, st>>>(
                scores, steps, max_blocks, cap, ids, 0.0f, meta);
        }
    }
}
#endif   // STRATA_Q4_OPT && !STRATA_USE_HIP && !__HIPCC__

constexpr int TS_MAXQ = 4096;
__device__ int g_tk_fail[TS_MAXQ];   // block_topk_sample_kernel: 1 = the query is block_topk_wide_kernel<true>'s
template <bool ONLY_FAILED = false>
__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids,
                                                               float tau_prune = 0.0f,
                                                               const BatchStepMeta* __restrict__ meta = nullptr) {
    if (meta != nullptr && (int) blockIdx.x >= meta->active_S) return;
    if (ONLY_FAILED && !g_tk_fail[blockIdx.x]) return;
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    __shared__ float s_max_score;
    __shared__ int s_total_sel;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp

    // Lever 2: Dynamic Tau-Pruning: find max score across non-tail blocks
    if (tau_prune > 0.0f) {
        float my_max = 0.0f;
        for (int64_t b = t; b < n_bid; b += TK_T) {
            const float s = sc[b];
            if (s > my_max) my_max = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, my_max, o);
            if (other > my_max) my_max = other;
        }
        if (lane == 0) hist[warp][0] = __float_as_int(my_max);
        __syncthreads();
        if (t < 32) {
            float wm = (t < TK_T / 32) ? __int_as_float(hist[t][0]) : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, wm, o);
                if (other > wm) wm = other;
            }
            if (t == 0) s_max_score = wm;
        }
        __syncthreads();
    } else {
        if (t == 0) s_max_score = 0.0f;
        __syncthreads();
    }
    const float tau_cut = (tau_prune > 0.0f && s_max_score > 0.0f) ? (s_max_score * tau_prune) : -1.0f;

    auto is_cold = [&](int64_t b) -> bool {
        if (tau_cut <= 0.0f || b >= n_bid) return false;
        if (b < 256) return false; // Attention sinks 0..1023 are always kept
        return sc[b] < tau_cut;
    };
    auto weight = [&](int64_t b) -> int {
        if (is_cold(b)) return 0;
        return b < n_bid ? R : (int) (n_kv - n_bid * R);
    };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
    if (warp == (TK_T / 32 - 1) && lane == 31) s_total_sel = run_sel;
    __syncthreads();
    const int actual_sel = s_total_sel;
    if (actual_sel < width) {
        for (int64_t j = actual_sel + t; j < width; j += TK_T) {
            out[j] = -1;
        }
    }
}


// Block scores with every key block read ONCE for all of a call's queries (block_scores_kernel's grid is
// (max_blocks / 8) x nq: ~24,600 mostly-idle blocks per layer at a decode window, each key re-read per query).  A fixed
// grid strides over the blocks; per (block, query) the same arithmetic in the same order as block_scores_kernel.
// qsa_block_scores takes it for every call without an active-block count and at most MQ queries: the captured decode
// window, the uncaptured decode, and prefill's pooled16 call.
constexpr int MQ = 8;
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
#else
template <bool FP16 = false>
#endif
__device__ __forceinline__ void block_scores_multi_body(const float* __restrict__ pooled,
                                                        const float* __restrict__ dead,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
                                                        float* __restrict__ out, bool early_exit,
#ifdef STRATA_Q4_OPT
                                                        const QsaScoreRows& srow,
                                                        int64_t b_comm_override = -1,
                                                        uint32_t run_head_packed = 0) {
#else
                                                        const QsaScoreRows& srow) {
#endif
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
#ifdef STRATA_Q4_OPT
    __shared__ int64_t s_bcomm[MQ];
#endif
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
#ifdef STRATA_Q4_OPT
        if constexpr (DEFER_UNCOMM) {
            if (srow.n > 0) {
                const int rh = (int) ((run_head_packed >> ((uint32_t) threadIdx.x * 4u)) & 0xfu);
                s_bcomm[threadIdx.x] = (int64_t) steps[rh * kStepCount + kStepPos] / R;
            } else {
                s_bcomm[threadIdx.x] = b_comm_override >= 0 ? b_comm_override : ((int64_t) steps[kStepPos] / R);
            }
        } else {
            s_bcomm[threadIdx.x] = s_nbid[threadIdx.x];
        }
#endif
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        // (#783, stuchapin909) a CTA whose first block is past the batch's largest n_bid has no work: the grid is a
        // fixed 256 CTAs and a decode window reaches only a few of them, so those return before staging the queries.
        // Every thread of the CTA takes the same branch (top and blockIdx are CTA-uniform), so the barrier is safe.
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
#ifdef STRATA_Q4_OPT
    const int64_t shared_bcomm = s_bcomm[0];
#endif
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        // srow.n > 0: each query reads its own sequence's keys; else one set of keys for every query
        const bool own = srow.n > 0;
#ifdef STRATA_Q4_OPT
        const float4 kp = (own || b >= top || (DEFER_UNCOMM && b >= shared_bcomm))
                              ? float4{}
                              : load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
#else
        const float4 kp = own ? float4{} : load_pooled_f4<FP16>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
#endif
        const float4 kd = own ? float4{} : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
#ifdef STRATA_Q4_OPT
            const bool uncomm = DEFER_UNCOMM && (b >= s_bcomm[qi]);
            const bool use_dead = (b == n_bid) || uncomm;
            const float4 k4 = !own ? (use_dead ? kd : kp)
                            : use_dead ? *reinterpret_cast<const float4*>(srow.dead[qi] + lane * 4)
                                       : load_pooled_f4<FP16, FP8>(srow.pooled[qi], (size_t) b * (IDX_DIM / 4) + lane);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = qsa_warp_score_qptr(k4, q);
            if (lane == 0) {
                if ((b == n_bid && s_nkv[qi] % R != 0) || (uncomm && b < n_bid)) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
#else
            const float4 k4 = !own ? ((b == n_bid) ? kd : kp)
                            : (b == n_bid) ? *reinterpret_cast<const float4*>(srow.dead[qi] + lane * 4)
                                           : load_pooled_f4<FP16>(srow.pooled[qi], (size_t) b * (IDX_DIM / 4) + lane);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
#endif
        }
    }
}

#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_kernel(const float* __restrict__ pooled,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out,
#ifdef STRATA_Q4_OPT
                                                                              bool early_exit, QsaScoreRows srow = {},
                                                                              uint32_t run_head_packed = 0) {
    block_scores_multi_body<FP16, FP8, DEFER_UNCOMM>(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit, srow, -1, run_head_packed);
#else
                                                                              bool early_exit, QsaScoreRows srow = {}) {
    block_scores_multi_body<FP16>(pooled, dead, q_idx, steps, nq, max_blocks, out, early_exit, srow);
#endif
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// Single-read 0-ULP exact QSA block scorer for nq in [9, 16] on R9700 (gfx1201, 32 KiB LDS): reads 128K pooled ONCE.
constexpr int MQ16 = 16;
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_r97_n16_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    __shared__ __align__(16) float qs[MQ16 * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ16], s_nbid[MQ16];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
#ifdef STRATA_Q4_OPT
                float d = qsa_dot4_fma(k4, q4);
#else
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}
#endif
__device__ __forceinline__ float wide_l8_part4(const float4 k4, const float4 q4) {
#ifdef STRATA_Q4_OPT
    return qsa_dot4_fma(k4, q4);
#else
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
}

__device__ __forceinline__ float wide_l8_dot4_rs(const float4* row_k, const float4 qv[IDX_HEADS][4],
                                                 int k8, bool hi4, bool hi2) {
    const float4 k0 = row_k[k8 + 0], k1 = row_k[k8 + 16];
    const float4 k2 = row_k[k8 + 8], k3 = row_k[k8 + 24];
    float d[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h)
        d[h] = (wide_l8_part4(k0, qv[h][0]) + wide_l8_part4(k1, qv[h][1])) +
               (wide_l8_part4(k2, qv[h][2]) + wide_l8_part4(k3, qv[h][3]));
    float r2[2];
    r2[0] = (hi4 ? d[2] : d[0]) + __shfl_xor_sync(0xffffffffu, hi4 ? d[0] : d[2], 4);
    r2[1] = (hi4 ? d[3] : d[1]) + __shfl_xor_sync(0xffffffffu, hi4 ? d[1] : d[3], 4);
    float r = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    const float s1 = __shfl_xor_sync(0xffffffffu, r, 2);
    const float s2 = __shfl_xor_sync(0xffffffffu, r, 4);
    const float s3 = __shfl_xor_sync(0xffffffffu, r, 6);
    float score = 0.0f;
    score += r > 0.0f ? r : 0.0f;
    score += s1 > 0.0f ? s1 : 0.0f;
    score += s2 > 0.0f ? s2 : 0.0f;
    score += s3 > 0.0f ? s3 : 0.0f;
    return score;
}

// Wide decode windows (nq = 9..64, no active_blocks): single-pass L=8 lanes/query scorer reading idx_pooled ONCE
// across all nq <= CTA_Q queries (CTA_Q=32/256 thr for nq<=32, CTA_Q=64/512 thr for nq=33..64), with inline tail
// block handling, coalesced output stores, and pure __shfl_xor_sync reduce-scatter (wave32 + wave64 safe).
// Preserves exact 0-ULP bit-for-bit FP32 reduction tree of block_scores_kernel / block_scores_multi_kernel.
template <int CTA_Q, int TS_KB>
__global__ void __launch_bounds__(CTA_Q * 8, 1) block_scores_wide_l8_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq_total, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    constexpr int NTHREADS = CTA_Q * 8;
    __shared__ __align__(16) float4 ks[TS_KB][IDX_DIM / 4];
    __shared__ __align__(16) float4 s_dead[IDX_DIM / 4];
    __shared__ float so[CTA_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[CTA_Q], s_nkv[CTA_Q];

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int ql = t >> 3;        // 0 .. CTA_Q - 1 (4 queries per 32-lane warp)
    const int k8 = lane & 7;      // 0 .. 7 (one eighth of IDX_DIM/4 = 32 float4s)
    const int q0 = (int) blockIdx.y * CTA_Q;
    const int nq_cta = nq_total - q0 < CTA_Q ? (nq_total - q0) : CTA_Q;
    if (nq_cta <= 0) return;

    if (t < nq_cta) {
        s_nkv[t] = steps[(int64_t) (q0 + t) * kStepCount + kStepNKv];
        s_nbid[t] = steps[(int64_t) (q0 + t) * kStepCount + kStepNBid];
    }
    __syncthreads();

    int64_t top = -1;
    int64_t min_nbid = s_nbid[0];
    for (int i = 0; i < nq_cta; ++i) {
        if (s_nbid[i] > top) top = s_nbid[i];
        if (s_nbid[i] < min_nbid) min_nbid = s_nbid[i];
    }
    const int64_t b_start = (int64_t) blockIdx.x * TS_KB;
    if (early_exit && (b_start > top || b_start >= max_blocks)) return;

    // Each lane k8 holds float4 indices {k8, k8+16, k8+8, k8+24}, matching xor-16 then xor-8 levels identically.
    constexpr int QG4[4] = {0, 16, 8, 24};
    float4 qv[IDX_HEADS][4];
    {
        const int64_t qi = (int64_t) q0 + (ql < nq_cta ? ql : 0);
        const float4* src = reinterpret_cast<const float4*>(q_idx + qi * (int64_t) (IDX_HEADS * IDX_DIM));
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 4; ++m)
                qv[h][m] = src[h * (IDX_DIM / 4) + k8 + QG4[m]];
    }
    if (b_start > top || b_start >= max_blocks) return;

    const bool hi4 = (k8 & 4) != 0;
    const bool hi2 = (k8 & 2) != 0;
    const int64_t q_nbid = (ql < nq_cta) ? s_nbid[ql] : -1;
    const int64_t q_nkv = (ql < nq_cta) ? s_nkv[ql] : 0;
    const int64_t b_limit = (top + 1 < max_blocks) ? (top + 1) : max_blocks;
    const int64_t stride = (int64_t) gridDim.x * TS_KB;

    for (int64_t b0 = b_start; b0 < b_limit; b0 += stride) {
        const int64_t rem = b_limit - b0;
        const int cur_nb = rem < TS_KB ? (int) rem : TS_KB;
        const int tot = cur_nb * (IDX_DIM / 4);
        for (int i = t; i < tot; i += NTHREADS) {
            const int jb = i >> 5, c = i & 31;
            ks[jb][c] = reinterpret_cast<const float4*>(pooled + (b0 + jb) * (int64_t) IDX_DIM)[c];
        }
        const bool has_tail = (min_nbid < b0 + cur_nb && top >= b0);
        if (has_tail && t < (IDX_DIM / 4)) {
            s_dead[t] = reinterpret_cast<const float4*>(dead)[t];
        }
        __syncthreads();

#pragma unroll 2
        for (int j = 0; j < cur_nb; ++j) {
            const float score = wide_l8_dot4_rs(ks[j], qv, k8, hi4, hi2);
            if (k8 == 0 && ql < nq_cta) so[ql][j] = score;
        }
        if (has_tail) {
            float dscore = wide_l8_dot4_rs(s_dead, qv, k8, hi4, hi2);
            if (k8 == 0 && ql < nq_cta && q_nbid >= b0 && q_nbid < b0 + cur_nb) {
                if (q_nkv % R != 0) dscore += 1e9f;
                so[ql][(int) (q_nbid - b0)] = dscore;
            }
        }
        __syncthreads();

        if (cur_nb == TS_KB) {
            constexpr int SH = (TS_KB == 16) ? 4 : 5;
            constexpr int MASK = TS_KB - 1;
            for (int i = t; i < nq_cta * TS_KB; i += NTHREADS) {
                const int q = i >> SH, j = i & MASK;
                if (b0 + j <= s_nbid[q]) out[(int64_t) (q0 + q) * max_blocks + b0 + j] = so[q][j];
            }
        } else {
            for (int i = t; i < nq_cta * cur_nb; i += NTHREADS) {
                const int q = i / cur_nb, j = i % cur_nb;
                if (b0 + j <= s_nbid[q]) out[(int64_t) (q0 + q) * max_blocks + b0 + j] = so[q][j];
            }
        }
        if (b0 + stride < b_limit) __syncthreads();
    }
}

static int qsa_wide_sm_count() {
    static std::atomic<int> sm_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 128;
    }
    int sms = sm_cache[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || val <= 0) {
            (void) cudaGetLastError();
            val = 128;
        }
        sm_cache[dev].store(val, std::memory_order_release);
        sms = val;
    }
    return sms;
}

// Queries of different slots, each with its own indexer keys: blockIdx.y is the query, and its CTAs run exactly the
// single-query call of block_scores_multi_kernel (qsa_block_scores_slots).
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_paged_kernel(
    const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
    const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[kStepPos] / R) : n_bid;
    const bool use_dead = (b == n_bid) || (DEFER_UNCOMM && b >= b_comm);
    const float4 k4 = use_dead ? *reinterpret_cast<const float4*>(dead + lane * 4)
                               : load_pooled_f4_paged<FP16, FP8>(pooled, page_table, b, lane);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = qsa_warp_score_qptr(k4, q);
    if (lane == 0) {
        if ((b == n_bid && n_kv % R != 0) || (DEFER_UNCOMM && b >= b_comm && b < n_bid)) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

template <bool FP16 = false, bool OWN_ROWS = false, bool FP8 = false, bool DEFER_UNCOMM = false>
__device__ __forceinline__ void block_scores_multi_paged_body(
    const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
    const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out, bool early_exit,
    const float* const* __restrict__ s_pooled_sm,
    const float* const* __restrict__ s_dead_sm,
    const int32_t* const* __restrict__ s_pt_sm,
    const uint8_t* __restrict__ s_rhead_sm = nullptr,
    int64_t b_comm_override = -1,
    int64_t b_start = 0) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ], s_bcomm[MQ];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
        if constexpr (DEFER_UNCOMM) {
            if constexpr (OWN_ROWS) {
                const int rh = s_rhead_sm ? (int) s_rhead_sm[threadIdx.x] : threadIdx.x;
                s_bcomm[threadIdx.x] = (int64_t) steps[rh * kStepCount + kStepPos] / R;
            } else {
                s_bcomm[threadIdx.x] = b_comm_override >= 0 ? b_comm_override : ((int64_t) steps[kStepPos] / R);
            }
        } else {
            s_bcomm[threadIdx.x] = s_nbid[threadIdx.x];
        }
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if (b_start + (int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    const int64_t shared_bcomm = s_bcomm[0];
    for (int64_t b = b_start + (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = (OWN_ROWS || b >= top || (DEFER_UNCOMM && b >= shared_bcomm))
                              ? make_float4(0.f, 0.f, 0.f, 0.f)
                              : load_pooled_f4_paged<FP16, FP8>(pooled, page_table, b, lane);
        const float4 kd = OWN_ROWS ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const bool uncomm = DEFER_UNCOMM && (b >= s_bcomm[qi]);
            const bool use_dead = (b == n_bid) || uncomm;
            const float4 k4 = !OWN_ROWS ? (use_dead ? kd : kp)
                            : use_dead ? *reinterpret_cast<const float4*>(s_dead_sm[qi] + lane * 4)
                                       : load_pooled_f4_paged<FP16, FP8>(s_pooled_sm[qi], s_pt_sm[qi], b, lane);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = qsa_warp_score_qptr(k4, q);
            if (lane == 0) {
                if ((b == n_bid && s_nkv[qi] % R != 0) || (uncomm && b < n_bid)) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_paged_kernel(
    const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
    const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out, bool early_exit) {
    block_scores_multi_paged_body<FP16, false, FP8, DEFER_UNCOMM>(pooled, page_table, dead, q_idx, steps, nq, max_blocks,
                                                                  out, early_exit, nullptr, nullptr, nullptr);
}

template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_paged_kernel(
    QsaScoreRowsPaged srow, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out, bool early_exit) {
    __shared__ const float* sm_pooled[MQ];
    __shared__ const float* sm_dead[MQ];
    __shared__ const int32_t* sm_pt[MQ];
    __shared__ uint8_t sm_rh[MQ];
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < MQ; ++i) {
            sm_pooled[i] = srow.pooled[i];
            sm_dead[i] = srow.dead[i];
            sm_pt[i] = srow.page_table[i];
            sm_rh[i] = srow.run_head[i];
        }
    }
    __syncthreads();
    block_scores_multi_paged_body<FP16, true, FP8, DEFER_UNCOMM>(nullptr, nullptr, nullptr, q_idx, steps, nq, max_blocks,
                                                                 out, early_exit, sm_pooled, sm_dead, sm_pt, sm_rh);
}

template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false, bool USE_PREFIX_START = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) block_scores_runs_meta_paged_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out, bool early_exit) {
    const int r = blockIdx.y;
    if (r >= meta->n_runs) return;
    const int first = meta->run_first[r];
    const int ntok = meta->run_ntok[r];
    const SlotQsaPtrs& sq = slot_qsa[meta->row_slot[first]];
    const int32_t* pt = sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr;
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[(size_t) first * kStepCount + kStepPos] / R) : -1;
    const int64_t b_start = USE_PREFIX_START ? (int64_t) meta->row_shared_blocks[first] : 0;
    for (int off = 0; off < ntok; off += MQ) {
        const int m = ntok - off < MQ ? (ntok - off) : MQ;
        block_scores_multi_paged_body<FP16, false, FP8, DEFER_UNCOMM>(sq.idx_pooled, pt, sq.idx_dead,
                                                   q_idx + (size_t) (first + off) * IDX_HEADS * IDX_DIM,
                                                   steps + (size_t) (first + off) * kStepCount, m, max_blocks,
                                                   out + (size_t) (first + off) * max_blocks, early_exit,
                                                   nullptr, nullptr, nullptr, nullptr, b_comm, b_start);
        if (off + MQ < ntok) __syncthreads();
    }
}

// STRATA_QSA_SHARED_PREFIX_DEDUP=1 (non-GVR mode): score immutable shared physical idx_pooled pages
// [0, pgrp_shared_blocks[g]) ONCE per tile of up to 16 queries across all co-scheduled slots in group g.
// Strictly excludes any partial CoW split boundary pages (enforced by meta->pgrp_shared_blocks[g]).
template <bool FP16 = false, bool FP8 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) block_scores_shared_prefix_meta_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= meta->n_prefix_groups) return;
    const int64_t shared_blocks = (int64_t) meta->pgrp_shared_blocks[g];
    if (shared_blocks <= 0) return;
    const int n_rows = meta->pgrp_n_rows[g];
    const int row_off = meta->pgrp_row_off[g];
    if (n_rows <= 0) return;
    const int leader_slot = meta->pgrp_leader_slot[g];
    const SlotQsaPtrs& lsq = slot_qsa[leader_slot];
    const int32_t* lpt = lsq.idx_pooled_paged ? lsq.attn_pools.page_table : nullptr;
    constexpr int TILE_Q = 16;
    __shared__ __align__(16) float qs[TILE_Q * IDX_HEADS * IDX_DIM];
    __shared__ int s_row[TILE_Q];
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int q0 = 0; q0 < n_rows; q0 += TILE_Q) {
        const int m = (n_rows - q0 < TILE_Q) ? (n_rows - q0) : TILE_Q;
        if (threadIdx.x < m) s_row[threadIdx.x] = meta->pgrp_rows[row_off + q0 + threadIdx.x];
        __syncthreads();
        for (int i = 0; i < m; ++i) {
            const float* qsrc = q_idx + (size_t) s_row[i] * IDX_HEADS * IDX_DIM;
            for (int k = threadIdx.x; k < IDX_HEADS * IDX_DIM; k += blockDim.x)
                qs[i * IDX_HEADS * IDX_DIM + k] = qsrc[k];
        }
        __syncthreads();
        for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
             b < shared_blocks && b < max_blocks; b += wstride) {
            const float4 k4 = load_pooled_f4_paged<FP16, FP8>(lsq.idx_pooled, lpt, b, lane);
            for (int i = 0; i < m; ++i) {
                const float score = qsa_warp_score_qptr(k4, qs + i * IDX_HEADS * IDX_DIM + lane * 4);
                if (lane == 0) out[(size_t) s_row[i] * max_blocks + b] = score;
            }
        }
        if (q0 + TILE_Q < n_rows) __syncthreads();
    }
}
#endif

#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) block_scores_runs_meta_kernel(
#else
template <bool FP16 = false>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_runs_meta_kernel(
#endif
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out, bool early_exit) {
    const int r = blockIdx.y;
    if (r >= meta->n_runs) return;
    const int first = meta->run_first[r];
    const int ntok = meta->run_ntok[r];
    const SlotQsaPtrs& sq = slot_qsa[meta->row_slot[first]];
#ifdef STRATA_Q4_OPT
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[(size_t) first * kStepCount + kStepPos] / R) : -1;
#endif
    for (int off = 0; off < ntok; off += MQ) {
        const int m = ntok - off < MQ ? (ntok - off) : MQ;
#ifdef STRATA_Q4_OPT
        block_scores_multi_body<FP16, FP8, DEFER_UNCOMM>(sq.idx_pooled, sq.idx_dead,
                                      q_idx + (size_t) (first + off) * IDX_HEADS * IDX_DIM,
                                      steps + (size_t) (first + off) * kStepCount, m, max_blocks,
                                      out + (size_t) (first + off) * max_blocks, early_exit, QsaScoreRows{}, b_comm);
#else
        block_scores_multi_body<FP16>(sq.idx_pooled, sq.idx_dead,
                                      q_idx + (size_t) (first + off) * IDX_HEADS * IDX_DIM,
                                      steps + (size_t) (first + off) * kStepCount, m, max_blocks,
                                      out + (size_t) (first + off) * max_blocks, early_exit, QsaScoreRows{});
#endif
        if (off + MQ < ntok) __syncthreads();
    }
}

struct ScoreSlotKeys {
    const float* pooled[MQ];
    const float* dead[MQ];
};
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slots_kernel(ScoreSlotKeys keys,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              bool early_exit) {
    const unsigned z = blockIdx.y;
    // the slot's pointers picked by unrolled selects: indexing the argument array by z would copy it to local memory
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
#pragma unroll
    for (unsigned i = 1; i < MQ; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; }
#ifdef STRATA_Q4_OPT
    block_scores_multi_body<FP16, FP8>(pooled, dead, q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                            steps + (size_t) z * kStepCount, 1, max_blocks, out + (size_t) z * max_blocks, early_exit,
                            QsaScoreRows{});
#else
    block_scores_multi_body<FP16>(pooled, dead, q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                            steps + (size_t) z * kStepCount, 1, max_blocks, out + (size_t) z * max_blocks, early_exit,
                            QsaScoreRows{});
#endif
}

// QSAROWS (docs/QSAROWS.md, STRATA_QSA_ROWS=1): block_scores_multi_kernel's work for NQ <= 4 queries with less issue
// pressure per (block, query).  nsys of a 131k decode window (RTX 2080 Ti + RTX 3060): the multi kernel costs ~20 us more a
// call for every row of the window on both cards - per (block, query) it reads the four query slices from shared memory
// (4 x LDS.128) and reduces each head's lane products with its own five shuffles (20 a block and query), and those two
// pipes bound it, not the key reads (the keys are read once for all the queries, as there).  Here (1) the lane's slices
// of the NQ queries (4 heads x 4 floats each) live in registers for the whole kernel, (2) the four heads' lane products
// are reduce-scattered with warp_sum's pairing (xor 16, 8, then 4, 2, 1: six shuffles for the four heads) and gathered
// to lane 0 in head order (three more).  Every sum adds the same two operands as block_scores_kernel's warp_sum at the
// same level (float add commutes), the dot expression is the same text in the same file, the relu-and-add runs over the
// heads in the same order: the same score bits.  The tail block and the +1e9 are as in the multi kernel.
#ifdef STRATA_Q4_OPT
template <int NQ, bool FP16 = false, bool FP8 = false>
#else
template <int NQ, bool FP16 = false>
#endif
__device__ __forceinline__ void block_scores_rows_body(const float* __restrict__ pooled,
                                                       const float* __restrict__ dead,
                                                       const float* __restrict__ q_idx,
                                                       const int32_t* __restrict__ steps, int nq,
                                                       int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;   // the multi kernel's early exit (CTA-uniform)
    const int lane = threadIdx.x & 31;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = qi < nq ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
#ifdef STRATA_Q4_OPT
        const float4 kp = (b < top) ? load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
#else
        const float4 kp = load_pooled_f4<FP16>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
#endif
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
#ifdef STRATA_Q4_OPT
                d[h] = qsa_dot4_fma(k4, q4);
#else
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
            }
            // reduce-scatter: after xor 16 the lane keeps heads {0,1} (bit 4 clear) or {2,3}; after xor 8 one head
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
            float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            // lane 8h holds head h's full sum: gather to lane 0 and add the relus in head order, as the warp kernel
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

#ifdef STRATA_Q4_OPT
template <int NQ, bool FP16 = false, bool FP8 = false>
#else
template <int NQ, bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_kernel(const float* __restrict__ pooled,
                                                                             const float* __restrict__ dead,
                                                                             const float* __restrict__ q_idx,
                                                                             const int32_t* __restrict__ steps, int nq,
                                                                             int64_t max_blocks, float* __restrict__ out) {
#ifdef STRATA_Q4_OPT
    block_scores_rows_body<NQ, FP16, FP8>(pooled, dead, q_idx, steps, nq, max_blocks, out);
#else
    block_scores_rows_body<NQ, FP16>(pooled, dead, q_idx, steps, nq, max_blocks, out);
#endif
}

// STRATA_QSA_SCORES_META_RUN_SHARE=1: intra-run idx_pooled sharing inside qsa_block_scores_meta.
// Each run r reads sq.idx_pooled once in registers across up to MAX_NQ queries using the QSAROWS reduce-scatter
// arithmetic (9 shuffles vs 20 + 0 query LDS vs 4x LDS.128 per block/query, bitwise-identical score bits).
#ifdef STRATA_Q4_OPT
template <int MAX_NQ, bool FP16 = false, bool FP8 = false>
#else
template <int MAX_NQ, bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_runs_meta_rows_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out) {
    const int r = blockIdx.y;
    if (r >= meta->n_runs) return;
    const int first = meta->run_first[r];
    const int ntok = meta->run_ntok[r];
    if (ntok <= 0) return;
    const SlotQsaPtrs& sq = slot_qsa[meta->row_slot[first]];
    for (int off = 0; off < ntok; off += MAX_NQ) {
        const int m = ntok - off < MAX_NQ ? (ntok - off) : MAX_NQ;
#ifdef STRATA_Q4_OPT
        block_scores_rows_body<MAX_NQ, FP16, FP8>(sq.idx_pooled, sq.idx_dead,
                                             q_idx + (size_t) (first + off) * IDX_HEADS * IDX_DIM,
                                             steps + (size_t) (first + off) * kStepCount, m, max_blocks,
                                             out + (size_t) (first + off) * max_blocks);
#else
        block_scores_rows_body<MAX_NQ, FP16>(sq.idx_pooled, sq.idx_dead,
                                             q_idx + (size_t) (first + off) * IDX_HEADS * IDX_DIM,
                                             steps + (size_t) (first + off) * kStepCount, m, max_blocks,
                                             out + (size_t) (first + off) * max_blocks);
#endif
        if (off + MAX_NQ < ntok) __syncthreads();
    }
}

// QSAROWS SMEM extension for NQ = 5..8 (0-ULP bitwise identical to block_scores_rows_body and block_scores_kernel):
// keeps Q in SMEM (NQ * 4 * 32 * 16 B <= 16 KiB, zero register spills) while retaining the 6-shuffle reduce-scatter +
// 3-shuffle gather (9 shuffles vs 20 in block_scores_multi_kernel).
template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_smem_kernel(const float* __restrict__ pooled,
                                                                                  const float* __restrict__ dead,
                                                                                  const float* __restrict__ q_idx,
                                                                                  const int32_t* __restrict__ steps, int nq,
                                                                                  int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    __shared__ float4 s_q[NQ][IDX_HEADS][32];
    const int tid = threadIdx.x;
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    const int total_q4 = nq * IDX_HEADS * 32;
    const float4* q4_in = reinterpret_cast<const float4*>(q_idx);
    for (int idx = tid; idx < total_q4; idx += SCORE_WARPS * 32) {
        const int qi = idx >> 7;
        const int rem = idx & 127;
        s_q[qi][rem >> 5][rem & 31] = q4_in[idx];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
    const int lane = tid & 31;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (tid >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = s_q[qi][h][lane];
#ifdef STRATA_Q4_OPT
                d[h] = qsa_dot4_fma(k4, q4);
#else
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
            float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// Slot-grouped block scores: blockIdx.y selects one slot group g, reading that slot's pooled/dead
// keys once across all ntok[g] contiguous draft rows with the exact QSAROWS reduce-scatter arithmetic (bitwise).
template <int MAX_NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slot_groups_rows_kernel(
    QsaScoreGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out) {
    const unsigned g = blockIdx.y;
    const float* pooled = groups.pooled[g];
    const float* dead = groups.dead[g];
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    block_scores_rows_body<MAX_NQ>(pooled, dead, q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                   steps + (size_t) first * kStepCount, ntok, max_blocks,
                                   out + (size_t) first * max_blocks);
}

// Slot-grouped fallback for groups with 5..MQ rows or STRATA_QSA_ROWS=0: same bitwise block_scores_multi_body.
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slot_groups_multi_kernel(
    QsaScoreGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out, bool early_exit) {
    const unsigned g = blockIdx.y;
    const float* pooled = groups.pooled[g];
    const float* dead = groups.dead[g];
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    block_scores_multi_body(pooled, dead, q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                            steps + (size_t) first * kStepCount, ntok, max_blocks, out + (size_t) first * max_blocks,
                            early_exit, QsaScoreRows{});
}

#if defined(__HIPCC__)
// Optional gfx1100 port of PR1825 (14bf3215): same FP32 expression and reduction tree.
// Decode and the original top-k stay unchanged. No additional persistent weight/state allocation.
constexpr int TS_Q = 64;     // queries per CTA (8 per wave, four lanes per query)
constexpr int TS_KB = 32;    // key blocks per shared-memory tile
constexpr int TS_BR = 512;   // key blocks per CTA

__device__ __forceinline__ float ts_part(const float4 k4, const float4 q4) {
#ifdef STRATA_Q4_OPT
    return qsa_dot4_fma(k4, q4);
#else
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;   // block_scores_kernel's per-lane expression
#endif
}

#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(256, 1) block_scores_thread_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    __shared__ __align__(16) float4 ks[TS_KB][IDX_DIM / 4];
    __shared__ float so[TS_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[TS_Q];
    // Four lanes per query, lane j (0..3) one quarter of the tree for all four heads: the partials c[j] of lane 0's
    // xor-shuffle sum combine groups j, j+16, j+8, j+24, j+4, j+20, j+12, j+28, and only then do the quarters meet
    // (c0 + c2, c1 + c3, then their sum) - two shuffles here.  A key load now feeds four heads: four times fewer
    // shared-memory loads per FMA. The MIO-pipe motivation was measured by PR1825 on NVIDIA.
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;   // this lane's query (in the CTA) and quarter
    const int64_t q0 = (int64_t) blockIdx.y * TS_Q, qi = q0 + ql;
    if (t < TS_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : -1;
    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + QG[m]];
    }
    __syncthreads();
    int64_t top = -1;   // the largest n_bid of the CTA's queries: blocks at or past it are never written here
    for (int i = 0; i < TS_Q; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    const int64_t b_lo = (int64_t) blockIdx.x * TS_BR;
    int64_t b_hi = b_lo + TS_BR;
    if (b_hi > reach) b_hi = reach;
    if (b_hi > top) b_hi = top;
    if (b_hi > max_blocks) b_hi = max_blocks;
    for (int64_t b0 = b_lo; b0 < b_hi; b0 += TS_KB) {
        const int nb = (int) (b_hi - b0 < TS_KB ? b_hi - b0 : TS_KB);
        __syncthreads();   // the previous tile's reads of ks and so are done
        for (int i = t; i < nb * (IDX_DIM / 4); i += blockDim.x)
#ifdef STRATA_Q4_OPT
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] = load_pooled_f4<FP16, FP8>(pooled, (size_t) (b0 + i / (IDX_DIM / 4)) * (IDX_DIM / 4) + i % (IDX_DIM / 4));
#else
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] = load_pooled_f4<FP16>(pooled, (size_t) (b0 + i / (IDX_DIM / 4)) * (IDX_DIM / 4) + i % (IDX_DIM / 4));
#endif
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
                const float d = c + __shfl_xor_sync(0xffffffffu, c, 2);   // lane 0: c0 + c2, lane 1: c1 + c3
                e[h] = d + __shfl_xor_sync(0xffffffffu, d, 1);           // lane 0: (c0 + c2) + (c1 + c3)
            }
            if (j4 == 0) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < TS_Q * nb; i += blockDim.x) {
            const int q = i / nb, j = i % nb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * max_blocks + b0 + j] = so[q][j];
        }
    }
}

// The exact scorer runs on gfx1100 (the PR's own card) when STRATA_SCORES_THREAD=1, and on gfx12 (RDNA4) unless STRATA_SCORES_THREAD=0:
// there it is bitwise equal to the warp scorer on an R9700 (qsa_scores_gfx1100_parity --full, 35 cases; exact_pp residual dumps at 70K and
// 131K tokens) and 3.6-4.4x faster in the scorer stage, +8% (131K) to +15% (230K) on a prompt read.  Other wave32 parts have no measurement.
// Returns 0 (not offered), 1 (gfx1100: only on request), 2 (gfx12: the default).
int scores_thread_arch() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) { cudaGetLastError(); return 0; }
    const cudaDeviceProp* properties = nullptr;
    if (!per_dev_cuda_props_sel(device, properties)) return 0;
    return gfx_arch_is_gfx12(properties->gcnArchName) ? 2 : gfx_arch_is(properties->gcnArchName, "gfx1100") ? 1 : 0;
}

// STRATA_HALO_Q4=1 (the Strix Halo switch, OFF by default; STRATA_HALO_Q4_EXACT=1 its exact form): 0 off, 1 exact, 2 fast
// for the current device.  Only a real Strix Halo answers non-zero: gcnArchName gfx1151, 40 compute units and
// hipDeviceAttributeIntegrated == 1 (a gfx1100 / gfx1201 / 32-CU part keeps every default here).  The same rule as
// q4lite/q4_halo.hpp, kept local so the shared kernels need no q4lite header.
int qsa_halo_mode() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        if (!strata::core::halo_env_truthy(e)) return 0;
        const char* x = std::getenv("STRATA_HALO_Q4_EXACT");
        return strata::core::halo_env_truthy(x) ? 1 : 2;
    }();
    if (env == 0) return 0;
    static int ok[64] = {};   // per device: 0 unknown, 1 Strix Halo, 2 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        int integ = 0;
        const bool got = cudaGetDeviceProperties(&p, dev) == cudaSuccess && cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess;
        cudaGetLastError();
        ok[dev] = got && gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1 ? 1 : 2;
    }
    return ok[dev] == 1 ? env : 0;
}
// STRATA_HALO_Q4: the prompt's exact scorer (block_scores_thread_kernel, the warp kernel's bits) from this many live blocks
// up on the Strix Halo (default 1024 blocks = 4K tokens; STRATA_HALO_Q4_SCORES_MIN overrides).  The gfx12 default above
// starts at 16385.
int64_t qsa_halo_scores_min() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_HALO_Q4_SCORES_MIN");
        return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) 1024;
    }();
    return v;
}
#endif

#if !defined(__HIPCC__)
// ---- prompt calls on cards without the tensor-core scorer (Turing): block_scores_kernel's scores, BITWISE, with a
// thread per (query, head) instead of a warp per (query, block).  There a warp spends 20 shuffles and five 512-byte
// loads per score; here a lane holds its query head (128 floats) in registers, every lane of the warp reads the same
// key from shared memory (a broadcast), and the 4-value partials are added in the tree lane 0 of the xor-shuffle sum
// computes: partial g covers values 4g..4g+3, level o adds g and g + o.  Float addition is commutative, so the same
// pairs in the same tree give the same bits.  The heads are then summed 0..3 from 0.0f as there.  Blocks < n_bid only:
// the tail block n_bid (the `dead` key, +1e9) is block_scores_tail_kernel's.
constexpr int TS_Q = 64;     // queries per CTA (8 per warp, a lane per query head)
constexpr int TS_KB = 32;    // key blocks per shared-memory tile
constexpr int TS_BR = 512;   // key blocks per CTA

__device__ __forceinline__ float ts_part(const float4 k4, const float4 q4) {
#ifdef STRATA_Q4_OPT
    return qsa_dot4_fma(k4, q4);
#else
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;   // block_scores_kernel's per-lane expression
#endif
}

#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(256, 1) block_scores_thread_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    __shared__ __align__(16) float4 ks[TS_KB][IDX_DIM / 4];
    __shared__ float so[TS_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[TS_Q];
    // Four lanes per query, lane j (0..3) one quarter of the tree for all four heads: the partials c[j] of lane 0's
    // xor-shuffle sum combine groups j, j+16, j+8, j+24, j+4, j+20, j+12, j+28, and only then do the quarters meet
    // (c0 + c2, c1 + c3, then their sum) - two shuffles here.  A key load now feeds four heads: four times fewer
    // shared-memory loads per FMA (the kernel was bound by the MIO pipe, ncu: mio_throttle first).
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;   // this lane's query (in the CTA) and quarter
    const int64_t q0 = (int64_t) blockIdx.y * TS_Q, qi = q0 + ql;
    if (t < TS_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : -1;
    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + QG[m]];
    }
    __syncthreads();
    int64_t top = -1;   // the largest n_bid of the CTA's queries: blocks at or past it are never written here
    for (int i = 0; i < TS_Q; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    const int64_t b_lo = (int64_t) blockIdx.x * TS_BR;
    int64_t b_hi = b_lo + TS_BR;
    if (b_hi > reach) b_hi = reach;
    if (b_hi > top) b_hi = top;
    if (b_hi > max_blocks) b_hi = max_blocks;
    for (int64_t b0 = b_lo; b0 < b_hi; b0 += TS_KB) {
        const int nb = (int) (b_hi - b0 < TS_KB ? b_hi - b0 : TS_KB);
        __syncthreads();   // the previous tile's reads of ks and so are done
        for (int i = t; i < nb * (IDX_DIM / 4); i += blockDim.x)
#ifdef STRATA_Q4_OPT
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] = load_pooled_f4<FP16, FP8>(pooled, (size_t) (b0 + i / (IDX_DIM / 4)) * (IDX_DIM / 4) + i % (IDX_DIM / 4));
#else
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] = load_pooled_f4<FP16>(pooled, (size_t) (b0 + i / (IDX_DIM / 4)) * (IDX_DIM / 4) + i % (IDX_DIM / 4));
#endif
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
                const float d = c + __shfl_xor_sync(0xffffffffu, c, 2);   // lane 0: c0 + c2, lane 1: c1 + c3
                e[h] = d + __shfl_xor_sync(0xffffffffu, d, 1);           // lane 0: (c0 + c2) + (c1 + c3)
            }
            if (j4 == 0) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < TS_Q * nb; i += blockDim.x) {
            const int q = i / nb, j = i % nb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * max_blocks + b0 + j] = so[q][j];
        }
    }
}
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) 0-ULP bit-exact decode QSA block scorer for nq in [1, 32] (Tree16/Tree32, 4K..128K):
// Uses exact QG[8] 4-lanes-per-query register tiling (identical binary-tree summation to block_scores_kernel,
// 2 warp shuffles instead of 5, 8 KiB LDS ks[16][32] shared across all nq queries, single scan of 128K pooled).
template <int NQ_MAX>
__global__ void __launch_bounds__(NQ_MAX * 4, 1) block_scores_thread_decode_r97_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks, float* __restrict__ out) {
    constexpr int KB = 16;
    __shared__ __align__(16) float4 ks[KB][IDX_DIM / 4];
    __shared__ float so[NQ_MAX][KB + 1];
    __shared__ int64_t s_nbid[NQ_MAX];
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;
    if (t < NQ_MAX) s_nbid[t] = (t < nq) ? steps[(int64_t) t * kStepCount + kStepNBid] : -1;
    __syncthreads();
    int64_t top = -1;
#pragma unroll
    for (int i = 0; i < NQ_MAX; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    if (top > max_blocks) top = max_blocks;
    const int64_t b_start = (int64_t) blockIdx.x * KB;
    if (b_start >= top) return;

    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (int64_t) (ql < nq ? ql : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + QG[m]];
    }

    const int64_t b_stride = (int64_t) gridDim.x * KB;
    for (int64_t b0 = b_start; b0 < top; b0 += b_stride) {
        const int nb = (int) (top - b0 < KB ? top - b0 : KB);
        for (int i = t; i < nb * (IDX_DIM / 4); i += NQ_MAX * 4) {
            const int jb = i / (IDX_DIM / 4);
            const int c4 = i - jb * (IDX_DIM / 4);
            ks[jb][c4] = reinterpret_cast<const float4*>(pooled + (b0 + jb) * IDX_DIM)[c4];
        }
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
                const float d = c + __shfl_xor_sync(0xffffffffu, c, 2);
                e[h] = d + __shfl_xor_sync(0xffffffffu, d, 1);
            }
            if (j4 == 0) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < nq * nb; i += NQ_MAX * 4) {
            const int q = i / nb, j = i - q * nb;
            if (b0 + j < s_nbid[q]) out[(int64_t) q * max_blocks + b0 + j] = so[q][j];
        }
        __syncthreads();
    }
}
#endif

#if !defined(__HIPCC__)
// ---- the decode top-k on a thread-block cluster (sm_90+; S19).  One CTA per query (block_topk_reg_kernel, or
// block_topk_kernel above 33,792 blocks: a --max-context over ~135K) makes four radix passes and two scans over up to
// 65,538 blocks on ONE SM while the rest of the GPU idles - a decode window has 1-5 queries.  Here a cluster of CL_N
// CTAs shares a query: CTA r holds the keys of blocks [r * per, (r + 1) * per) in shared memory, builds the digit
// histogram of its keys, and PUSHES it into slot r of every CTA's `hin` (distributed shared memory); after one cluster
// barrier each CTA sums the CL_N slots itself, so all of them take the same digit.  The emit pass needs each CTA's
// cells above / at the threshold: pushed the same way, then each CTA offsets its own by the ranks before it.
// RTX 5070, per call at capacity = context (decode_cluster_parity --bench): 21.9 -> 15.6 us at 32K, 58 -> 18 at 128K,
// 200 -> 22 at 262K (the one-CTA kernels' digit search was serial, too: one thread over 256 bins per pass).
//
// IDENTICAL IDS, by construction rather than by luck: the threshold thr (the width-th largest key, cells counted with
// their weights) and `above` (cells with a larger key) are pure functions of the multiset of (key, weight) - integer
// histograms, summed in any order - and the digit rule is block_topk_kernel's, written as a scan (the largest digit d
// whose cells at or above it reach `need`; 0 when none). The cells emitted are then fixed: every cell of a block with
// key > thr, and the first eq_budget = width - above cells at thr in ascending order (a block at thr may be cut),
// written in ascending cell order. Position of a thread's first cell = (cells above thr before it) + min(cells at thr
// before it, eq_budget): the telescoped sum of the reference's per-thread clamp. NaN keys are 0 (order_key) as there.
//
// Barriers: barrier.cluster arrive / wait (each CTA's threads all take part; it also orders the CTA's own shared
// memory, so it doubles as __syncthreads). Phase 0 is a relaxed arrive at entry, waited before the first remote store
// (a CTA's shared memory exists once it runs). Pushes go out before the arrive that releases them, and nothing reads
// another CTA's memory after the last wait - so a CTA may exit without a closing barrier (a wait counts the threads
// that have not exited). `hin` alternates by pass parity: CTA x reads slot buffer p&1 in pass p before arriving at
// pass p+1's barrier, and nobody writes buffer p&1 again (pass p+2) before waiting on that barrier.
constexpr int CL_N = 8;        // CTAs per query (the portable cluster size)
constexpr int CL_T = 1024;     // threads per CTA
constexpr int CL_MAXQ = 16;    // larger calls (prefill sub-batches) fill the GPU with one CTA per query already
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_SEL_CLUSTER 1
#else
#define STRATA_SEL_CLUSTER 0   // an older target's code is a trap; qsa_block_topk_cluster never launches it there
#endif

#if STRATA_SEL_CLUSTER
__device__ __forceinline__ void cl_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename T> __device__ __forceinline__ T* cl_map(T* p, unsigned rank) {   // p in CTA `rank`'s shared memory
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<T*>(o);
}
// exclusive block scan of a 64-bit value over CL_T threads; `total` = the CTA's sum
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    return s_warp[warp] + x - v;
}
#endif

// grid (CL_N, nq), cluster (CL_N, 1, 1), CL_T threads, dynamic shared memory: ceil(max_blocks / CL_N) keys
__global__ void __launch_bounds__(CL_T) block_topk_cluster_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
#if STRATA_SEL_CLUSTER
    extern __shared__ uint32_t keys[];                  // this CTA's blocks' keys
    __shared__ __align__(16) int hin[2][CL_N][256];     // the cluster's histograms, slot = the pushing rank
    __shared__ __align__(16) int hloc[2][256];          // this CTA's histogram
    __shared__ unsigned long long cnt[CL_N];            // per rank: its cells above thr (low 32 bits) and at it (high)
    __shared__ unsigned long long s_warp[33];
    __shared__ uint32_t s_prefix;
    __shared__ int s_above;
    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    cl_arrive_relaxed();                                // phase 0: this CTA runs
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {                                // the identity, split over the cluster; no remote access
        for (int64_t j = (int64_t) rank * CL_T + t; j < n_kv; j += (int64_t) CL_N * CL_T) out[j] = (int32_t) j;
        return;
    }
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;       // <= ceil(max_blocks / CL_N), the keys the host sized
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    const float* sc = scores + qi * max_blocks + lo;
    for (int i = t; i < n; i += CL_T) keys[i] = order_key(sc[i]);
    for (int i = t; i < 2 * 256; i += CL_T) (&hloc[0][0])[i] = 0;
    __syncthreads();
    uint32_t prefix = 0;
    int above = 0;                                      // cells strictly above the digits fixed so far
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = hloc[pass & 1];
        // warp-aggregated: the scores share their top bits, so plain atomics would queue on a few bins
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            int bin = -1;
            if (i < n) {
                const uint32_t k = keys[i];
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same) * R);
            if (bin >= 0 && i == tail_i) atomicAdd(&hl[bin], wtail - R);
        }
        __syncthreads();
        if (pass == 0) cl_wait();                       // phase 0 done: every CTA's shared memory is there
        for (int i = t; i < CL_N * 64; i += CL_T) {     // the histogram into slot `rank` of every CTA, as int4
            const int dst = i >> 6, c = i & 63;
            *cl_map(reinterpret_cast<int4*>(&hin[pass & 1][rank][0]) + c, (unsigned) dst) =
                reinterpret_cast<const int4*>(hl)[c];
        }
        for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
        cl_arrive();
        cl_wait();
        if (warp == 0) {
            // lane L owns digits 255 - 8L down to 248 - 8L; the digit holding the need-th cell from the top
            const int need = (int) width - above;
            int tot[8], part = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = 255 - 8 * lane - k;
                int v = 0;
#pragma unroll
                for (int r = 0; r < CL_N; ++r) v += hin[pass & 1][r][d];
                tot[k] = v;
                part += v;
            }
            int incl = part;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - part;
            const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
            // no hit cannot happen (the cells total n_kv > width); the reference would then take digit 0
            const int who = hit ? __ffs(hit) - 1 : 31;
            if (lane == who) {
                int acc = excl, k = 0;
                for (; k < 7; ++k) {
                    if (acc + tot[k] >= need) break;
                    acc += tot[k];
                }
                s_prefix = prefix | ((uint32_t) (255 - 8 * lane - k) << shift);
                s_above = above + acc;
            }
        }
        __syncthreads();
        prefix = s_prefix;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells at thr that fit, lowest index first
    // each thread a contiguous run of the CTA's keys; an odd run length keeps the shared reads conflict-free
    int seg = (n + CL_T - 1) / CL_T;
    if ((seg & 1) == 0 && seg > 0) ++seg;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i], w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) *cl_map(&cnt[rank], (unsigned) t) = cta;
    cl_arrive();
    cl_wait();
    int64_t gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i];
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
#else
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#endif
}
#endif  // !__HIPCC__
bool scores_multi_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
// STRATA_QSA_EARLY_EXIT=0 keeps the old staging (every CTA loads the queries first); the scores are the same bits
bool scores_early_exit() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

#if !defined(__HIPCC__)
// STRATA_SELECT_LONG (verify.cpp): the long-context decode select, qsa_block_scores_long / qsa_block_topk_long.
// ---- decode block scores bit for bit block_scores_multi_kernel's, without its shuffles (STRATA_SCORES_DX, default on
// 6.x, under STRATA_SELECT_LONG).  The multi kernel gives a block to a warp and pays 5 shuffles per head per (block, query) for 4 products per
// lane: on GP100 a decode window's call costs ~88 us more per query at 300K cells.  Here lane i of warp h builds, for
// block i of a 32-block tile and indexer head h, the same 32-leaf tree as block_scores_multi_kernel's xor butterfly (lanes visited in
// 5-bit-reversed order, depth-first: the xor butterfly's association) for every query of the call at once, the key
// staged once per tile in shared memory and read by all of the queries; the relu sum over the heads then runs in the
// warp kernel's order (0 + r0 + r1 + r2 + r3) from shared memory.  Blocks < n_bid; the tail block n_bid is
// block_scores_tail_kernel's (the multi kernel's arithmetic for it).  A fixed grid strides over the tiles below the
// call's largest n_bid (capturable).
__device__ __forceinline__ int dx_lane(int j) { return (int) (__brev((unsigned) j) >> 27); }   // 5-bit reversal
constexpr int DX_NB = 32;                   // blocks per tile: one per lane
constexpr int DX_T = 32 * IDX_HEADS;        // warp h: indexer head h
constexpr int DX_KS = IDX_DIM + 4;          // a key row in shared memory (a quarter warp's 16-byte reads: 32 banks)

template <int NQ, bool FP16 = false>
__global__ void __launch_bounds__(DX_T) block_scores_dx_kernel(const float* __restrict__ pooled,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               float* __restrict__ out) {
    extern __shared__ __align__(16) float dx_smem[];
    float* Ks = dx_smem;                                 // [DX_NB][DX_KS]
    float* Qs = Ks + DX_NB * DX_KS;                      // [NQ][IDX_HEADS][IDX_DIM]
    float* Ds = Qs + NQ * IDX_HEADS * IDX_DIM;           // [NQ][IDX_HEADS][DX_NB]: each head's sum, for the relu pass
    __shared__ int64_t s_nbid[NQ];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5;
    if (t < NQ) s_nbid[t] = steps[t * kStepCount + kStepNBid];
    __syncthreads();
    int64_t top = 0;
#pragma unroll
    for (int q = 0; q < NQ; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (top > max_blocks) top = max_blocks;
    if ((int64_t) blockIdx.x * DX_NB >= top) return;     // CTA-uniform
    for (int i = t; i < NQ * IDX_HEADS * IDX_DIM / 4; i += DX_T)
        reinterpret_cast<float4*>(Qs)[i] = reinterpret_cast<const float4*>(q_idx)[i];
    const float* krow = Ks + lane * DX_KS;
    // the next tile's keys in registers while this one is scored (coalesced: thread t row (t + 128 i) / 32, float4 t % 32)
    constexpr int PF = DX_NB * (IDX_DIM / 4) / DX_T;
    float4 pre[PF];
    const int64_t stride = (int64_t) gridDim.x * DX_NB;
    auto fetch = [&](int64_t tb) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            pre[i] = tb + row < top ? load_pooled_f4<FP16>(pooled, (size_t) (tb + row) * (IDX_DIM / 4) + c4)
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch((int64_t) blockIdx.x * DX_NB);
    for (int64_t b0 = (int64_t) blockIdx.x * DX_NB; b0 < top; b0 += stride) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int idx = t + i * DX_T, row = idx / (IDX_DIM / 4), c4 = idx % (IDX_DIM / 4);
            *reinterpret_cast<float4*>(Ks + row * DX_KS + c4 * 4) = pre[i];
        }
        __syncthreads();
        if (b0 + stride < top) fetch(b0 + stride);
        float half0[NQ], half1[NQ];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float l0[NQ], l1[NQ], l2[NQ];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int L = dx_lane(8 * c + jj);
                const float4 k4 = *reinterpret_cast<const float4*>(krow + L * 4);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float4 q4 = *reinterpret_cast<const float4*>(Qs + (q * IDX_HEADS + h) * IDX_DIM + L * 4);
#ifdef STRATA_Q4_OPT
                    const float d = qsa_dot4_fma(k4, q4);
#else
                    const float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
                    // the depth-first tree over the slice's 8 leaves (pairs, quads, the octet), then the octets
                    if (jj == 0 || jj == 2 || jj == 4 || jj == 6) l0[q] = d;
                    else if (jj == 1 || jj == 5) l1[q] = l0[q] + d;
                    else if (jj == 3) l2[q] = l1[q] + (l0[q] + d);
                    else {
                        const float oct = l2[q] + (l1[q] + (l0[q] + d));
                        if (c == 0) half0[q] = oct;
                        else if (c == 1) half0[q] = half0[q] + oct;
                        else if (c == 2) half1[q] = oct;
                        else half1[q] = half1[q] + oct;
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) Ds[(q * IDX_HEADS + h) * DX_NB + lane] = half0[q] + half1[q];
        __syncthreads();                                 // also: every warp is done reading Ks before the next tile
        for (int q = h; q < NQ; q += IDX_HEADS) {
            const int64_t b = b0 + lane;
            if (b >= s_nbid[q]) continue;
            float score = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float d = Ds[(q * IDX_HEADS + hh) * DX_NB + lane];
                score += d > 0.0f ? d : 0.0f;
            }
            out[q * max_blocks + b] = score;
        }
    }
}

// ---- the decode top-k over several CTAs per query without clusters (any CUDA card; on sm_6x by default under
// STRATA_SELECT_LONG).  A decode
// window's 1-5 queries otherwise run one 1,024-thread CTA each (block_topk_wide_kernel past ~135K cells) on one SM
// apiece: on GP100 0.39 ms per call at 300K cells and 1.15 ms at 1M, x12 QSA layers per window.  Here each query gets
// n CTAs (a grid of n x nq), CTA r taking blocks [r * per, (r + 1) * per), and the four radix passes, the count and the
// emit are six kernels in a row on the caller's stream - capturable, no co-residency or spin waits: the kernel boundary
// is the barrier.  Exchange goes through the caller's scratch (qsa_topk_multi_scratch_ints): pass 0's histograms one
// row per CTA (plain stores), passes 1-3 summed with atomics into rows the pass-0 kernel zeroes, (prefix, above) after
// each digit, and each warp's cells above / at the threshold.  Nothing is carried from one call to the next.
// Warp w of a CTA takes the rows [w * rpw, (w + 1) * rpw) of 32 consecutive blocks (lane l block l of a row: coalesced),
// MT_U rows' loads in flight at a time; the loops stay rolled (GP100's instruction cache: a fully unrolled 33-row body
// doubled every kernel's time).
//
// IDENTICAL IDS, as block_topk_cluster_kernel's: thr (the width-th largest key, cells counted with their weights) and
// `above` are pure functions of the integer histograms whatever order they are summed in, and the digit rule is
// block_topk_kernel's (the largest digit d >= 1 whose cells at or above it reach `need`, else 0), here as a 256-thread
// scan.  The emit writes every cell of a block above thr and the first eq_budget = width - above cells at thr, ascending
// (block_topk_wide_kernel's row emit, offset by the cells of the warps and CTAs before).
constexpr int MT_T = 256;                   // threads per CTA
constexpr int MT_W = MT_T / 32;             // warps per CTA
constexpr int MT_U = 4;                     // rows of loads in flight per warp
constexpr int MT_NMAX = 32;                 // CTAs per query, at most
constexpr int MT_MAXQ = 16;                 // more queries per call fill the GPU with one CTA each already
// scratch per query (int32): pass 0's rows [MT_NMAX][256], passes 1-3 [3][256], state [5][2], counts [MT_NMAX][MT_W][2]
constexpr int MT_ACC = MT_NMAX * 256, MT_STATE = MT_ACC + 3 * 256, MT_CNT = MT_STATE + 16;
constexpr int MT_Q_INTS = MT_CNT + 2 * MT_NMAX * MT_W + 64;
static_assert(MT_NMAX * MT_W <= MT_T, "the emit sums the earlier CTAs' warp counts one per thread");

struct MtQuery {
    int64_t n_kv, n_bid, width, lo, hi, row0;   // row0: the first block of this warp's first row
    int rpw, wtail;
    bool all;                                    // n_kv <= width: every cell, nothing to select
};

__device__ __forceinline__ MtQuery mt_query(const int32_t* __restrict__ steps) {
    const int32_t* st = steps + (int64_t) blockIdx.y * kStepCount;
    MtQuery m;
    m.n_kv = st[kStepNKv];
    m.n_bid = st[kStepNBid];
    m.width = st[kStepWidth];
    m.all = m.n_kv <= m.width;
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    m.wtail = (int) (m.n_kv - m.n_bid * R);
    const int64_t nbe = m.n_bid + (m.wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + gridDim.x - 1) / gridDim.x;
    m.lo = (int64_t) blockIdx.x * per < nbe ? (int64_t) blockIdx.x * per : nbe;
    m.hi = m.lo + per < nbe ? m.lo + per : nbe;
    m.rpw = (int) (((m.hi - m.lo + 31) / 32 + MT_W - 1) / MT_W);
    m.row0 = m.lo + (int64_t) (threadIdx.x >> 5) * m.rpw * 32;
    return m;
}

// rows j0 .. j0 + MT_U - 1 of this warp: key[u] for block row0 + 32 (j0 + u) + lane (0 past hi or the warp's rows)
__device__ __forceinline__ void mt_load(const MtQuery& m, const float* __restrict__ sc, int j0, uint32_t (&key)[MT_U]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int u = 0; u < MT_U; ++u) {
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        key[u] = (j0 + u < m.rpw && b < m.hi) ? order_key(__ldg(sc + b)) : 0u;
    }
}

// inclusive scan of one value per thread over the MT_T threads
template <typename V> __device__ __forceinline__ V mt_incl_scan(V v, V* s_w) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    V x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const V y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_w[warp] = x;
    __syncthreads();
    V off = 0;
    for (int w = 0; w < warp; ++w) off += s_w[w];
    __syncthreads();
    return x + off;
}

// The digit at `shift` from the 256 counts (thread t holds digit 255 - t's): block_topk_kernel's rule.
__device__ __forceinline__ void mt_choose(int v, int64_t width, int shift, uint32_t& prefix, int& above, int* s_w,
                                          int* s_ex, int* s_i) {
    const int t = threadIdx.x;
    if (t == 0) *s_i = 255;                              // no digit >= 1 reaches it: 0, all of 1..255 above
    const int incl = mt_incl_scan(v, s_w);
    s_ex[t] = incl - v;
    const int64_t need = width - above;
    if (t < 255 && incl >= need && incl - v < need) *s_i = t;   // the one t where the running count crosses `need`
    __syncthreads();
    const int i = *s_i;
    prefix |= (uint32_t) (255 - i) << shift;
    above += s_ex[i];
    __syncthreads();
}

// pass PASS's histogram of the CTA's keys under the prefix so far (PASS >= 1 first takes digit PASS - 1)
template <int PASS>
__global__ void __launch_bounds__(MT_T) block_topk_multi_hist_kernel(const float* __restrict__ scores,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_blocks, int32_t* __restrict__ scratch) {
    __shared__ int h[MT_W][256];
    __shared__ int s_w[MT_W], s_ex[256], s_i;
    const MtQuery m = mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);                              // in flight while the digit is taken
    for (int i = t; i < MT_W * 256; i += MT_T) (&h[0][0])[i] = 0;
    int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    uint32_t prefix = 0;
    int above = 0;
    if (PASS == 0) {
        if (blockIdx.x == 0)                            // passes 1-3 sum into these: zero them for this call
            for (int i = t; i < 3 * 256; i += MT_T) qs[MT_ACC + i] = 0;
    } else {
        int v = 0;
        if (PASS == 1) {                                 // pass 0: one row per CTA
#pragma unroll 8
            for (unsigned r = 0; r < gridDim.x; ++r) v += qs[r * 256 + 255 - t];
        } else {
            prefix = (uint32_t) qs[MT_STATE + 2 * (PASS - 1)];
            above = qs[MT_STATE + 2 * (PASS - 1) + 1];
            v = qs[MT_ACC + (PASS - 2) * 256 + 255 - t];
        }
        mt_choose(v, m.width, 32 - 8 * PASS, prefix, above, s_w, s_ex, &s_i);
        if (blockIdx.x == 0 && t == 0) {
            qs[MT_STATE + 2 * PASS] = (int) prefix;
            qs[MT_STATE + 2 * PASS + 1] = above;
        }
    }
    __syncthreads();
    const int shift = 24 - 8 * PASS;
    const uint32_t hmask = PASS == 0 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {           // uniform over the warp: the ballots see all its lanes
      if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
      for (int u = 0; u < MT_U; ++u) {
        if (j0 + u >= m.rpw) break;
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        const int bin = (b < m.hi && (key[u] & hmask) == prefix) ? (int) ((key[u] >> shift) & 255) : -1;
        // the scores share their top bits: the lanes on the first lane's bin in one atomic (no __match_any_sync on 6.x)
        const unsigned pend = __ballot_sync(0xffffffffu, bin >= 0);
        if (pend) {
            const int leader = __ffs(pend) - 1;
            const int lb = __shfl_sync(0xffffffffu, bin, leader);
            const unsigned same = __ballot_sync(0xffffffffu, bin == lb);
            if (lane == leader) atomicAdd(&h[warp][lb], __popc(same) * R);
            else if (bin >= 0 && bin != lb) atomicAdd(&h[warp][bin], R);
        }
        if (bin >= 0 && b == m.n_bid) atomicAdd(&h[warp][bin], m.wtail - R);
      }
    }
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < MT_W; ++w) sum += h[w][t];
    if (PASS == 0) qs[blockIdx.x * 256 + t] = sum;
    else if (sum != 0) atomicAdd(&qs[MT_ACC + (PASS - 1) * 256 + t], sum);
}

// digit 3 (the threshold), then each warp's cells above it and at it
__global__ void __launch_bounds__(MT_T) block_topk_multi_count_kernel(const float* __restrict__ scores,
                                                                      const int32_t* __restrict__ steps,
                                                                      int64_t max_blocks, int32_t* __restrict__ scratch) {
    __shared__ int s_w[MT_W], s_ex[256], s_i;
    const MtQuery m = mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);
    int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    uint32_t prefix = (uint32_t) qs[MT_STATE + 6];
    int above = qs[MT_STATE + 7];
    mt_choose(qs[MT_ACC + 2 * 256 + 255 - t], m.width, 0, prefix, above, s_w, s_ex, &s_i);
    if (blockIdx.x == 0 && t == 0) {
        qs[MT_STATE + 8] = (int) prefix;
        qs[MT_STATE + 9] = above;
    }
    const uint32_t thr = prefix;
    int gt = 0, eq = 0;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
        if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
        for (int u = 0; u < MT_U; ++u) {
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            if (j0 + u >= m.rpw || b >= m.hi) continue;
            const int w = b == m.n_bid ? m.wtail : R;
            if (key[u] > thr) gt += w;
            else if (key[u] == thr) eq += w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) {
        qs[MT_CNT + 2 * (blockIdx.x * MT_W + warp)] = gt;
        qs[MT_CNT + 2 * (blockIdx.x * MT_W + warp) + 1] = eq;
    }
}

// the cells, ascending: a warp's first cell goes after the cells the CTAs and warps before it selected
__global__ void __launch_bounds__(MT_T) block_topk_multi_emit_kernel(const float* __restrict__ scores,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_blocks, int64_t cap,
                                                                     int32_t* __restrict__ ids,
                                                                     const int32_t* __restrict__ scratch) {
    __shared__ unsigned long long s_w[MT_W];
    const MtQuery m = mt_query(steps);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int32_t* out = ids + (int64_t) blockIdx.y * cap;
    if (m.all) {                                         // the identity, split over the CTAs
        for (int64_t j = (int64_t) blockIdx.x * MT_T + t; j < m.n_kv; j += (int64_t) gridDim.x * MT_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);
    const int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    const uint32_t thr = (uint32_t) qs[MT_STATE + 8];
    const int eq_budget = (int) (m.width - qs[MT_STATE + 9]);   // cells at thr that fit, lowest index first
    // the cells of the warps before this one: the earlier CTAs' (one warp count per thread), then this CTA's
    unsigned long long c = 0;
    if (t < (int) blockIdx.x * MT_W)
        c = (unsigned long long) (unsigned) qs[MT_CNT + 2 * t] | ((unsigned long long) (unsigned) qs[MT_CNT + 2 * t + 1] << 32);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0) s_w[warp] = c;
    __syncthreads();
    unsigned long long before = 0;
    for (int w = 0; w < MT_W; ++w) before += s_w[w];
    for (int w = 0; w < warp; ++w) {
        const int i = (int) blockIdx.x * MT_W + w;
        before += (unsigned long long) (unsigned) qs[MT_CNT + 2 * i] |
                  ((unsigned long long) (unsigned) qs[MT_CNT + 2 * i + 1] << 32);
    }
    const int gt_before = (int) (before & 0xffffffffu), eq_before = (int) (before >> 32);
    int run_sel = gt_before + (eq_before < eq_budget ? eq_before : eq_budget), run_eq = eq_before;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
      if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
      for (int u = 0; u < MT_U; ++u) {
        if (j0 + u >= m.rpw) break;
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        const int w = b < m.hi ? (b == m.n_bid ? m.wtail : R) : 0;
        const uint32_t k = key[u];
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                                  // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int cc = 0; cc < my_sel; ++cc) dst[cc] = (int32_t) (b * R + cc);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
      }
    }
}
#endif  // !__HIPCC__ && STRATA_EXPERIMENTAL_SM60
}  // namespace

#ifdef STRATA_Q4_OPT
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, bool pooled_fp16, bool pooled_fp8) {
#else
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, bool pooled_fp16) {
#endif
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slots: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (nq > MQ || !scores_multi_on()) return false;   // the single-query call would not run the multi kernel
    ScoreSlotKeys keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
    }
#ifdef STRATA_Q4_OPT
#if !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    if (pooled_fp8)
        block_scores_slots_kernel<false, true><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    else if (pooled_fp16)
        block_scores_slots_kernel<true, false><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    else
        block_scores_slots_kernel<false, false><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
#else
    if (pooled_fp16)
        block_scores_slots_kernel<true><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    else
        block_scores_slots_kernel<false><<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            keys, q_idx, steps, max_blocks, scores, scores_early_exit());
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slots: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                  int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (groups.ng <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slot_groups: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (groups.ng > kScoreMaxGroups || !scores_multi_on()) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    int max_ntok = 0;
    for (int g = 0; g < groups.ng; ++g) {
        if (groups.ntok[g] < 1 || groups.ntok[g] > MQ || !groups.pooled[g] || !groups.dead[g]) return false;
        if (groups.ntok[g] > max_ntok) max_ntok = groups.ntok[g];
    }
    static const bool rows_env = [] {
        const char* v = std::getenv("STRATA_QSA_ROWS");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    const unsigned bx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS));
    const dim3 grid(bx, (unsigned) groups.ng);
    const cudaStream_t st = (cudaStream_t) stream;
    if (rows_env && max_ntok <= 4) {
        if (max_ntok == 1)
            block_scores_slot_groups_rows_kernel<1><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 2)
            block_scores_slot_groups_rows_kernel<2><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 3)
            block_scores_slot_groups_rows_kernel<3><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
        else
            block_scores_slot_groups_rows_kernel<4><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
    } else {
        block_scores_slot_groups_multi_kernel<<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks,
                                                                                 scores, scores_early_exit());
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slot_groups: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// block_scores_multi_kernel with the warp sums as one recursive-halving reduction.  A (query, head) dot is a lane's
// 4-term product summed over the 32 lanes by an xor butterfly (offsets 16, 8, 4, 2, 1): 5 shuffles per value, 20 per
// (block, query) - on Turing the decode scorer's time grew with the window's queries (420K cells: 117 / 265 / 509 us
// for 1 / 3 / 6 queries), the shuffles, not the keys.  Here the V = 4 x queries values (padded to a power of 2) are
// reduced together: at offset o each lane keeps half of its values and adds its partner's copy of them - the pair
// (lane l, lane l ^ o) the butterfly adds for that value at that offset, so every value's additions are the
// butterfly's, operand for operand (float addition commutes): the same bits, with V - 1 shuffles plus the plain
// butterfly's remaining stages instead of 5 V.  Lane l ends with value (l >> (5 - log2 V)); the query's 4 heads are
// then gathered by its head-0 lane and summed in block_scores_multi_kernel's order.  STRATA_SCORES_HALVE=0: the old kernel.
#ifdef STRATA_Q4_OPT
template <int V, bool FP16 = false, bool FP8 = false>
#else
template <int V, bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_halve_kernel(const float* __restrict__ pooled,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int nq,
                                                                              int64_t max_blocks, float* __restrict__ out) {
    constexpr int NQ = V / IDX_HEADS;              // query slots (nq <= NQ)
    constexpr int LV = V == 4 ? 2 : V == 8 ? 3 : V == 16 ? 4 : 5, SH = 5 - LV;
    static_assert(V == 4 || V == 8 || V == 16 || V == 32, "V");
    __shared__ __align__(16) float qs[NQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if (threadIdx.x < NQ) {
        s_nkv[threadIdx.x] = threadIdx.x < nq ? steps[threadIdx.x * kStepCount + kStepNKv] : 0;
        s_nbid[threadIdx.x] = threadIdx.x < nq ? steps[threadIdx.x * kStepCount + kStepNBid] : -1;
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;   // CTA-uniform (as block_scores_multi_kernel's early exit)
    for (int i = threadIdx.x; i < NQ * IDX_HEADS * IDX_DIM; i += blockDim.x)
        qs[i] = i < nq * IDX_HEADS * IDX_DIM ? q_idx[i] : 0.0f;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    // up to 4 queries: the lane's query values in registers (read once, not once per block from shared memory: the
    // shared-memory reads were the kernel's limit, ncu mio_throttle)
    constexpr bool QREG = V <= 16;
    float4 qr[QREG ? V : 1];
    if constexpr (QREG) {
#pragma unroll
        for (int i = 0; i < V; ++i) qr[i] = *reinterpret_cast<const float4*>(qs + (i >> 2) * IDX_HEADS * IDX_DIM + (i & 3) * IDX_DIM + lane * 4);
    }
    int s_nbid_r[NQ];                               // n_bid < 2^31
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) s_nbid_r[qi] = (int) s_nbid[qi];
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
#ifdef STRATA_Q4_OPT
        const float4 kp = (b < top) ? load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
#else
        const float4 kp = load_pooled_f4<FP16>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
#endif
        float v[V];
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float4 k4 = (b == s_nbid_r[qi]) ? kd : kp;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float4 q4;
                if constexpr (QREG) q4 = qr[qi * IDX_HEADS + h];
                else q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
#ifdef STRATA_Q4_OPT
                v[qi * IDX_HEADS + h] = qsa_dot4_fma(k4, q4);
#else
                v[qi * IDX_HEADS + h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#endif
            }
        }
        // recursive halving over offsets 16, 8, ... while more than one value is left, then the plain butterfly
        int cnt = V;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            if (cnt > 1) {
                const int half = cnt >> 1;
                const bool hi = (lane & o) != 0;
#pragma unroll
                for (int i = 0; i < V / 2; ++i) {
                    if (i < half) {
                        const float send = hi ? v[i] : v[i + half];
                        const float keep = hi ? v[i + half] : v[i];
                        const float recv = __shfl_xor_sync(0xffffffffu, send, o);
                        v[i] = keep + recv;
                    }
                }
                cnt = half;
            } else {
                v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
            }
        }
        // lane l holds value j = l >> SH = qi * 4 + h; the head-0 lane of each query gathers heads 1-3
        const int j = lane >> SH, qi = j >> 2;
        const float d1 = __shfl_sync(0xffffffffu, v[0], (lane + (1 << SH)) & 31);
        const float d2 = __shfl_sync(0xffffffffu, v[0], (lane + (2 << SH)) & 31);
        const float d3 = __shfl_sync(0xffffffffu, v[0], (lane + (3 << SH)) & 31);
        if ((j & 3) == 0 && (lane & ((1 << SH) - 1)) == 0 && qi < nq && b <= s_nbid_r[qi & (NQ - 1)]) {
            const float d[4] = {v[0], d1, d2, d3};
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) score += d[h] > 0.0f ? d[h] : 0.0f;
            if (b == s_nbid_r[qi & (NQ - 1)] && s_nkv[qi] % R != 0) score += 1e9f;
            out[qi * max_blocks + b] = score;
        }
    }
}

// #1825: the prompt path's thread-per-head scorer (bitwise the warp kernel's scores).  Default: Turing with
// STRATA_SM75_PERF=1 (the P100 gain measured here is +1..3% at 30-60K tokens, under the 3% bar for a new default);
// STRATA_SCORES_THREAD=1 turns it on, =0 off, on any CUDA card
static bool sm70_default_on(int major, int minor) {
    static const bool perf_on = [] {
        const char* e = std::getenv("STRATA_SM70_PERF");
        const char* d = std::getenv("STRATA_DEFAULTS");
        return (e == nullptr || e[0] != '0') && !(d != nullptr && std::strcmp(d, "026") == 0);
    }();
    return strata::cc_of(major, minor) == 70 && perf_on;
}

bool scores_thread_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_SCORES_THREAD"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = (strata::sm75_default(major, minor) || sm70_default_on(major, minor)) ? 1 : 2;   // Turing / Volta
    }
    return ok[dev] == 1;
}

bool scores_halve_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_SCORES_HALVE"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const char* sm89_env = std::getenv("STRATA_QSA_HALVE_SM89");
        const bool sm89_ok = (major == 8 && minor == 9 && sm89_env != nullptr && sm89_env[0] == '1' && sm89_env[1] == '\0');
        ok[dev] = (strata::sm75_default(major, minor) || sm70_default_on(major, minor) || sm89_ok) ? 1 : 2;
    }
    return ok[dev] == 1;
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
#ifdef STRATA_Q4_OPT
                      bool pooled_fp16, const int32_t* page_table, bool pooled_fp8, bool defer_uncomm) {
#else
                      bool pooled_fp16) {
#endif
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
#ifdef STRATA_Q4_OPT
#if !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    if (page_table != nullptr) {
        if (scores_multi_on() && nq <= MQ && active_blocks <= 0) {
            if (pooled_fp8 && defer_uncomm)
                block_scores_multi_paged_kernel<false, true, true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                    pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
            else if (pooled_fp8)
                block_scores_multi_paged_kernel<false, true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                    pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
            else if (pooled_fp16)
                block_scores_multi_paged_kernel<true, false, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                    pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
            else
                block_scores_multi_paged_kernel<false, false, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                    pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return;
        }
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
        if (pooled_fp8 && defer_uncomm)
            block_scores_paged_kernel<false, true, true><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        else if (pooled_fp8)
            block_scores_paged_kernel<false, true, false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        else if (pooled_fp16)
            block_scores_paged_kernel<true, false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        else
            block_scores_paged_kernel<false, false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_qsa_scores_thread() && scores_multi_on() && active_blocks <= 0 && nq >= 4 && nq <= 32) {
        cudaStream_t st = (cudaStream_t) stream;
        if (nq <= 16) {
            block_scores_thread_decode_r97_kernel<16><<<256, 64, 0, st>>>(pooled, q_idx, steps, (int) nq, max_blocks, scores);
        } else {
            block_scores_thread_decode_r97_kernel<32><<<256, 128, 0, st>>>(pooled, q_idx, steps, (int) nq, max_blocks, scores);
        }
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores r97_thread: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (scores_multi_on() && nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        // QSAROWS: STRATA_QSA_ROWS=1 (exactly) takes block_scores_rows_kernel (NQ<=4, or NQ<=8 under nv8211 SMEM path) - the same bits
        static const bool rows_env = [] { const char* v = std::getenv("STRATA_QSA_ROWS"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
#ifdef STRATA_Q4_OPT
        if (rows_env && !(pooled_fp8 && defer_uncomm) && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, pooled_fp16, pooled_fp8)) return;
        if (scores_halve_on() && !(pooled_fp8 && defer_uncomm)) {
#else
        if (rows_env && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, pooled_fp16)) return;
        if (scores_halve_on()) {   // Turing: block_scores_halve_kernel, the same bits
#endif   // Turing: block_scores_halve_kernel, the same bits
            const cudaStream_t st = (cudaStream_t) stream;
#ifdef STRATA_Q4_OPT
            auto launch_halve = [&](auto tag, auto tag8) {
                constexpr bool FP = decltype(tag)::value;
                constexpr bool F8 = decltype(tag8)::value;
                if (nq <= 1) block_scores_halve_kernel<4, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else if (nq <= 2) block_scores_halve_kernel<8, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else if (nq <= 4) block_scores_halve_kernel<16, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else {   // 5-8 queries: two calls of up to 4 (the register form; each query's scores are its own)
                    block_scores_halve_kernel<16, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, 4, max_blocks, scores);
                    const int rest = (int) nq - 4;
                    const float* q2 = q_idx + 4 * IDX_HEADS * IDX_DIM;
                    const int32_t* st2 = steps + 4 * kStepCount;
                    float* sc2 = scores + 4 * max_blocks;
                    if (rest <= 1) block_scores_halve_kernel<4, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                    else if (rest <= 2) block_scores_halve_kernel<8, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                    else block_scores_halve_kernel<16, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                }
            };
            if (pooled_fp8) launch_halve(std::false_type{}, std::true_type{});
            else if (pooled_fp16) launch_halve(std::true_type{}, std::false_type{});
            else launch_halve(std::false_type{}, std::false_type{});
#else
            auto launch_halve = [&](auto tag) {
                constexpr bool FP = decltype(tag)::value;
                if (nq <= 1) block_scores_halve_kernel<4, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else if (nq <= 2) block_scores_halve_kernel<8, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else if (nq <= 4) block_scores_halve_kernel<16, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
                else {   // 5-8 queries: two calls of up to 4 (the register form; each query's scores are its own)
                    block_scores_halve_kernel<16, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, 4, max_blocks, scores);
                    const int rest = (int) nq - 4;
                    const float* q2 = q_idx + 4 * IDX_HEADS * IDX_DIM;
                    const int32_t* st2 = steps + 4 * kStepCount;
                    float* sc2 = scores + 4 * max_blocks;
                    if (rest <= 1) block_scores_halve_kernel<4, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                    else if (rest <= 2) block_scores_halve_kernel<8, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                    else block_scores_halve_kernel<16, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                }
            };
            if (pooled_fp16) launch_halve(std::true_type{});
            else launch_halve(std::false_type{});
#endif
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores halve: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return;
        }
#ifdef STRATA_Q4_OPT
        if (pooled_fp8 && defer_uncomm)
            block_scores_multi_kernel<false, true, true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        else if (pooled_fp8)
            block_scores_multi_kernel<false, true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        else if (pooled_fp16)
            block_scores_multi_kernel<true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        else
            block_scores_multi_kernel<false, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
#else
        if (pooled_fp16)
            block_scores_multi_kernel<true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        else
            block_scores_multi_kernel<false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
#endif
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (scores_multi_on() && nq > MQ && nq <= MQ16 && active_blocks <= 0 &&
        strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_QSA_BATCH", true)) {
        block_scores_r97_n16_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, scores_early_exit());
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores r97_n16: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
#ifdef STRATA_Q4_OPT
    if (scores_multi_on() && nq > MQ && nq <= 64 && active_blocks <= 0 && !pooled_fp16 && !pooled_fp8) {
#else
    if (scores_multi_on() && nq > MQ && nq <= 64 && active_blocks <= 0) {
#endif
        const int sms = qsa_wide_sm_count();
        const bool ee = scores_early_exit();
        if (nq <= 32) {
            const int64_t target = std::max<int64_t>(64, std::min<int64_t>(512, (int64_t) sms * 2));
            const unsigned gx = (unsigned) std::max<int64_t>(1, std::min<int64_t>(target, (max_blocks + 15) / 16));
            block_scores_wide_l8_kernel<32, 16><<<dim3(gx, 1u), 256, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, ee);
        } else {
            const int64_t target = std::max<int64_t>(64, std::min<int64_t>(512, (int64_t) sms));
            const unsigned gx = (unsigned) std::max<int64_t>(1, std::min<int64_t>(target, (max_blocks + 31) / 32));
            block_scores_wide_l8_kernel<64, 32><<<dim3(gx, 1u), 512, 0, (cudaStream_t) stream>>>(
                pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, ee);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores wide_l8: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // STRATA_SCORES_THREAD: 1 = on (gfx1100, gfx12), 0 = off, unset = on for gfx12 only (gfx1100: off, nothing measured here)
    static const int thread_env = [] {
        const char* value = std::getenv("STRATA_SCORES_THREAD");
        return value == nullptr ? -1 : (std::atoi(value) == 1 ? 1 : 0);
    }();
    // The bound is the ACTUAL live extent. A reserved 256K context never enables this by itself.
    // STRATA_HALO_Q4 (exact and fast form): the same kernel on the Strix Halo (gfx1151) from qsa_halo_scores_min() blocks;
    // with the switch off (or another card) halo is false and the condition is the old one.
    const bool halo = thread_env != 0 && qsa_halo_mode() != 0;
    if (thread_env != 0 && active_blocks >= (halo ? qsa_halo_scores_min() : 16385) && active_blocks <= max_blocks && nq >= 64 &&
        (halo || scores_thread_arch() == 2 || (thread_env == 1 && scores_thread_arch() == 1))) {
        static thread_local bool logged = false;
        if (!logged && (thread_env == -1 || std::getenv("STRATA_SCORES_THREAD_TRACE"))) {
            std::fprintf(stderr, "qsa exact thread: the prompt's block scorer runs as the four-lanes-per-query kernel (nq=%lld active_blocks=%lld "
                                 "capacity=%lld; the same scores bit for bit; STRATA_SCORES_THREAD=0 turns it off)\n",
                         (long long)nq, (long long)active_blocks, (long long)max_blocks);
            logged = true;
        }
        const dim3 tgrid((unsigned)((reach + TS_BR - 1) / TS_BR), (unsigned)((nq + TS_Q - 1) / TS_Q));
        if (pooled_fp16)
            block_scores_thread_kernel<true><<<tgrid, 256, 0, (cudaStream_t)stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        else
            block_scores_thread_kernel<false><<<tgrid, 256, 0, (cudaStream_t)stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned)nq, 32, 0, (cudaStream_t)stream>>>(dead, q_idx, steps,
                                                                            max_blocks, scores);
        const cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            std::fprintf(stderr, "qsa exact thread: %s\n", cudaGetErrorString(error));
            std::exit(1);
        }
        return;
    }
#else
    // prompt calls (an active-block count): the thread-per-head kernel, the same bits (opt-in: scores_thread_on); else the
    // warp kernel below
    if (active_blocks > 0 && scores_thread_on()) {
        const dim3 tgrid((unsigned) ((reach + TS_BR - 1) / TS_BR), (unsigned) ((nq + TS_Q - 1) / TS_Q));
#ifdef STRATA_Q4_OPT
        if (pooled_fp8)
            block_scores_thread_kernel<false, true><<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        else if (pooled_fp16)
            block_scores_thread_kernel<true, false><<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        else
            block_scores_thread_kernel<false, false><<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
#else
        if (pooled_fp16)
            block_scores_thread_kernel<true><<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        else
            block_scores_thread_kernel<false><<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
#endif
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores thread: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
#ifdef STRATA_Q4_OPT
    if (pooled_fp8 && defer_uncomm)
        block_scores_kernel<false, true, true><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
    else if (pooled_fp8)
        block_scores_kernel<false, true, false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
    else if (pooled_fp16)
        block_scores_kernel<true, false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
    else
        block_scores_kernel<false, false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
#else
    if (pooled_fp16)
        block_scores_kernel<true><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
    else
        block_scores_kernel<false><<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks, scores);
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

#ifdef STRATA_Q4_OPT
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, bool pooled_fp16,
                           bool pooled_fp8) {
#else
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, bool pooled_fp16) {
#endif
    if (nq <= 0) return true;
#ifdef STRATA_Q4_OPT
    const int max_rows = (!pooled_fp16 && !pooled_fp8 && strata::nv8211_current()) ? 8 : 4;
#else
    const int max_rows = (!pooled_fp16 && strata::nv8211_current()) ? 8 : 4;
#endif
    if (nq > max_rows || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    cudaStream_t st = (cudaStream_t) stream;
    const int n = (int) nq;
    if (n <= 4) {
#ifdef STRATA_Q4_OPT
        auto launch_rows = [&](auto tag, auto tag8) {
            constexpr bool FP = decltype(tag)::value;
            constexpr bool F8 = decltype(tag8)::value;
            if (n == 1) block_scores_rows_kernel<1, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
            else if (n == 2) block_scores_rows_kernel<2, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
            else if (n == 3) block_scores_rows_kernel<3, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
            else block_scores_rows_kernel<4, FP, F8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
        };
        if (pooled_fp8) launch_rows(std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch_rows(std::true_type{}, std::false_type{});
        else launch_rows(std::false_type{}, std::false_type{});
#else
        auto launch_rows = [&](auto tag) {
            constexpr bool FP = decltype(tag)::value;
            if (n == 1) block_scores_rows_kernel<1, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
            else if (n == 2) block_scores_rows_kernel<2, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
            else if (n == 3) block_scores_rows_kernel<3, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
            else block_scores_rows_kernel<4, FP><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
        };
        if (pooled_fp16) launch_rows(std::true_type{});
        else launch_rows(std::false_type{});
#endif
    } else if (n == 5) {
        block_scores_rows_smem_kernel<5><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    } else if (n == 6) {
        block_scores_rows_smem_kernel<6><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    } else if (n == 7) {
        block_scores_rows_smem_kernel<7><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    } else {
        block_scores_rows_smem_kernel<8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif

    static const bool rows_runs_on = [] {
        const char* v = std::getenv("STRATA_QSA_ROWS_RUNS");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
#ifdef STRATA_Q4_OPT
    if (rows_runs_on && !(rows.pooled_fp8 && rows.defer_uncomm)) {
#else
    if (rows_runs_on) {
#endif
        for (int64_t r0 = 0; r0 < nq;) {
            int64_t r1 = r0 + 1;
            while (r1 < nq && r1 - r0 < 4 &&
                   rows.pooled[r1] == rows.pooled[r0] &&
                   rows.dead[r1] == rows.dead[r0]) {
                ++r1;
            }
            const int64_t m = r1 - r0;
#ifdef STRATA_Q4_OPT
            if (!qsa_block_scores_rows(rows.pooled[r0], rows.dead[r0],
                                       q_idx + r0 * IDX_HEADS * IDX_DIM,
                                       steps + r0 * kStepCount, m, max_blocks, s,
                                       scores + r0 * max_blocks, stream, rows.pooled_fp16, rows.pooled_fp8)) {
#else
            if (!qsa_block_scores_rows(rows.pooled[r0], rows.dead[r0],
                                       q_idx + r0 * IDX_HEADS * IDX_DIM,
                                       steps + r0 * kStepCount, m, max_blocks, s,
                                       scores + r0 * max_blocks, stream, rows.pooled_fp16)) {
#endif
                std::fprintf(stderr, "qsa_block_scores_rows (runs): unsupported geometry\n");
                std::exit(1);
            }
            r0 = r1;
        }
        return;
    }
    static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
#ifdef STRATA_Q4_OPT
    if (rows.pooled_fp8 && rows.defer_uncomm) {
        uint32_t rh_packed = 0u;
        for (int i = 0; i < rows.n && i < MQ; ++i) {
            int rh = i;
            while (rh > 0 && rows.pooled[rh - 1] == rows.pooled[i]) --rh;
            rh_packed |= (static_cast<uint32_t>(rh) & 0xfu) << (i * 4);
        }
        block_scores_multi_kernel<false, true, true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows, rh_packed);
    }
    else if (rows.pooled_fp8)
        block_scores_multi_kernel<false, true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows);
    else if (rows.pooled_fp16)
        block_scores_multi_kernel<true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows);
    else
        block_scores_multi_kernel<false, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows);
#else
    if (rows.pooled_fp16)
        block_scores_multi_kernel<true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows);
    else
        block_scores_multi_kernel<false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows);
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
#ifdef STRATA_Q4_OPT
void qsa_block_scores_rows_paged(const QsaScoreRowsPaged& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                                 int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows_paged: unsupported geometry\n");
        std::exit(1);
    }
#if !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    if (rows.pooled_fp8 && rows.defer_uncomm)
        block_scores_rows_paged_kernel<false, true, true><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            rows, q_idx, steps, (int) nq, max_blocks, scores, early);
    else if (rows.pooled_fp8)
        block_scores_rows_paged_kernel<false, true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            rows, q_idx, steps, (int) nq, max_blocks, scores, early);
    else if (rows.pooled_fp16)
        block_scores_rows_paged_kernel<true, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            rows, q_idx, steps, (int) nq, max_blocks, scores, early);
    else
        block_scores_rows_paged_kernel<false, false><<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
            rows, q_idx, steps, (int) nq, max_blocks, scores, early);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows_paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
#endif

#ifdef STRATA_Q4_OPT
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool pooled_fp16, bool pooled_fp8) {
#else
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool pooled_fp16) {
#endif
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
#if defined(__HIPCC__)
    // AMD: the gfx12 (RDNA4) WMMA scorer, opt-in (STRATA_SELECT_WMMA=1): it selects slightly differently from the warp
    // kernel (254/256 queries the same), so the default keeps the warp kernel; every other target keeps it too (false)
    static const bool wmma_env = [] {
        const char* v = std::getenv("STRATA_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    // STRATA_HALO_Q4 fast form + STRATA_HALO_Q4_SELECT_WMMA=1 (opt-in; STRATA_SELECT_WMMA unset): the same WMMA scorer on the
    // Strix Halo (not bitwise: a few cells flip at the cut-off).  Off by default: the Halo switch keeps the exact scorer.
    static const bool halo_wmma_sub = [] {
        const char* s = std::getenv("STRATA_HALO_Q4_SELECT_WMMA");
        return std::getenv("STRATA_SELECT_WMMA") == nullptr && s != nullptr && s[0] == '1';
    }();
    const int r9700_sel = (std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_SIMT") == nullptr && strata::core::r9700_pf_fast())
                              ? strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_SELECT", 2)
                              : ((std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_SIMT") == nullptr && strata::core::r9700_pf_exact())
                                 ? strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_SELECT", 0) : 0);
    const bool wmma_on = wmma_env || (halo_wmma_sub && qsa_halo_mode() == 2) || (r9700_sel == 2);
    // any HIP card: the FP32 tiled scorer, opt-in as on CUDA (STRATA_SELECT_SIMT=1; another summation order than the
    // warp kernel, so the default keeps the warp kernel).  RX 6900 XT, 256 queries at 128K: 2.71 -> 0.587 ms
    // STRATA_SELECT_SIMT=2 (#2071): block_scores_simt2_kernel, 32 x 128 tiles with the next K chunk in registers (the same
    // bits as =1), as on CUDA.  RX 6900 XT, 2x, 32K / 128K prompt: +1% over =1 (E457)
    // unset: -1.  The community switch (strata/core/amd_community.hpp, STRATA_AMD_COMMUNITY_TUNING, on by default) makes mode 2
    // the default on gfx103x only (RX 6000, where #3073's contributor measured it: 119K prompt -6.5%); any value of the variable wins.
    static const int simt_env = [] {
        const char* v = std::getenv("STRATA_SELECT_SIMT");
        return v == nullptr ? -1 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
    }();
    static const bool community_on = strata::amd_community::tuning_on();
    const int simt_v = simt_env >= 0 ? simt_env : (r9700_sel == 1 ? 2 : (community_on && sel_gfx103_device() ? 2 : 0));
    // STRATA_SELECT_ALT_MIN_TOKENS=N: the simt / WMMA scorer acts only for a read whose reach is at least N tokens (blocks of R = 4);
    // a shorter one keeps the warp kernel.  On the R9700 (p620) neither scorer gains below ~24K tokens and simt2's values move more
    // there, so the gfx12 default sets it (arch_defaults.cpp); the community simt2 default of gfx103x starts at 28,672 tokens, just under the
    // 31K its contributor measured.  Unset: no limit for a scorer the user asked for.
    static const int64_t alt_min_env = [] {
        const char* v = std::getenv("STRATA_SELECT_ALT_MIN_TOKENS");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    if (simt_v != 0 || wmma_on) {
        const int64_t reach_all = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : (r9700_sel > 0 ? (int64_t) 16384 : (simt_env < 0 && simt_v == 2 ? (int64_t) 28672 : (int64_t) 0));
        if (reach_all * R < min_tok) return false;
    }
    if (simt_v != 0 && !(wmma_on && sel_gfx12_device())) {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const bool rdna2 = sel_gfx103_device();
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=%d), tiles %s\n", simt_v,
                         simt_v == 2 ? "simt2 32x128 (#2071)" : rdna2 ? "32/128/16/8 (gfx103x)" : "32/64/32/4");
        if (simt_v == 2) {
            const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
            if (grid.y > 65535) return false;
            block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                       max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                    scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt2): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
        return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream, rdna2);
    }
    if (!wmma_on || !sel_gfx12_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        int dev = 0;
        const bool r97_on = (cudaGetDevice(&dev) == cudaSuccess) && strata::core::r9700_pf_active(dev);
        static const int sel_f16_env = [] {
            const char* e = std::getenv("STRATA_R9700_Q4_PF_SEL_F16");
            return (e != nullptr && e[0] != '\0') ? std::atoi(e) : -1;
        }();
        const int sel_f16 = r97_on ? (sel_f16_env >= 0 ? sel_f16_env : (strata::core::r9700_pf_fast(dev) ? 1 : 0)) : 0;
        if (sel_f16 == 1) {
            static _Float16* s_pf16 = nullptr;
            static int64_t s_pf16_cap = 0;
            const int64_t need = reach * IDX_DIM;
            if (need > s_pf16_cap) {
                if (s_pf16) cudaFree(s_pf16);
                s_pf16 = nullptr; s_pf16_cap = 0;
                if (cudaMalloc((void**) &s_pf16, (size_t) need * sizeof(_Float16)) == cudaSuccess) s_pf16_cap = need;
                else (void) cudaGetLastError();
            }
            if (s_pf16 != nullptr) {
                const int64_t nv8 = need / 8;
                pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(pooled, s_pf16, nv8);
                const int64_t per = (int64_t) 8 * WITER_R97 * 16;
                const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
                block_scores_wmma_f16_r9700_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(s_pf16, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                const int64_t per = (int64_t) 4 * WITER_R97 * 16;
                const dim3 grid((unsigned) ((nq + WQT - 1) / WQT), (unsigned) ((reach + per - 1) / per));
                block_scores_wmma_f16_2s_r9700_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
        } else if (sel_f16 == 2) {
            const int64_t per = (int64_t) 4 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT - 1) / WQT), (unsigned) ((reach + per - 1) / per));
            block_scores_wmma_f16_2s_r9700_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        } else {
            const int64_t per = (int64_t) 4 * WITER * 16;
            const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
            block_scores_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        }
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#else
    int dev = 0;
    int dev_cc_val = 0;
    {   // sm_80 or newer (TF32 / FP16 MMA); an older card keeps the warp kernel
        static std::atomic<int> dev_cc[64];
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        dev_cc_val = dev_cc[dev].load(std::memory_order_acquire);
        if (dev_cc_val == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|select (an A/B arm): the pre-sm_80 kernels on any card, as RTX 20 runs them
            const char* w = std::getenv("STRATA_QSA_WARP");
            dev_cc_val = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 75 : strata::cc_of(major, minor);
            dev_cc[dev].store(dev_cc_val, std::memory_order_release);
        }
        if (dev_cc_val < 80) {
            // no TF32 tensor cores: the FP32 tiled kernel, opt-in (STRATA_SELECT_SIMT=1): its sum order differs from the
            // warp kernel's, so the default stays the caller's warp kernel and the output bytes stay the same
            // STRATA_SELECT_SIMT=2: block_scores_simt2_kernel (the same bits as =1, larger tiles)
            static const int simt = [] {
                const char* v = std::getenv("STRATA_SELECT_SIMT");
                return v == nullptr ? 0 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
            }();
#ifdef STRATA_Q4_OPT
            if (!simt || pooled_fp8) return false;
#else
            if (!simt) return false;
#endif
            const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
            if (simt == 2) {
                // STRATA_SIMT2_TILE=2: 64 x 64 tiles (measured slower: 400K 3.00 vs 2.82 ms)
                static const int tile = [] { const char* v = std::getenv("STRATA_SIMT2_TILE"); return v ? std::atoi(v) : 1; }();
                if (tile != 2) {
                    const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
                    if (grid.y > 65535) return false;
                    if (pooled_fp16)
                        block_scores_simt2_kernel<32, 128, true><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
                    else
                        block_scores_simt2_kernel<32, 128, false><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
                } else {
                    const dim3 grid((unsigned) ((reach + 63) / 64), (unsigned) ((nq + 63) / 64));
                    if (grid.y > 65535) return false;
                    if (pooled_fp16)
                        block_scores_simt2_kernel<64, 64, true><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
                    else
                        block_scores_simt2_kernel<64, 64, false><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
                }
                block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                        scores);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
                return true;
            }
            return pooled_fp16
                ? block_scores_simt<true>(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream, false)
                : block_scores_simt<false>(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream, false);
        }
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // STRATA_SELECT_TC_V2 (#8211's scorer, claimed bitwise the TF32 kernel's): the user's 0 / 1 wins; unset, a card of the #8211 table
    // (strata/core/nv8211.hpp: STRATA_NV8211=0 or the architecture's STRATA_SM*_PERF=0 give the released block_scores_tc_kernel back)
    static const int tc_v2_env = [] {
        const char* v = std::getenv("STRATA_SELECT_TC_V2");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
    const bool tc_v2_on = tc_v2_env >= 0 ? (tc_v2_env != 0) : strata::nv8211_device(dev);
    static const int f16_env = [] {
        const char* v = std::getenv("STRATA_SELECT_F16");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '1' ? 1 : (v[0] == '2' ? 2 : (v[0] == '3' ? 3 : 0));
    }();
    // REVIEW-NV B2b: the Ozaki 3xFP16 scorer (=3) rounds differently from the TF32 scorers (and turns |q| or |k| >= 65520 into NaN in the
    // ordering), so it is opt-in on every card, as =1 / =2 are: STRATA_SELECT_F16=3.  Unset: 0.
#ifdef STRATA_RTX30_CUDA
    const int f16_sel = (f16_env >= 0) ? f16_env : (strata::prefill::rtx30_q4_pf_exp(dev) ? 1 : 0);
#else  // not STRATA_RTX30_CUDA: the base text
    const int f16_sel = (f16_env >= 0) ? f16_env : 0;
#endif  // STRATA_RTX30_CUDA
    const int adev = dev;
    static std::atomic<int> v2_bin_ok[64];
    int bok = v2_bin_ok[adev].load(std::memory_order_acquire);
    if (bok == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        cudaFuncAttributes fa{};
        const bool ok80 = cudaFuncGetAttributes(&fa, block_scores_tc_v2_kernel) == cudaSuccess && fa.binaryVersion >= 80;
        cudaGetLastError();
        bok = ok80 ? 1 : -1;
        v2_bin_ok[adev].store(bok, std::memory_order_release);
    }
#ifdef STRATA_Q4_OPT
    if (qsa_idx_q32_i8_enabled() && !qsa_two_pass_check_on() && dev_cc_val >= 80 && (reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0 &&
        (pooled_fp8 ? ((reinterpret_cast<uintptr_t>(pooled) & 3u) == 0)
                    : (pooled_fp16 ? ((reinterpret_cast<uintptr_t>(pooled) & 7u) == 0)
                                   : ((reinterpret_cast<uintptr_t>(pooled) & 15u) == 0)))) {
        static std::atomic<int> q32_i8_bin_ok[64];
        int iok = q32_i8_bin_ok[adev].load(std::memory_order_acquire);
        if (iok == 0) {
            strata::core::ScopedCaptureRelaxed capture_guard;
            cudaFuncAttributes fa{};
            const bool ok80 =
                cudaFuncGetAttributes(&fa, block_scores_tc_q32_i8_kernel<false>) == cudaSuccess &&
                fa.binaryVersion >= 80;
            cudaGetLastError();
            iok = ok80 ? 1 : -1;
            q32_i8_bin_ok[adev].store(iok, std::memory_order_release);
        }
        const int64_t per_q32 = (int64_t) Q32_NB * Q32_ITER;
        const int64_t btiles_q32 = (reach + per_q32 - 1) / per_q32;
        if (iok > 0 && btiles_q32 <= 65535 && (nq + Q32_QT - 1) / Q32_QT <= 65535) {
            static std::atomic<bool> carve_q32_i8[64];
            if (!carve_q32_i8[adev].load(std::memory_order_acquire)) {
                strata::core::ScopedCaptureRelaxed capture_guard;
                cudaFuncSetAttribute(block_scores_tc_q32_i8_kernel<false, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_q32_i8_kernel<true, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_q32_i8_kernel<false, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_q32_i8[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + Q32_QT - 1) / Q32_QT), (unsigned) btiles_q32);
            if (pooled_fp8) {
                block_scores_tc_q32_i8_kernel<false, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else if (pooled_fp16) {
                block_scores_tc_q32_i8_kernel<true, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                block_scores_tc_q32_i8_kernel<false, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(
                dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_block_scores_tc (q32_i8): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return true;
        }
    }
    static const bool q32_fp8_env = [] {
        const char* q4 = std::getenv("STRATA_Q4_OPT");
        if (q4 != nullptr && q4[0] == '0') return false;
        const char* v = std::getenv("STRATA_QWEN4_QSA_IDX_Q32");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (q32_fp8_env && !qsa_two_pass_check_on() && dev_cc_val >= 89) {
        static std::atomic<int> q32_bin_ok[64];
        int qok = q32_bin_ok[adev].load(std::memory_order_acquire);
        if (qok == 0) {
            strata::core::ScopedCaptureRelaxed capture_guard;
            cudaFuncAttributes fa{};
            const bool ok89 =
                cudaFuncGetAttributes(&fa, block_scores_tc_q32_fp8_kernel<false>) == cudaSuccess &&
                fa.binaryVersion >= 89;
            cudaGetLastError();
            qok = ok89 ? 1 : -1;
            q32_bin_ok[adev].store(qok, std::memory_order_release);
        }
        const int64_t per_q32 = (int64_t) Q32_NB * Q32_ITER;
        const int64_t btiles_q32 = (reach + per_q32 - 1) / per_q32;
        if (qok > 0 && btiles_q32 <= 65535 && (nq + Q32_QT - 1) / Q32_QT <= 65535) {
            static std::atomic<bool> carve_q32[64];
            if (!carve_q32[adev].load(std::memory_order_acquire)) {
                strata::core::ScopedCaptureRelaxed capture_guard;
                cudaFuncSetAttribute(block_scores_tc_q32_fp8_kernel<false, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_q32_fp8_kernel<true, false>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_q32_fp8_kernel<false, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_q32[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + Q32_QT - 1) / Q32_QT), (unsigned) btiles_q32);
            if (pooled_fp8) {
                block_scores_tc_q32_fp8_kernel<false, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else if (pooled_fp16) {
                block_scores_tc_q32_fp8_kernel<true, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                block_scores_tc_q32_fp8_kernel<false, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(
                dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_block_scores_tc (q32_fp8): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return true;
        }
    }
#endif
#ifdef STRATA_Q4_OPT
    if (bok > 0 && !pooled_fp16 && !pooled_fp8 && f16_sel == 3) {
#else
    if (bok > 0 && !pooled_fp16 && f16_sel == 3) {
#endif
        const int64_t per_v2 = (int64_t) TC_NB * TC2_ITER;
        const int64_t btiles_v2 = (reach + per_v2 - 1) / per_v2;
        if (btiles_v2 <= 65535 && (nq + TC_QT - 1) / TC_QT <= 65535) {
            static std::atomic<bool> carve_fp16x3[64];
            if (!carve_fp16x3[adev].load(std::memory_order_acquire)) {
                strata::core::ScopedCaptureRelaxed capture_guard;
                cudaFuncSetAttribute(block_scores_tc_v2_fp16x3_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_fp16x3[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT), (unsigned) btiles_v2);
            block_scores_tc_v2_fp16x3_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
                pooled, q_idx, steps, nq, max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(
                dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (fp16x3): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
#ifdef STRATA_Q4_OPT
    if (bok > 0 && !pooled_fp16 && !pooled_fp8 && (f16_sel == 1 || f16_sel == 2)) {
#else
    if (bok > 0 && !pooled_fp16 && (f16_sel == 1 || f16_sel == 2)) {
#endif
        const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
        const int64_t btiles_f16 = (reach + per_f16 - 1) / per_f16;
        if (btiles_f16 <= 65535 && (nq + TCF_QT - 1) / TCF_QT <= 65535) {
            static std::atomic<bool> carve_f16[64];
            if (!carve_f16[adev].load(std::memory_order_acquire)) {
                strata::core::ScopedCaptureRelaxed capture_guard;
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(block_scores_tc_v2_f16_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                carve_f16[adev].store(true, std::memory_order_release);
            }
            const dim3 grid((unsigned) ((nq + TCF_QT - 1) / TCF_QT), (unsigned) btiles_f16);
            if (f16_sel == 2) {
                block_scores_tc_v2_f16_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                block_scores_tc_v2_f16_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (f16): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    const int64_t per_v2 = (int64_t) TC_NB * TC2_ITER;
    const int64_t btiles_v2 = (reach + per_v2 - 1) / per_v2;
#ifdef STRATA_Q4_OPT
    if (bok > 0 && !pooled_fp16 && !pooled_fp8 && tc_v2_on && btiles_v2 <= 65535) {
#else
    if (bok > 0 && !pooled_fp16 && tc_v2_on && btiles_v2 <= 65535) {
#endif
        static std::atomic<bool> carve_v2[64];
        if (!carve_v2[adev].load(std::memory_order_acquire)) {
            strata::core::ScopedCaptureRelaxed capture_guard;
            cudaFuncSetAttribute(block_scores_tc_v2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            carve_v2[adev].store(true, std::memory_order_release);
        }
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT), (unsigned) btiles_v2);
        block_scores_tc_v2_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc (v2): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#ifdef STRATA_Q4_OPT
    static bool attr[64][3] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int fidx = pooled_fp8 ? 2 : (pooled_fp16 ? 1 : 0);
    if (!attr[adev][fidx]) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        const auto kptr = pooled_fp8 ? block_scores_tc_kernel<false, true>
                        : (pooled_fp16 ? block_scores_tc_kernel<true, false> : block_scores_tc_kernel<false, false>);
        if (cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[adev][fidx] = true;
    }
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    if (pooled_fp8)
        block_scores_tc_kernel<false, true><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else if (pooled_fp16)
        block_scores_tc_kernel<true, false><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else
        block_scores_tc_kernel<false, false><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
#else
    static bool attr[64][2] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int fidx = pooled_fp16 ? 1 : 0;
    if (!attr[adev][fidx]) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        const auto kptr = pooled_fp16 ? block_scores_tc_kernel<true> : block_scores_tc_kernel<false>;
        if (cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[adev][fidx] = true;
    }
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    if (pooled_fp16)
        block_scores_tc_kernel<true><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else
        block_scores_tc_kernel<false><<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
#endif
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    const float tau_prune = qsa_tau_prune();
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids, tau_prune);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

#if !defined(__HIPCC__)
// Only Turing has a retained model measurement for this CUDA dispatch. Other CUDA devices keep the capacity rule
// (the RTX 5070 regression below). Cache the properties per calling thread; layer-split device switches are checked.
static bool topk_active_turing_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const cudaDeviceProp* prop = nullptr;
    if (!per_dev_cuda_props_sel(dev, prop)) return false;
    return (prop->major == 7 && prop->minor == 5) || sm70_default_on(prop->major, prop->minor);
}

static bool topk_active_sm89_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const cudaDeviceProp* prop = nullptr;
    if (!per_dev_cuda_props_sel(dev, prop)) return false;
    return prop->major == 8 && prop->minor == 9;
}
#endif

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
#if defined(__HIPCC__)
    (void) scores; (void) steps; (void) nq; (void) max_blocks; (void) cap; (void) s; (void) ids; (void) stream;
    return false;
#else
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const size_t smem = (size_t) ((max_blocks + CL_N - 1) / CL_N) * sizeof(uint32_t);
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs sm_90+ (the
    // card's, or STRATA_EMULATE_CC's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which. `opt`: the dynamic shared memory opted in.
    static int ok[64] = {};
    static size_t opt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, block_topk_cluster_kernel) == cudaSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        ok[dev] = code ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    if (smem > opt[dev]) {   // a larger capacity: opt in, and check that a cluster of CL_N such CTAs can be resident
        strata::core::ScopedCaptureRelaxed capture_guard;
        int clusters = 0;
        cudaLaunchConfig_t q{};
        cudaLaunchAttribute qa[1];
        qa[0].id = cudaLaunchAttributeClusterDimension;
        qa[0].val.clusterDim.x = CL_N;
        qa[0].val.clusterDim.y = 1;
        qa[0].val.clusterDim.z = 1;
        q.gridDim = dim3(CL_N, 1, 1);
        q.blockDim = dim3(CL_T, 1, 1);
        q.dynamicSmemBytes = smem;
        q.attrs = qa;
        q.numAttrs = 1;
        if (cudaFuncSetAttribute(block_topk_cluster_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&clusters, block_topk_cluster_kernel, &q) != cudaSuccess || clusters < 1) {
            cudaGetLastError();
            return false;    // this capacity takes the one-CTA kernels; a smaller one may still fit
        }
        opt[dev] = smem;
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk cluster: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

#if !defined(__HIPCC__)
// ---- the decode top-k split over many CTAs, for cards without thread-block clusters (Turing: a decode window's 1-6
// queries ran block_topk_wide_kernel on 1-6 SMs, ~230 us a call at 420K cells, RTX 2080 Ti).  A query's blocks are
// cut into chunks of SP_CH; six launches: four radix passes (each chunk adds its 8-bit histogram to the query's global
// one), a count of each chunk's cells above / at the threshold, and the emit.  Each pass's CTAs take the previous
// digit from the complete histogram with block_topk_kernel's rule (the largest digit whose cells at or above it reach
// the width; 0 when none) - pure functions of integer counts, so every CTA finds the same digit, and the threshold,
// `above` and the emitted cells are block_topk_kernel's: identical ids.  STRATA_TOPK_SPLIT=0 keeps the wide kernel.
constexpr int SP_T = 256, SP_W = SP_T / 32, SP_CH = 2048, SP_MAXQ = 16, SP_MAXCH = 512;
__device__ int g_sp_hist[SP_MAXQ][4][256];
__device__ int g_sp_state[5][SP_MAXQ][2];          // after p digits: prefix, above
__device__ int g_sp_cnt[SP_MAXQ][SP_MAXCH][2];     // per chunk: cells above the threshold, cells at it

// the digit of pass `p` from its complete histogram: block_topk_kernel's scan as a parallel suffix sum
__device__ void sp_digit(const int* __restrict__ h, int width, int above, int& digit, int& above_out, int* s_buf) {
    const int t = threadIdx.x;
    // s_buf[d] = sum of h[d'] for d' > d (exclusive suffix), d in 0..255
    const int lane = t & 31, w = t >> 5;
    __shared__ int s_w[SP_W];
    // scan in reverse order: thread t holds element r = 255 - t
    int e = h[255 - t];
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, e, o); if (lane >= o) e += y; }
    if (lane == 31) s_w[w] = e;
    __syncthreads();
    int add = 0;
    for (int i = 0; i < w; ++i) add += s_w[i];
    e += add;                                      // inclusive suffix sum of h from 255 down to r = 255 - t
    s_buf[255 - t] = e;                            // s_buf[r] = sum_{d >= r} h[d]
    __syncthreads();
    // the scan picks the largest d in 1..255 with above + sum_{d' >= d} h >= width, else 0
    __shared__ int s_best;
    if (t == 0) s_best = 0;
    __syncthreads();
    if (t >= 1 && above + s_buf[t] >= width) atomicMax(&s_best, t);
    __syncthreads();
    const int d = s_best;
    digit = d;
    above_out = above + (d == 255 ? 0 : s_buf[d + 1]);   // cells strictly above digit d (the scan's cum)
    if (d == 0) above_out = above + s_buf[1];
    __syncthreads();
}

template <int P>
__global__ void __launch_bounds__(SP_T) topk_split_hist_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks) {
    __shared__ int hist[SP_W][256];
    __shared__ int s_buf[256];
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    uint32_t prefix = 0;
    int above = 0;
    if (P > 0) {
        const int pa = g_sp_state[P - 1][q][0], ab = g_sp_state[P - 1][q][1];
        int d, ab2;
        sp_digit(g_sp_hist[q][P - 1], (int) width, ab, d, ab2, s_buf);
        prefix = (uint32_t) pa | ((uint32_t) d << (24 - 8 * (P - 1)));
        above = ab2;
        if (blockIdx.x == 0 && t == 0) { g_sp_state[P][q][0] = (int) prefix; g_sp_state[P][q][1] = above; }
    } else if (blockIdx.x == 0 && t == 0) {
        g_sp_state[0][q][0] = 0; g_sp_state[0][q][1] = 0;
    }
    if (P == 4 || b0 >= nb) return;
    constexpr int shift = 24 - 8 * (P < 4 ? P : 0);
    const uint32_t hi_mask = P == 0 ? 0u : (0xffffffffu << (P == 0 ? 0 : shift + 8));
    for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
    __syncwarp();
    const float* sc = scores + (int64_t) q * max_blocks;
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    for (int64_t b = b0 + t; b < b1; b += SP_T) {
        const int w = b < n_bid ? R : (int) (n_kv - n_bid * R);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
    }
    __syncthreads();
    int s = 0;
    for (int w2 = 0; w2 < SP_W; ++w2) s += hist[w2][t];
    if (s) atomicAdd(&g_sp_hist[q][P][t], s);
}

// the threshold from pass 3's histogram, then each chunk's cells above / at it
__global__ void __launch_bounds__(SP_T) topk_split_count_kernel(const float* __restrict__ scores,
                                                                const int32_t* __restrict__ steps, int64_t max_blocks) {
    __shared__ int s_buf[256];
    __shared__ int s_r[2][SP_W];
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;
    const int pa = g_sp_state[3][q][0], ab = g_sp_state[3][q][1];
    int d, ab2;
    sp_digit(g_sp_hist[q][3], (int) width, ab, d, ab2, s_buf);
    const uint32_t thr = (uint32_t) pa | (uint32_t) d;
    if (blockIdx.x == 0 && t == 0) { g_sp_state[4][q][0] = (int) thr; g_sp_state[4][q][1] = ab2; }
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    const float* sc = scores + (int64_t) q * max_blocks;
    int gt = 0, eq = 0;
    for (int64_t b = b0 + t; b < b1; b += SP_T) {
        const int w = b < n_bid ? R : (int) (n_kv - n_bid * R);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_r[0][warp] = gt; s_r[1][warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int g2 = 0, e2 = 0;
        for (int w2 = 0; w2 < SP_W; ++w2) { g2 += s_r[0][w2]; e2 += s_r[1][w2]; }
        g_sp_cnt[q][blockIdx.x][0] = g2;
        g_sp_cnt[q][blockIdx.x][1] = e2;
    }
}

// the emit: block_topk_wide_kernel's within a chunk, offset by the chunks before it
__global__ void __launch_bounds__(SP_T) topk_split_emit_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int s_gt[SP_W], s_eq[SP_W];
    __shared__ int s_sel0, s_eqb0;
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (int64_t) q * cap;
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        const int64_t c0 = b0 * R, c1 = (b0 + SP_CH) * R < n_kv ? (b0 + SP_CH) * R : n_kv;
        for (int64_t j = c0 + t; j < c1; j += SP_T) out[j] = (int32_t) j;
        return;
    }
    if (b0 >= nb) return;
    const uint32_t thr = (uint32_t) g_sp_state[4][q][0];
    const int eq_budget = (int) (width - g_sp_state[4][q][1]);
    if (t == 0) {                                      // the cells the chunks before this one select / hold at thr
        int sel = 0, eqb = 0;
        for (int c = 0; c < (int) blockIdx.x; ++c) {
            const int g2 = g_sp_cnt[q][c][0], e2 = g_sp_cnt[q][c][1];
            const int take = eq_budget - eqb < 0 ? 0 : (eq_budget - eqb > e2 ? e2 : eq_budget - eqb);
            sel += g2 + take;
            eqb += e2;
        }
        s_sel0 = sel;
        s_eqb0 = eqb;
    }
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    const int64_t per = (SP_CH / 32) / SP_W;           // rows of 32 blocks per warp
    const int64_t w0 = b0 + (int64_t) warp * 32 * per, w1 = w0 + 32 * per < b1 ? w0 + 32 * per : b1;
    const float* sc = scores + (int64_t) q * max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < w1; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = s_eqb0, sb = s_sel0;
        for (int w2 = 0; w2 < SP_W; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < w1; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < w1 ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

bool topk_split_device() {
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    static const int env = [] { const char* v = std::getenv("STRATA_TOPK_SPLIT"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = (env == 1 || strata::sm75_default(major, minor)) ? 1 : 2;   // Turing, STRATA_SM75_PERF=1
    }
    return ok[dev] == 1;
}

bool qsa_block_topk_split(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                          int32_t* ids, cudaStream_t s) {
    const int64_t nch = (max_blocks + SP_CH - 1) / SP_CH;
    if (nq < 1 || nq > SP_MAXQ || nch > SP_MAXCH) return false;
    static void* hist_ptr[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (hist_ptr[dev] == nullptr && cudaGetSymbolAddress(&hist_ptr[dev], g_sp_hist) != cudaSuccess) {
        cudaGetLastError();
        hist_ptr[dev] = nullptr;
        return false;
    }
    if (cudaMemsetAsync(hist_ptr[dev], 0, (size_t) nq * 4 * 256 * sizeof(int), s) != cudaSuccess) return false;
    const dim3 grid((unsigned) nch, (unsigned) nq);
    topk_split_hist_kernel<0><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<1><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<2><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<3><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_count_kernel<<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_emit_kernel<<<grid, SP_T, 0, s>>>(scores, steps, max_blocks, cap, ids);
    return true;
}
#endif

#if !defined(__HIPCC__)
// ---- the prompt path's top-k with one full read of the scores (Turing).  block_topk_wide_kernel reads a query's scores
// six times (four radix passes, a count, the emit); past ~90K cells that is DRAM traffic (256 queries at 400K: 0.6 GB a
// layer, ~1.5 ms on an RTX 2080 Ti).  Here a CTA first reads every 32nd block and takes the KS-th largest of those keys
// as a bound LB, then reads all blocks once and keeps the ones with key >= LB in shared memory.  When those hold at
// least `width` cells, the width-th largest cell key (block_topk_kernel's threshold) is >= LB, so every block at or
// above the threshold is a candidate: the threshold, `above` and the tie budget computed over the candidates with
// block_topk_kernel's rule are the reference's, and the candidates sorted by block emit the reference's cells in its
// order.  Otherwise (too few cells above LB, or more than SM_CAP candidates) the query is flagged and
// block_topk_wide_kernel<true> runs it.  STRATA_TOPK_SAMPLE=0 keeps the wide kernel alone.
constexpr int TS_STRIDE = 32, TS_CAP = 4096;
// Past TS_CAP * TS_STRIDE blocks (524,288 cells) the sampling stride doubles (64 up to 1M cells, 128 up to 2M) instead of
// failing every query at `ns > TS_CAP`, which handed the whole second half of a 1M prompt to the six-read wide kernel.
// The candidate budget, the threshold and the emit are unchanged, so the ids stay the reference's.
constexpr int TS_STRIDE_MAX = 128;

__device__ __forceinline__ int ts_block_scan(int v, int* s_w) {   // exclusive scan over the CTA's TK_T threads
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_w[w] = x;
    __syncthreads();
    if (w == 0) {
        int y = lane < TK_T / 32 ? s_w[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) y += z; }
        if (lane < TK_T / 32) s_w[lane] = y;   // inclusive warp totals
    }
    __syncthreads();
    const int base = w > 0 ? s_w[w - 1] : 0;
    const int r = base + x - v;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(TK_T) block_topk_sample_kernel(const float* __restrict__ scores,
                                                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                 int64_t cap, int32_t* __restrict__ ids) {
    __shared__ uint32_t s_key[TS_CAP];
    __shared__ int32_t s_idx[TS_CAP];
    __shared__ int hist[256];
    __shared__ int s_w[TK_T / 32];
    __shared__ int s_cnt, s_cells, s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {
        if (t == 0) g_tk_fail[qi] = 0;
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    int ts = TS_STRIDE;                           // the sampling stride: a function of nb, so uniform over the CTA
    while (ts < TS_STRIDE_MAX && nb > (int64_t) TS_CAP * ts) ts <<= 1;
    const int ns = (int) ((nb + ts - 1) / ts);
    if (ns > TS_CAP) { if (t == 0) g_tk_fail[qi] = 1; return; }
    // 1. the bound: the KS-th largest of every ts-th block's key (a block without cells counts as the smallest key)
    for (int i = t; i < ns; i += TK_T) {
        const int64_t b = (int64_t) i * ts;
        s_key[i] = weight(b) ? order_key(sc[b]) : 0u;
    }
    const int ks_want = (int) (2 * ((width + R * ts - 1) / (R * ts)) + 16);
    int need = ks_want < ns ? ks_want : ns;
    uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < ns; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = 0, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = need - cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        need = s_above;
        __syncthreads();
    }
    const uint32_t lb = prefix;
    // 2. one read of every block: the candidates (key >= LB) and their cells
    if (t == 0) { s_cnt = 0; s_cells = 0; }
    __syncthreads();
    for (int64_t b = t; b < nb; b += TK_T) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k >= lb) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < TS_CAP) { s_key[pos] = k; s_idx[pos] = (int32_t) b; }
            atomicAdd(&s_cells, w);
        }
    }
    __syncthreads();
    const int n = s_cnt;
    if (n > TS_CAP || s_cells < width) {   // the bound was too low or too high: the wide kernel takes this query
        if (t == 0) g_tk_fail[qi] = 1;
        return;
    }
    if (t == 0) g_tk_fail[qi] = 0;
    // 3. block_topk_kernel's threshold over the candidates (weighted)
    prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], weight(s_idx[i]));
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);
    // 4. the candidates in block order (bitonic sort; padding sorts last)
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + t; i < n2; i += TK_T) { s_idx[i] = 0x7fffffff; s_key[i] = 0u; }
    __syncthreads();
    for (int kk = 2; kk <= n2; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n2; i += TK_T) {
                const int p = i ^ j;
                if (p > i) {
                    const bool up = (i & kk) == 0;
                    const int a = s_idx[i], b = s_idx[p];
                    if ((a > b) == up) {
                        s_idx[i] = b; s_idx[p] = a;
                        const uint32_t ka = s_key[i]; s_key[i] = s_key[p]; s_key[p] = ka;
                    }
                }
            }
            __syncthreads();
        }
    }
    // 5. the emit: cells above thr, and the first eq_budget cells at thr, in block order
    constexpr int PER = TS_CAP / TK_T;              // candidates per thread, consecutive
    int eqc[PER], gtc[PER];
    int my_eq = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        const int w = i < n ? weight(s_idx[i]) : 0;
        const uint32_t k = s_key[i < n ? i : 0];
        gtc[r] = (i < n && k > thr) ? w : 0;
        eqc[r] = (i < n && k == thr) ? w : 0;
        my_eq += eqc[r];
    }
    int eq_before = ts_block_scan(my_eq, s_w);
    int sel[PER], my_sel = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int left = eq_budget - eq_before;
        const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
        sel[r] = gtc[r] + take;
        my_sel += sel[r];
        eq_before += eqc[r];
    }
    int pos = ts_block_scan(my_sel, s_w);
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        if (sel[r] > 0) {
            const int64_t b = s_idx[i];
            for (int c = 0; c < sel[r]; ++c) out[pos + c] = (int32_t) (b * R + c);
        }
        pos += sel[r];
    }
}

// The prompt path's one-read top-k: STRATA_TOPK_SAMPLE=0 / 1 forces it off / on for any card; unset it is a Turing kernel
// of the series (STRATA_SM75_PERF=1), or enabled on sm_80..sm_120 at >=128K context under STRATA_QSA_LSA_SCAN=1 / STRATA_Q4_ARCH=1.
bool topk_sample_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_TOPK_SAMPLE"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int ok[64] = {};   // 0 unknown, 1 yes (sm70/75), 2 no, 3 sm80+ (active when qsa_lsa_scan_enabled)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        if (strata::sm75_default(major, minor) || sm70_default_on(major, minor)) ok[dev] = 1;
        else if (major >= 8 && major <= 12) ok[dev] = 3;
        else ok[dev] = 2;
    }
    if (ok[dev] == 1) return true;
    if (ok[dev] == 3) return qsa_lsa_scan_enabled();
    return false;
}
#endif
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)

namespace {
constexpr int kF16TopkT = 512;
constexpr int kF16CandCap = 2048;

__device__ __forceinline__ uint16_t h16_order_key(uint16_t h) {
    if ((h & 0x7fffu) > 0x7c00u) return 0u;
    if (h == 0x8000u) return 0x8000u;
    return (h & 0x8000u) ? (uint16_t) (~h) : (uint16_t) (h | 0x8000u);
}

__device__ __forceinline__ int tp_f16_block_scan_512(int val, int* s_warp) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int x = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int wv = lane < (kF16TopkT / 32) ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 1; o < (kF16TopkT / 32); o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv += y;
        }
        if (lane < (kF16TopkT / 32)) s_warp[lane] = wv;
    }
    __syncthreads();
    const int base = warp > 0 ? s_warp[warp - 1] : 0;
    __syncthreads();
    return base + x - val;
}

// Coalesced 2-pass 12+4-bit FP16 top-k paired with tp_score1_i8 + 3-level FP16 sentinels (50% less DRAM read).
// Automatically falls back per-query to exact 4-pass FP32 radix when tiles[qi / TC_QT] != 0 (e.g. kWide overflow).
__global__ void __launch_bounds__(kF16TopkT, 2)
block_topk_f16_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                      int64_t cap, int32_t* __restrict__ ids, const int* __restrict__ tiles) {
    union TopkF16Smem {
        int hist12[4096];
        struct {
            int32_t blk[kF16CandCap];
            uint16_t key[kF16CandCap];
        } cand;
    };
    __shared__ TopkF16Smem u;
    __shared__ int hist_s[256];
    __shared__ int s_w[kF16TopkT / 32];
    __shared__ int s_digit, s_above, s_cand_cnt;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kF16TopkT) out[j] = (int32_t) j;
        return;
    }
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const bool is_full = (tiles != nullptr && tiles[qi / TC_QT] != 0);

    if (is_full) {
        const float* sc = scores + qi * max_blocks;
        const int64_t per = (nb + kF16TopkT - 1) / kF16TopkT;
        const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? (b0 + per) : nb;
        uint32_t prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < 256; i += kF16TopkT) hist_s[i] = 0;
            __syncthreads();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int64_t b = b0; b < b1; ++b) {
                const int w = b < n_bid ? R : w_tail;
                if (w == 0) continue;
                const uint32_t k = order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist_s[(k >> shift) & 255], w);
            }
            __syncthreads();
            if (t == 0) {
                int cum = above, d = 255;
                for (; d > 0; --d) {
                    if (cum + hist_s[d] >= width) break;
                    cum += hist_s[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            prefix |= (uint32_t) s_digit << shift;
            above = s_above;
            __syncthreads();
        }
        const uint32_t thr = prefix;
        const int eq_budget = (int) (width - above);
        int gt = 0, eq = 0;
        for (int64_t b = b0; b < b1; ++b) {
            const int w = b < n_bid ? R : w_tail;
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
        int eq_before = tp_f16_block_scan_512(eq, s_w);
        const int left0 = eq_budget - eq_before;
        const int my_take_eq = left0 <= 0 ? 0 : (left0 > eq ? eq : left0);
        int pos = tp_f16_block_scan_512(gt + my_take_eq, s_w);
        int rem_eq = my_take_eq;
        for (int64_t b = b0; b < b1; ++b) {
            const int w = b < n_bid ? R : w_tail;
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            int take = 0;
            if (k > thr) {
                take = w;
            } else if (k == thr && rem_eq > 0) {
                take = w < rem_eq ? w : rem_eq;
                rem_eq -= take;
            }
            for (int c = 0; c < take; ++c) out[pos + c] = (int32_t) (b * R + c);
            pos += take;
        }
        return;
    }

    // Fast FP16 path: 2 coalesced uint4 reads of uint16_t row_h (50% less DRAM read than FP32).
    const uint16_t* const row_h = reinterpret_cast<const uint16_t*>(scores + qi * max_blocks);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(row_h) & 15u) == 0);
    const int64_t n_bid_v = aligned8 ? (n_bid & ~int64_t(7)) : 0;

    // Pass 1: 4096-bin 12-bit histogram over k >> 4.
    for (int i = t; i < 4096; i += kF16TopkT) u.hist12[i] = 0;
    __syncthreads();
    if (aligned8) {
        const uint4* const rv = reinterpret_cast<const uint4*>(row_h);
        for (int64_t bv = t; bv < (n_bid_v >> 3); bv += kF16TopkT) {
            const uint4 v = rv[bv];
            const uint16_t hs[8] = {
                (uint16_t) (v.x & 0xffffu), (uint16_t) (v.x >> 16),
                (uint16_t) (v.y & 0xffffu), (uint16_t) (v.y >> 16),
                (uint16_t) (v.z & 0xffffu), (uint16_t) (v.z >> 16),
                (uint16_t) (v.w & 0xffffu), (uint16_t) (v.w >> 16),
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&u.hist12[h16_order_key(hs[j]) >> 4], R);
        }
    }
    for (int64_t b = n_bid_v + t; b < n_bid; b += kF16TopkT) {
        atomicAdd(&u.hist12[h16_order_key(row_h[b]) >> 4], R);
    }
    if (t == 0 && w_tail > 0) atomicAdd(&u.hist12[h16_order_key(row_h[n_bid]) >> 4], w_tail);
    __syncthreads();

    // Parallel suffix scan of hist12[4096] across 512 threads (each thread owns 8 bins).
    int bin_sum = 0;
    const int base12 = (511 - t) * 8;   // thread 0 holds highest bins 4088..4095
#pragma unroll
    for (int j = 0; j < 8; ++j) bin_sum += u.hist12[base12 + j];
    const int before12 = tp_f16_block_scan_512(bin_sum, s_w);
    if (before12 < width && before12 + bin_sum >= width) {
        int cum = before12;
        int d12 = base12;
        for (int j = 7; j >= 0; --j) {
            const int c = u.hist12[base12 + j];
            if (cum + c >= width) {
                d12 = base12 + j;
                break;
            }
            cum += c;
        }
        s_digit = d12;
        s_above = cum;
    }
    __syncthreads();
    const int top12 = s_digit;
    const int above12 = s_above;
    if (t < 16) hist_s[t] = 0;
    if (t == 0) s_cand_cnt = 0;
    __syncthreads();

    // Pass 2: low 4-bit histogram for (k >> 4) == top12 + collect candidates (k >> 4) >= top12 into SMEM.
    auto handle_cand = [&](int64_t b, uint16_t h, int w) __attribute__((always_inline)) {
        const uint16_t k = h16_order_key(h);
        const int b12 = (int) (k >> 4);
        if (b12 >= top12) {
            if (b12 == top12) atomicAdd(&hist_s[k & 15], w);
            const int pos = atomicAdd(&s_cand_cnt, 1);
            if (pos < kF16CandCap) {
                u.cand.blk[pos] = (int32_t) b;
                u.cand.key[pos] = k;
            }
        }
    };
    if (aligned8) {
        const uint4* const rv = reinterpret_cast<const uint4*>(row_h);
        for (int64_t bv = t; bv < (n_bid_v >> 3); bv += kF16TopkT) {
            const uint4 v = rv[bv];
            const int64_t bbase = bv << 3;
            const uint16_t hs[8] = {
                (uint16_t) (v.x & 0xffffu), (uint16_t) (v.x >> 16),
                (uint16_t) (v.y & 0xffffu), (uint16_t) (v.y >> 16),
                (uint16_t) (v.z & 0xffffu), (uint16_t) (v.z >> 16),
                (uint16_t) (v.w & 0xffffu), (uint16_t) (v.w >> 16),
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) handle_cand(bbase + j, hs[j], R);
        }
    }
    for (int64_t b = n_bid_v + t; b < n_bid; b += kF16TopkT) handle_cand(b, row_h[b], R);
    if (t == 0 && w_tail > 0) handle_cand(n_bid, row_h[n_bid], w_tail);
    __syncthreads();

    if (t == 0) {
        int cum = above12, d = 15;
        for (; d > 0; --d) {
            if (cum + hist_s[d] >= width) break;
            cum += hist_s[d];
        }
        s_digit = d;
        s_above = cum;
    }
    __syncthreads();
    const uint16_t thr16 = (uint16_t) ((top12 << 4) | s_digit);
    const int eq_budget = (int) (width - s_above);
    const int n_cand = s_cand_cnt;

    if (n_cand <= kF16CandCap) {
        // Bitonic sort candidates by block index ascending and emit directly (zero 3rd DRAM read).
        int n2 = 1;
        while (n2 < n_cand) n2 <<= 1;
        for (int i = n_cand + t; i < n2; i += kF16TopkT) { u.cand.blk[i] = 0x7fffffff; u.cand.key[i] = 0u; }
        __syncthreads();
        for (int kk = 2; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                for (int i = t; i < n2; i += kF16TopkT) {
                    const int p = i ^ j;
                    if (p > i) {
                        const bool up = (i & kk) == 0;
                        const int a = u.cand.blk[i], b = u.cand.blk[p];
                        if ((a > b) == up) {
                            u.cand.blk[i] = b; u.cand.blk[p] = a;
                            const uint16_t ka = u.cand.key[i]; u.cand.key[i] = u.cand.key[p]; u.cand.key[p] = ka;
                        }
                    }
                }
                __syncthreads();
            }
        }
        constexpr int PER = kF16CandCap / kF16TopkT;
        int gtc[PER], eqc[PER], my_eq = 0;
#pragma unroll
        for (int r = 0; r < PER; ++r) {
            const int i = t * PER + r;
            const int b = i < n_cand ? u.cand.blk[i] : 0;
            const int w = i < n_cand ? (b < n_bid ? R : w_tail) : 0;
            const uint16_t k = i < n_cand ? u.cand.key[i] : 0u;
            gtc[r] = (i < n_cand && k > thr16) ? w : 0;
            eqc[r] = (i < n_cand && k == thr16) ? w : 0;
            my_eq += eqc[r];
        }
        int eq_before = tp_f16_block_scan_512(my_eq, s_w);
        int sel[PER], my_sel = 0;
#pragma unroll
        for (int r = 0; r < PER; ++r) {
            const int left = eq_budget - eq_before;
            const int take = left <= 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
            sel[r] = gtc[r] + take;
            my_sel += sel[r];
            eq_before += eqc[r];
        }
        int pos = tp_f16_block_scan_512(my_sel, s_w);
#pragma unroll
        for (int r = 0; r < PER; ++r) {
            const int i = t * PER + r;
            if (sel[r] > 0) {
                const int64_t b = u.cand.blk[i];
                for (int c = 0; c < sel[r]; ++c) out[pos + c] = (int32_t) (b * R + c);
            }
            pos += sel[r];
        }
        return;
    }

    // Overflow-safe ascending emit when > kF16CandCap blocks share top12.
    const int64_t per = (nb + kF16TopkT - 1) / kF16TopkT;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? (b0 + per) : nb;
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = b < n_bid ? R : w_tail;
        if (w == 0) continue;
        const uint16_t k = h16_order_key(row_h[b]);
        if (k > thr16) gt += w;
        else if (k == thr16) eq += w;
    }
    int eq_before = tp_f16_block_scan_512(eq, s_w);
    const int left0 = eq_budget - eq_before;
    const int my_take_eq = left0 <= 0 ? 0 : (left0 > eq ? eq : left0);
    int pos = tp_f16_block_scan_512(gt + my_take_eq, s_w);
    int rem_eq = my_take_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = b < n_bid ? R : w_tail;
        if (w == 0) continue;
        const uint16_t k = h16_order_key(row_h[b]);
        int take = 0;
        if (k > thr16) {
            take = w;
        } else if (k == thr16 && rem_eq > 0) {
            take = w < rem_eq ? w : rem_eq;
            rem_eq -= take;
        }
        for (int c = 0; c < take; ++c) out[pos + c] = (int32_t) (b * R + c);
        pos += take;
    }
}
}  // namespace
#endif

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else (CUDA) the same threads
    // reading them from memory; the same ids. STRATA_TOPK_OLD=1: the original kernel
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    {
        const int* tp_tiles = nullptr;
        if (tp_f16_tag_get_current(scores, max_blocks, tp_tiles)) {
            block_topk_f16_kernel<<<(unsigned) nq, kF16TopkT, 0, (cudaStream_t) stream>>>(
                scores, steps, max_blocks, cap, ids, tp_tiles);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (tp_f16): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    // sm_90+: a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids.
    // STRATA_QSA_CLUSTER=0: the one-CTA kernels below
    static const bool cluster = [] {
        const char* v = std::getenv("STRATA_QSA_CLUSTER");
        return !v || std::atoi(v) != 0;
    }();
    if (cluster && !old && nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#endif
#if !defined(__HIPCC__)
    // Turing decode (a window's few queries, no block count): the split kernels above; the same ids
    if (!old && active_blocks <= 0 && max_blocks >= 16384 && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s) && topk_split_device() &&
        qsa_block_topk_split(scores, steps, nq, max_blocks, cap, ids, (cudaStream_t) stream)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (split): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    // the blocks a query can have: the call's active count when the caller knows it (the prompt path), else the capacity.
    // Decode (no count) keeps the capacity rule and the original register width: nothing changes there.
#if defined(__HIPCC__)
    const bool counted = active_blocks > 0;
#else
    // Turing: --max-context 262144 makes the stride 65538, even while a 131K prompt's active blocks fit in
    // TK_T * TK_PER registers. Use the prefill bound on sm_75, keeping max_blocks as the score-row stride.
    // Other CUDA devices keep 0.1.32's capacity rule: #337 was measured on RDNA4, and RTX 5070 64K prompts were
    // 1-3% slower. Decode/captured graphs omit the bound and never query the device here.
    static const bool capacity_guard = std::getenv("STRATA_TOPK_CAPACITY_GUARD") != nullptr;
    // STRATA_TOPK_ACTIVE_ANY=1 (tests): the Turing dispatch on any CUDA card, so qsa_topk_active_parity checks it
    // on whatever card runs the tests (the kernels are the same on every architecture)
    static const bool any_card = [] { const char* v = std::getenv("STRATA_TOPK_ACTIVE_ANY"); return v && v[0] == '1'; }();
    static const bool active_sm89 = [] { const char* v = std::getenv("STRATA_TOPK_ACTIVE_SM89"); return v && v[0] == '1'; }();
    const bool counted = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks &&
                         (any_card || topk_active_turing_device() || (active_sm89 && topk_active_sm89_device()));
#endif
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
#if defined(__HIPCC__)
    // gfx1201: below ~28K cells (7,168 blocks) the 1,024-thread kernel's fixed cost loses to the ref.  STRATA_TOPK_REG_MIN_BLOCKS
    // moves the line (0: the register kernel always); gfx1151's table sets 4096, the crossover with the cooperative scan.
    // STRATA_HALO_Q4 (exact and fast): use 4096 on the Strix Halo when STRATA_TOPK_REG_MIN_BLOCKS is unset (identical IDs).
    static const int64_t kRegMinEnv = [] {
        const char* v = std::getenv("STRATA_TOPK_REG_MIN_BLOCKS");
        return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    const int64_t kRegMinBlocks = kRegMinEnv >= 0 ? kRegMinEnv : ((qsa_halo_mode() != 0 || strata::core::r9700_pf_active()) ? (int64_t) 4096 : (int64_t) 7168);
    const bool too_small = counted && reach < kRegMinBlocks;
    // campaign3: `reach > fit` no longer forces the ref radix - the wide kernel below takes it (same ids).
    if (old || too_small) {
#else
    constexpr int64_t kWideMinBlocks = 4608;   // RTX 3060: a prompt batch below ~18K cells is faster on the ref
    const bool too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks;
    if (old || too_small) {
#endif
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    // Turing prefill (the `counted` bound) above ~90K cells (22,528 blocks): the wide kernel, which reads the keys
    // coalesced, instead of the register kernel's uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms); the
    // same ids.  STRATA_TOPK_STREAM=0 restores the register kernel there.
    // campaign3: on HIP too (was CUDA-only; gfx11 has no sm_90 cluster path and fell to the ref radix past the
    // register kernel's reach - the deep-decode top-k cost).  Same ids as the ref kernel.
    static const bool turing_wide = [] {
        const char* v = std::getenv("STRATA_TOPK_STREAM");
        return v == nullptr || v[0] != '0';
    }();
    const float tau_prune = qsa_tau_prune();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (qsa_topk_reg_nospill_on()) {
        launch_block_topk_nospill(scores, steps, nq, max_blocks, cap, ids, tau_prune, nullptr, (cudaStream_t) stream,
                                  (active_blocks > 0 && active_blocks <= max_blocks) ? active_blocks : reach);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (nospill): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
#if !defined(__HIPCC__)
    static const int topk_w2_min = [] {
        const char* v = std::getenv("STRATA_TOPK_WIDE_V2");
        if (v != nullptr && v[0] == '0' && v[1] == '\0') return -1;
        if (v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n > 1) return n;
        }
        if (v != nullptr && v[0] != '\0') return 4096;
        return 0;      // unset: decided per card below
    }();
    static const int topk_512_env = [] {
        const char* v = std::getenv("STRATA_TOPK_512");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
    // #8211's top-k kernels (claimed the same ids): the user's switches win; unset, a card of the #8211 table (strata/core/nv8211.hpp)
    // takes the wide v2 kernel from an active reach of 4096 blocks (16K+ cells, 2-pass coalesced float4 12-bit radix + SMEM resolve)
    // and the 512-thread register kernel up to 4096 blocks.
    const bool nv8211 = (topk_w2_min == 0 || topk_512_env < 0) && strata::nv8211_current();
    const int topk_w2_from = topk_w2_min != 0 ? topk_w2_min : (nv8211 ? 4096 : -1);
    const bool topk_512 = topk_512_env >= 0 ? (topk_512_env != 0) : nv8211;
    const bool has_active = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks;
    const int64_t act_reach = has_active ? active_blocks : reach;
    if (has_active && topk_w2_from >= 0 && act_reach >= topk_w2_from) {
        block_topk_wide_v2_kernel<<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (w2): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (has_active && topk_512 && act_reach <= 512 * 8) {
        block_topk_reg512_kernel<8, 2><<<(unsigned) nq, 512, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (512): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#else
    if (strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_TOPK_V2", true) && reach >= 4096) {
        block_topk_wide_v2_kernel<<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (w2 hip): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    if (reach > fit || (turing_wide && counted && reach > 22528)) {   // past the register kernel's reach, or Turing's band
#if !defined(__HIPCC__)
        const bool lsa_sample = qsa_lsa_scan_enabled() && nq <= TS_MAXQ && act_reach >= 32768 && topk_sample_on();
        if (((counted && nq <= TS_MAXQ && reach > 28672 && topk_sample_on()) || lsa_sample)) {   // one read of the scores
            block_topk_sample_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
            block_topk_wide_kernel<true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids, tau_prune);
        } else
#endif
        block_topk_wide_kernel<false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids, tau_prune);
    } else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids, tau_prune);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids, tau_prune);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

#if !defined(__HIPCC__)
// STRATA_SCORES_DX: 0 off, 1 on for any CUDA card; unset: on for compute capability 6.x (block_scores_dx_kernel).
// `sms`: the device's multiprocessors (the grid: as many CTAs as fit on each).
static bool scores_dx_device(int& sms) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_SCORES_DX");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    const cudaDeviceProp* prop = nullptr;
    if (!per_dev_cuda_props_sel(dev, prop)) { sms = 0; return false; }
    const bool pascal = strata::cc_major_of(prop->major) == 6;
    sms = prop->multiProcessorCount;
    return sms > 0 && (env > 0 || pascal);
}

template <int NQ, bool FP16 = false>
static void scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                             float* scores, int sms, cudaStream_t st) {
    const size_t smem = (size_t) (DX_NB * DX_KS + NQ * IDX_HEADS * IDX_DIM + NQ * IDX_HEADS * DX_NB) * sizeof(float);
    static thread_local int per_sm[64][9][2] = {};       // CTAs per multiprocessor, by device, NQ, FP16
    int dev = 0;
    cudaGetDevice(&dev);
    int& occ = per_sm[dev & 63][NQ][FP16 ? 1 : 0];
    if (occ == 0 && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, block_scores_dx_kernel<NQ, FP16>, DX_T, smem) !=
                         cudaSuccess || occ < 1)) {
        cudaGetLastError();
        occ = 2;
    }
    const int64_t tiles = (max_blocks + DX_NB - 1) / DX_NB, want = (int64_t) occ * sms;
    const unsigned grid = (unsigned) (want < tiles ? want : tiles);
    block_scores_dx_kernel<NQ, FP16><<<grid, DX_T, smem, st>>>(pooled, q_idx, steps, max_blocks, scores);
}

static bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                int64_t nq, int64_t max_blocks, float* scores, void* stream, bool pooled_fp16 = false) {
    int sms = 0;
    if (nq < 1 || nq > MQ || !scores_dx_device(sms)) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    auto launch_dx = [&](auto tag) {
        constexpr bool FP = decltype(tag)::value;
        switch (nq) {
            case 1: scores_dx_launch<1, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            case 2: scores_dx_launch<2, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            case 3: scores_dx_launch<3, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            case 4: scores_dx_launch<4, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            case 5: scores_dx_launch<5, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            case 6: scores_dx_launch<6, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            case 7: scores_dx_launch<7, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
            default: scores_dx_launch<8, FP>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        }
    };
    if (pooled_fp16) launch_dx(std::true_type{});
    else launch_dx(std::false_type{});
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (dx): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

#if !defined(__HIPCC__)
// STRATA_TOPK_MULTI: 0 off, 1 on for any CUDA card and capacity; unset: on for compute capability 6.x past the register
// kernel's reach (GP100: 0.39 -> 0.04 ms per call at 300K cells; see block_topk_multi_hist_kernel)
static int topk_multi_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_TOPK_MULTI");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env >= 0) return env != 0 ? 1 : 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return 0; }
    const cudaDeviceProp* prop = nullptr;
    if (!per_dev_cuda_props_sel(dev, prop)) return 0;
    return strata::cc_major_of(prop->major) == 6 ? 2 : 0;
}

static bool qsa_block_topk_multi(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 int32_t* ids, void* stream, int32_t* scratch) {
    // CTAs per query from the capacity (the grid is fixed in a captured graph; each CTA's share follows n_bid): one per
    // 2,048 blocks, at most MT_NMAX. STRATA_TOPK_MULTI_N: a fixed count (tests)
    static const int n_env = [] { const char* v = std::getenv("STRATA_TOPK_MULTI_N"); return v ? std::atoi(v) : 0; }();
    int64_t n = n_env > 0 ? n_env : (max_blocks + 2047) / 2048;
    n = n < 1 ? 1 : n > MT_NMAX ? MT_NMAX : n;
    const dim3 grid((unsigned) n, (unsigned) nq);
    const cudaStream_t st = (cudaStream_t) stream;
    block_topk_multi_hist_kernel<0><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<1><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<2><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<3><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_count_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_emit_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, cap, ids, scratch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

// ---- STRATA_SELECT_LONG (verify.cpp, opt-in): the decode select past ~64K cells.  Outside the SM60 build (and on HIP)
// these are the plain calls; the scratch is never asked for.
int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
#if !defined(__HIPCC__)
    return (nq < MT_MAXQ ? nq : MT_MAXQ) * (int64_t) MT_Q_INTS;
#else
    (void) nq;
    return 0;
#endif
}

void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch) {
#if !defined(__HIPCC__)
    // several CTAs per query through the caller's scratch (decode calls: no active count, a few queries)
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
#ifdef STRATA_Q4_OPT
    const int* tp_tiles_long = nullptr;
    if (tp_f16_tag_get_current(scores, max_blocks, tp_tiles_long)) {
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
        return;
    }
#endif
    if (nq > 0 && multi_scratch != nullptr && !old && active_blocks <= 0 && nq <= MT_MAXQ && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s)) {
        const int mode = topk_multi_mode();
        if ((mode == 1 || (mode == 2 && max_blocks > (int64_t) TK_T * TK_PER)) &&
            qsa_block_topk_multi(scores, steps, nq, max_blocks, cap, ids, stream, multi_scratch))
            return;
    }
#else
    (void) multi_scratch;
#endif
    qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
}

void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
#ifdef STRATA_Q4_OPT
                           bool pooled_fp16, const int32_t* page_table, bool pooled_fp8, bool defer_uncomm) {
#else
                           bool pooled_fp16) {
#endif
#ifdef STRATA_Q4_OPT
#if !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    if (page_table != nullptr) {
        qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, pooled_fp16,
                         page_table, pooled_fp8, defer_uncomm);
        return;
    }
#endif
#if !defined(__HIPCC__)
#ifdef STRATA_Q4_OPT
    if (!pooled_fp8 && nq > 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R && scores_multi_on() &&
        nq <= MQ && active_blocks <= 0 &&
        qsa_block_scores_dx(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream, pooled_fp16))
        return;
#else
    if (nq > 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R && scores_multi_on() &&
        nq <= MQ && active_blocks <= 0 &&
        qsa_block_scores_dx(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream, pooled_fp16))
        return;
#endif
#endif
#ifdef STRATA_Q4_OPT
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, pooled_fp16, nullptr,
                     pooled_fp8, defer_uncomm);
#else
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks, pooled_fp16);
#endif
}

// ==== STRATA_SELECT_TWO_PASS (the prompt path's block scores in two precisions; qsa_two_pass.hpp has the bound) ====
// qsa_block_scores_tc computes every block score in 3xTF32.  Here every block is scored once in single-pass TF32
// (S1), a per-block bound eps encloses today's 3xTF32 score S3 in [S1 - eps, S1 + eps], and only the blocks whose
// interval reaches the query's top-k cut-off are scored again, with block_scores_tc_kernel's arithmetic, bit for bit.
// qsa_block_topk then reads a row whose every block lies on the same side of the threshold as in today's row and
// whose blocks at the threshold hold today's exact scores: the same threshold, the same ties, the same cells.  The row
// itself is not today's (kept blocks hold S1), so it is for qsa_block_topk only: nothing else reads m.sel_scores.
#if !defined(__HIPCC__)
__device__ unsigned long long g_tp_stats[two_pass::kStatCount];

namespace {
namespace tp = strata::kernels::two_pass;

constexpr int TP1_ITER = 8;      // 32-block tiles per single-pass CTA (its query fragments are loaded once)
constexpr int TPB_T = 512;       // the band kernel's threads (one query per CTA)
static_assert(TPB_T == IDX_HEADS * IDX_DIM, "the band kernel reads one query element per thread");

__device__ __forceinline__ float tp_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float tp_key_float(uint32_t k) {   // order_key's inverse (keys of non-NaN floats)
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// The single-pass enclosure of block b's 3xTF32 score from its single-pass score s: [lo, hi], eps rounded up and the
// ends rounded outwards.  False: no bound (a non-finite score, norm or coefficient, or a bound past kMaxEps).
__device__ __forceinline__ bool tp_interval(float s, float2 kn, float P, float Q, float& lo, float& hi, float& e) {
    e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
    if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) return false;
    lo = __fsub_rd(s, e);
    hi = __fadd_ru(s, e);
    return true;
}

#ifdef STRATA_Q4_OPT
// Materialize paged pooled indexer keys [0, n_blocks) into contiguous scratch plus zero-padded row n_blocks.
// 8 warps/CTA, 1 warp per logical block: 100% uniform warp control flow, coalesced 256 B (FP16) / 512 B (FP32) ops.
template <bool FP16, bool FP8 = false>
__global__ void __launch_bounds__(256)
qsa_gather_paged_pooled_kernel(const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
                               int64_t n_blocks, void* __restrict__ dst) {
    const int lane = threadIdx.x & 31;
    const int64_t stride = (int64_t) gridDim.x * 8;
    for (int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5); b <= n_blocks; b += stride) {
        int32_t pb = -1;
        if (lane == 0 && b < n_blocks) pb = page_table[b];
        pb = __shfl_sync(0xffffffffu, pb, 0);
        if constexpr (FP8) {
            uint32_t v = 0u;
            if (pb >= 0) v = reinterpret_cast<const uint32_t*>(pooled)[(size_t) pb * (IDX_DIM / 4) + lane];
            reinterpret_cast<uint32_t*>(dst)[(size_t) b * (IDX_DIM / 4) + lane] = v;
        } else if constexpr (FP16) {
            uint2 v = make_uint2(0u, 0u);
            if (pb >= 0) v = reinterpret_cast<const uint2*>(pooled)[(size_t) pb * (IDX_DIM / 4) + lane];
            reinterpret_cast<uint2*>(dst)[(size_t) b * (IDX_DIM / 4) + lane] = v;
        } else {
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (pb >= 0) v = reinterpret_cast<const float4*>(pooled)[(size_t) pb * (IDX_DIM / 4) + lane];
            reinterpret_cast<float4*>(dst)[(size_t) b * (IDX_DIM / 4) + lane] = v;
        }
    }
}
#endif

// The key norms (upper bounds): per pooled block |tf32(k)| and |tf32(k - tf32(k))|, the split block_scores_tc_kernel
// makes, in double with every operation rounded up; a non-finite norm becomes +inf (its blocks are never bounded).
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(256) tp_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                      float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
#ifdef STRATA_Q4_OPT
    const float4 v = load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
#else
    const float4 v = load_pooled_f4<FP16>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
#endif
    const float x[4] = {v.x, v.y, v.z, v.w};
    double sh = 0.0, sl = 0.0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float h = __uint_as_float(tf32_hi(x[j]));
        const float l = __uint_as_float(tf32_hi(x[j] - h));
        sh = __dadd_ru(sh, __dmul_ru((double) h, (double) h));
        sl = __dadd_ru(sl, __dmul_ru((double) l, (double) l));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
        sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
    }
    if (lane == 0) {
        float kh = __double2float_ru(__dsqrt_ru(sh)), kl = __double2float_ru(__dsqrt_ru(sl));
        if (!(kh <= FLT_MAX)) kh = tp_inf();
        if (!(kl <= FLT_MAX)) kl = tp_inf();
        kn[b] = make_float2(kh, kl);
    }
}

// Pass 1: S1 = sum over the heads of relu(tf32(q) . tf32(k)), one MMA per step (block_scores_tc_kernel makes three).
// Warp h is head h and keeps its 16 steps of A fragments in registers; a CTA is one 16-query tile (blockIdx.x, so the
// CTAs that run together read the same keys) and TP1_ITER tiles of 32 blocks.  Blocks < n_bid only, as today; the
// tail block is block_scores_tail_kernel's.  Also clears the tile flags the band kernel sets.
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(128) tp_score1_kernel(const float* __restrict__ pooled,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t nq,
                                                        int64_t max_blocks, int64_t reach, float* __restrict__ out,
                                                        int* __restrict__ tiles) {
    __shared__ __align__(16) uint32_t sK[TC_NB * TC_KS];
    __shared__ float red[IDX_HEADS][TC_QT][TC_NB + 1];
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    if (blockIdx.y == 0 && t == 0) tiles[blockIdx.x] = 0;
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    uint32_t a[16][4];   // rows gid and gid + 8, k = 8s + tig and 8s + tig + 4 (the m16n8k8 A fragment)
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            a[s][0] = tf32_hi(r0 ? qa[8 * s] : 0.f);
            a[s][1] = tf32_hi(r1 ? qb[8 * s] : 0.f);
            a[s][2] = tf32_hi(r0 ? qa[8 * s + 4] : 0.f);
            a[s][3] = tf32_hi(r1 ? qb[8 * s + 4] : 0.f);
        }
    }
    __syncthreads();
    int hi_nbid = 0;
    for (int i = 0; i < TC_QT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    for (int it = 0; it < TP1_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TP1_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();                              // the previous tile's sK and red reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#ifdef STRATA_Q4_OPT
            if (b0 + r < hi_nbid) v = load_pooled_f4<FP16, FP8>(pooled, (size_t) (b0 + r) * (IDX_DIM / 4) + c);
#else
            if (b0 + r < hi_nbid) v = load_pooled_f4<FP16>(pooled, (size_t) (b0 + r) * (IDX_DIM / 4) + c);
#endif
            *reinterpret_cast<uint4*>(sK + r * TC_KS + c * 4) =
                make_uint4(tf32_hi(v.x), tf32_hi(v.y), tf32_hi(v.z), tf32_hi(v.w));
        }
        __syncthreads();
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = sK + (n * 8 + gid) * TC_KS + 8 * s + tig;
                const uint32_t b[2] = {kr[0], kr[4]};
                mma_tf32(acc[n], a[s], b);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e / TC_NB, c = e % TC_NB;
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= s_nbid[r] || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
}

#ifdef STRATA_Q4_OPT
// Opt-in Pass-1 TF32-TC 4-CTA/SM scorer (STRATA_QSA_TP_SCORE1_4CTA=1, default=0, sm_80+):
//   - Unions non-overlapping sK (16,384 B, XOR-swizzled) and red (8,192 B, XOR-swizzled) + s_nbid (64 B)
//     for 16,448 B SMEM (<= 24,576 B cliff -> 4 CTAs/SM at REG <= 128, +33% occupancy on sm_89 and sm_86).
//   - Vectorizes q_idx and pooled (FP32/FP16/FP8) global loads to 128-bit LDG.128, replaces scalar sK loads
//     with ldmatrix.sync.aligned.m8n8.x4.b16, and reduces head scores with 0-conflict LDS.128 + STG.128.
//   - Preserves bit-exact TF32 MMA and head summation order against tp_score1_kernel (0-ULP, KL == 0.0).
struct SmemTpScore1_4Cta {
    union {
        __align__(16) uint32_t sK[TC_NB][IDX_DIM];
        __align__(16) float red[IDX_HEADS][TC_QT][TC_NB];
    } u;
    __align__(16) int s_nbid[TC_QT];
};
static_assert(sizeof(SmemTpScore1_4Cta) == 16448, "tp_score1_4cta_kernel SMEM must stay <= 24576 B for 4 CTAs/SM");

__device__ __forceinline__ void tp4_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if STRATA_SEL_SM80
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
    (void) smem;
    __trap();
#endif
}

template <bool FP16 = false, bool FP8 = false>
__global__ void __launch_bounds__(128, 4) tp_score1_4cta_kernel(const float* __restrict__ pooled,
                                                                 const float* __restrict__ q_idx,
                                                                 const int32_t* __restrict__ steps, int64_t nq,
                                                                 int64_t max_blocks, int64_t reach,
                                                                 float* __restrict__ out, int* __restrict__ tiles) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out; (void) tiles;
    __trap();
#else
    __shared__ SmemTpScore1_4Cta sm;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    if (blockIdx.y == 0 && t == 0) tiles[blockIdx.x] = 0;
    if (t < TC_QT) sm.s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;

    // Coalesced LDG.128 staging of q_idx (2 heads per pass into 16 KB sK) -> ldmatrix.m8n8.x4 into a[16][4].
    uint32_t a[16][4];
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = t + k * 128;
            const int r32 = idx >> 5;
            const int col4 = idx & 31;
            const int lh = r32 >> 4;
            const int qr = r32 & 15;
            const int64_t qi = q0 + qr;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qi < nq) {
                v = *reinterpret_cast<const float4*>(
                    q_idx + qi * (IDX_HEADS * IDX_DIM) + (hp * 2 + lh) * IDX_DIM + col4 * 4);
            }
            *reinterpret_cast<uint4*>(&sm.u.sK[r32][(col4 ^ (r32 & 7)) << 2]) =
                make_uint4(tf32_hi(v.x), tf32_hi(v.y), tf32_hi(v.z), tf32_hi(v.w));
        }
        __syncthreads();
        if ((h >> 1) == hp) {
            const int ar = (h & 1) * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
            const int ac_base = lane >> 4;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const int ac4 = (2 * s + ac_base) ^ (ar & 7);
                tp4_ldsm_x4(a[s], &sm.u.sK[ar][ac4 << 2]);
            }
        }
        __syncthreads();
    }

    int hi_nbid = sm.s_nbid[lane & 15];
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, off));

    const int br0 = (lane & 7) + 8 * (lane >> 4);
    const int br1 = 16 + br0;
    const int bc_bit = (lane >> 3) & 1;

    for (int it = 0; it < TP1_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TP1_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        if (it > 0) __syncthreads();
        if constexpr (FP8) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int idx = t + k * 128;
                const int r = idx >> 3;
                const int c16 = idx & 7;
                const uint4 u = (b0 + r < hi_nbid)
                    ? reinterpret_cast<const uint4*>(pooled)[(size_t) (b0 + r) * (IDX_DIM / 16) + c16]
                    : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = e4m3x4_to_f4_dev(uw[j]);
                    const int col4 = c16 * 4 + j;
                    *reinterpret_cast<uint4*>(&sm.u.sK[r][(col4 ^ (r & 7)) << 2]) =
                        make_uint4(tf32_hi(v.x), tf32_hi(v.y), tf32_hi(v.z), tf32_hi(v.w));
                }
            }
        } else if constexpr (FP16) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = t + k * 128;
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const uint4 u = (b0 + r < hi_nbid)
                    ? reinterpret_cast<const uint4*>(pooled)[(size_t) (b0 + r) * (IDX_DIM / 8) + c8]
                    : make_uint4(0u, 0u, 0u, 0u);
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                const float2 f2 = __half22float2(h2[2]);
                const float2 f3 = __half22float2(h2[3]);
                const int col4_0 = c8 * 2;
                const int col4_1 = col4_0 + 1;
                *reinterpret_cast<uint4*>(&sm.u.sK[r][(col4_0 ^ (r & 7)) << 2]) =
                    make_uint4(tf32_hi(f0.x), tf32_hi(f0.y), tf32_hi(f1.x), tf32_hi(f1.y));
                *reinterpret_cast<uint4*>(&sm.u.sK[r][(col4_1 ^ (r & 7)) << 2]) =
                    make_uint4(tf32_hi(f2.x), tf32_hi(f2.y), tf32_hi(f3.x), tf32_hi(f3.y));
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = t + k * 128;
                const int r = idx >> 5;
                const int col4 = idx & 31;
                const float4 v = (b0 + r < hi_nbid)
                    ? reinterpret_cast<const float4*>(pooled)[(size_t) (b0 + r) * (IDX_DIM / 4) + col4]
                    : make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<uint4*>(&sm.u.sK[r][(col4 ^ (r & 7)) << 2]) =
                    make_uint4(tf32_hi(v.x), tf32_hi(v.y), tf32_hi(v.z), tf32_hi(v.w));
            }
        }
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int bc = 2 * s + bc_bit;
            uint32_t b01[4], b23[4];
            tp4_ldsm_x4(b01, &sm.u.sK[br0][(bc ^ (br0 & 7)) << 2]);
            tp4_ldsm_x4(b23, &sm.u.sK[br1][(bc ^ (br1 & 7)) << 2]);
            mma_tf32(acc[0], a[s], &b01[0]);
            mma_tf32(acc[1], a[s], &b01[2]);
            mma_tf32(acc[2], a[s], &b23[0]);
            mma_tf32(acc[3], a[s], &b23[2]);
        }
        __syncthreads();   // sK reads complete across all warps before aliasing union to red

#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const int sw = (((c >> 2) ^ ((gid & 3) << 1)) << 2) | (c & 3);
            *reinterpret_cast<float2*>(&sm.u.red[h][gid][sw]) =
                make_float2(acc[n][0] > 0.0f ? acc[n][0] : 0.0f, acc[n][1] > 0.0f ? acc[n][1] : 0.0f);
            *reinterpret_cast<float2*>(&sm.u.red[h][gid + 8][sw]) =
                make_float2(acc[n][2] > 0.0f ? acc[n][2] : 0.0f, acc[n][3] > 0.0f ? acc[n][3] : 0.0f);
        }
        __syncthreads();

        const int r = t >> 3;
        const int col4 = t & 7;
        const int64_t qi = q0 + r;
        const int64_t b = b0 + col4 * 4;
        if (qi < nq) {
            const int64_t lim = max_blocks < (int64_t) sm.s_nbid[r] ? max_blocks : (int64_t) sm.s_nbid[r];
            if (b < lim) {
                const int sw = (col4 ^ ((r & 3) << 1)) << 2;
                float4 s = *reinterpret_cast<const float4*>(&sm.u.red[0][r][sw]);
#pragma unroll
                for (int h2 = 1; h2 < IDX_HEADS; ++h2) {
                    const float4 v = *reinterpret_cast<const float4*>(&sm.u.red[h2][r][sw]);
                    s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
                }
                float* dst = out + qi * max_blocks + b;
                if (b + 4 <= lim && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0)) {
                    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};\n"
                                 :: "l"(dst), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w) : "memory");
                } else {
                    if (b + 0 < lim) dst[0] = s.x;
                    if (b + 1 < lim) dst[1] = s.y;
                    if (b + 2 < lim) dst[2] = s.z;
                    if (b + 3 < lim) dst[3] = s.w;
                }
            }
        }
    }
#endif
}
#endif

#ifdef STRATA_Q4_OPT
// Opt-in Pass-1 FP16-TC m16n8k16 scorer (STRATA_QWEN4_QSA_TPSCORE_FP16_TC=1, default=0, sm_80+):
//   - 165 TFLOPS FP16 m16n8k16 (FP32 acc) vs 82.6 TFLOPS TF32 m16n8k8 (2x peak TC throughput)
//   - Power-of-two per-(query, head) prescale (exact exponent shift, 0 rounding error) so FP16 mantissa
//     matches TF32's 10-bit precision across the full FP32 dynamic range, preserving tp_band_kernel's
//     exact |S1 - S3| <= eps enclosure (0 top-k mismatches under STRATA_SELECT_TWO_PASS_CHECK=1).
//   - 1-pass float4 q_idx load with 4-lane warp shuffle, wave-sized persistent block loop (amortizes
//     q_idx prologue across full context), double-buffered XOR-swizzled sK[2][16][16] (8 KB) via
//     cp.async.cg.shared.global (POOLED_FP16=true) + ldmatrix.sync.aligned.m8n8.x4 + XOR-swizzled
//     8 KB red (0-way STS.64 & LDS.64) + vectorized float2 output stores -> 16.5 KB SMEM,
//     __launch_bounds__(128, 4), 0 spills.
constexpr int TPF_QT = 32;
constexpr int TPF_NB = 16;

struct SmemTpFp16Tc {
    uint4 sK[2][TPF_NB][IDX_DIM / 8];           //  8,192 B (2x 16x128 FP16, XOR-swizzled by r & 7)
    float2 red[IDX_HEADS][TPF_QT][TPF_NB / 2];  //  8,192 B (XOR-swizzled by ((r & 1) ^ ((r >> 1) & 1)) << 2)
    float sKScale[2][TPF_NB];                   //    128 B (power-of-two key scale when !POOLED_FP16)
};

__device__ __forceinline__ void tp_pow2_prescale(float amax, float& inv_s, float& fwd_s) {
    if (amax == 0.0f) {
        inv_s = 0.0f;
        fwd_s = 0.0f;
        return;
    }
    if (!(amax <= FLT_MAX)) {
        inv_s = 1.0f;
        fwd_s = 1.0f;
        return;
    }
    const int e = (int) ((__float_as_uint(amax) >> 23) & 0xffu) - 127;
    int p = 12 - e;
    if (p > 126) p = 126;
    if (p < -126) p = -126;
    inv_s = __uint_as_float((uint32_t) (p + 127) << 23);
    fwd_s = __uint_as_float((uint32_t) (-p + 127) << 23);
}

__device__ __forceinline__ int tp_red_swz(int r) {
    return ((r & 1) ^ ((r >> 1) & 1)) << 2;
}

template <bool POOLED_FP16, bool POOLED_FP8 = false>
__global__ void __launch_bounds__(128, 4)
tp_score1_fp16tc_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                        const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                        int iters_per_cta, float* __restrict__ out, int* __restrict__ tiles) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach;
    (void) iters_per_cta; (void) out; (void) tiles;
    __trap();
#else
    __shared__ __align__(16) SmemTpFp16Tc S;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TPF_QT;
    if (blockIdx.y == 0) {
        if (t == 0) tiles[blockIdx.x * 2] = 0;
        if (t == 1 && q0 + TC_QT < nq) tiles[blockIdx.x * 2 + 1] = 0;
    }
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    const int64_t b_first = (int64_t) blockIdx.y * (int64_t) iters_per_cta * TPF_NB;
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;
    const int64_t b_end = b_lim < reach ? b_lim : reach;
    int n_iters = (int) ((b_end - b_first + TPF_NB - 1) / TPF_NB);
    if (n_iters > iters_per_cta) n_iters = iters_per_cta;

    const int cp_r0 = t >> 4;
    const int cp_c = t & 15;
    const int cp_cs = cp_c ^ (cp_r0 & 7);

    auto issue_cp_async = [&](int stage, int64_t tile_b0) __attribute__((always_inline)) {
        const uint4* gbase = reinterpret_cast<const uint4*>(pooled);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = cp_r0 + p * 8;
            const int64_t b = tile_b0 + r;
            const bool valid = b < b_end;
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&S.sK[stage][r][cp_cs]));
            const void* gp = gbase + (valid ? (size_t) b * (IDX_DIM / 8) + cp_c : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(sa), "l"(gp), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Prefetch first key tile while loading & prescaling q_idx in a single float4 pass
    if constexpr (POOLED_FP16) {
        issue_cp_async(0, b_first);
    }

    // Coalesced 1-pass q_idx load: warp h uses its own 2,048 B S.red[h] scratch (0 barriers, 0 conflicts).
    // Each query row is loaded by all 32 lanes (1 coalesced 512 B LDG.128 per row -> 24x fewer L1/L2 txns).
    uint32_t aq[2][8][4];
    float q_scale[2][2];
    uint2* sQ_u2 = reinterpret_cast<uint2*>(&S.red[h][0][0]);
    const uint32_t* sQ_u32 = reinterpret_cast<const uint32_t*>(&S.red[h][0][0]);
    const int q_rswz = gid << 2;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float my_fwd = 0.0f;
            const int64_t rbase = q0 + m * 16 + half * 8;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int64_t row = rbase + rr;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (row < nq) {
                    v = reinterpret_cast<const float4*>(q_idx + row * (IDX_HEADS * IDX_DIM) + h * IDX_DIM)[lane];
                }
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                float inv_s, fwd_s;
                tp_pow2_prescale(amax, inv_s, fwd_s);
                if (gid == rr) my_fwd = fwd_s;
                const uint32_t p0 = pack_f16x2<false>(v.x * inv_s, v.y * inv_s);
                const uint32_t p1 = pack_f16x2<false>(v.z * inv_s, v.w * inv_s);
                sQ_u2[rr * 32 + (lane ^ (rr << 1))] = make_uint2(p0, p1);
            }
            __syncwarp();
            q_scale[m][half] = my_fwd;
            const uint32_t* qrow = sQ_u32 + gid * 64;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                aq[m][s][half]     = qrow[(8 * s + tig) ^ q_rswz];
                aq[m][s][half + 2] = qrow[(8 * s + 4 + tig) ^ q_rswz];
            }
            __syncwarp();
        }
    }

    const float qs0a = q_scale[0][0], qs0b = q_scale[0][1];
    const float qs1a = q_scale[1][0], qs1b = q_scale[1][1];

    for (int it = 0; it < n_iters; ++it) {
        const int64_t b0 = b_first + (int64_t) it * TPF_NB;
        const int buf = it & 1;
        if constexpr (POOLED_FP8) {
            const uint64_t* gbase8 = reinterpret_cast<const uint64_t*>(pooled);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = cp_r0 + p * 8;
                const int64_t b = b0 + r;
                const uint64_t u8 = (b < b_end) ? gbase8[(size_t) b * (IDX_DIM / 8) + cp_c] : 0ull;
                S.sK[buf][r][cp_cs] = e4m3x8_to_f16x8_dev(u8);
            }
        } else if constexpr (POOLED_FP16) {
            if (it + 1 < n_iters) {
                issue_cp_async(buf ^ 1, b0 + TPF_NB);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
        } else {
            const int kr = t >> 3, kq = t & 7, kswz = kr & 7;
            const bool valid_k = (b0 + kr) < b_end;
            const float4* kp4 = reinterpret_cast<const float4*>(pooled + (valid_k ? (size_t) (b0 + kr) * IDX_DIM : 0));
            float amax_k = 0.0f;
            if (valid_k) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = kp4[8 * j + kq];
                    amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 1));
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 2));
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 4));
            float inv_k, fwd_k;
            tp_pow2_prescale(amax_k, inv_k, fwd_k);
            if (kq == 0) S.sKScale[buf][kr] = fwd_k;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = 8 * j + kq;
                const float4 v = valid_k ? kp4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
                const uint32_t p0 = pack_f16x2<false>(v.x * inv_k, v.y * inv_k);
                const uint32_t p1 = pack_f16x2<false>(v.z * inv_k, v.w * inv_k);
                reinterpret_cast<uint2*>(&S.sK[buf][kr][(idx >> 1) ^ kswz])[idx & 1] = make_uint2(p0, p1);
            }
        }
        __syncthreads();  // Barrier A: sK[buf] ready AND previous tile's red reads complete

        float acc0[2][4], acc1[2][4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
        const int ld_sub = lane >> 3;
        const int ld_r = ((ld_sub >> 1) << 3) + (lane & 7);
        const int ld_k0 = ld_sub & 1;
        const int ld_swz = lane & 7;
        uint32_t bc0, bc1, bc2, bc3;
        {
            const uint32_t ldm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&S.sK[buf][ld_r][ld_k0 ^ ld_swz]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(bc0), "=r"(bc1), "=r"(bc2), "=r"(bc3) : "r"(ldm_addr));
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t bn0 = 0, bn1 = 0, bn2 = 0, bn3 = 0;
            if (s + 1 < 8) {
                const int c16 = (2 * (s + 1) + ld_k0) ^ ld_swz;
                const uint32_t ldm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&S.sK[buf][ld_r][c16]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(bn0), "=r"(bn1), "=r"(bn2), "=r"(bn3) : "r"(ldm_addr));
            }
            mma_f16_k16<false>(acc0[0], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], bc0, bc1);
            mma_f16_k16<false>(acc1[0], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], bc0, bc1);
            mma_f16_k16<false>(acc0[1], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], bc2, bc3);
            mma_f16_k16<false>(acc1[1], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], bc2, bc3);
            bc0 = bn0; bc1 = bn1; bc2 = bn2; bc3 = bn3;
        }

        const int red_swz_a = tp_red_swz(gid);
        const int red_swz_b = tp_red_swz(gid + 8);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int c2 = n * 4 + tig;
            const int c = c2 * 2;
            const float sk0 = (POOLED_FP16 || POOLED_FP8) ? 1.0f : S.sKScale[buf][c];
            const float sk1 = (POOLED_FP16 || POOLED_FP8) ? 1.0f : S.sKScale[buf][c + 1];
            const float v00 = acc0[n][0] * (qs0a * sk0), v01 = acc0[n][1] * (qs0a * sk1);
            const float v02 = acc0[n][2] * (qs0b * sk0), v03 = acc0[n][3] * (qs0b * sk1);
            const float v10 = acc1[n][0] * (qs1a * sk0), v11 = acc1[n][1] * (qs1a * sk1);
            const float v12 = acc1[n][2] * (qs1b * sk0), v13 = acc1[n][3] * (qs1b * sk1);
            S.red[h][gid][c2 ^ red_swz_a] = make_float2(v00 > 0.f ? v00 : 0.f, v01 > 0.f ? v01 : 0.f);
            S.red[h][gid + 8][c2 ^ red_swz_b] = make_float2(v02 > 0.f ? v02 : 0.f, v03 > 0.f ? v03 : 0.f);
            S.red[h][16 + gid][c2 ^ red_swz_a] = make_float2(v10 > 0.f ? v10 : 0.f, v11 > 0.f ? v11 : 0.f);
            S.red[h][16 + gid + 8][c2 ^ red_swz_b] = make_float2(v12 > 0.f ? v12 : 0.f, v13 > 0.f ? v13 : 0.f);
        }
        __syncthreads();  // Barrier B: all sK[buf] reads & red writes complete

        const int er0 = t >> 3;
        const int ec2 = t & 7;
        const bool aligned_f2 = ((max_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7u) == 0);
        const int64_t b = b0 + 2 * ec2;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = er0 + p * 16;
            const int swz_c = ec2 ^ tp_red_swz(r);
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r;
            if (qi < nq && b < nbid_r && b < b_end) {
                const float2 s0 = S.red[0][r][swz_c];
                const float2 s1 = S.red[1][r][swz_c];
                const float2 s2 = S.red[2][r][swz_c];
                const float2 s3 = S.red[3][r][swz_c];
                const float sx = ((s0.x + s1.x) + s2.x) + s3.x;
                const float sy = ((s0.y + s1.y) + s2.y) + s3.y;
                if (aligned_f2 && b + 1 < nbid_r && b + 1 < b_end) {
                    *reinterpret_cast<float2*>(&out[qi * max_blocks + b]) = make_float2(sx, sy);
                } else {
                    out[qi * max_blocks + b] = sx;
                    if (b + 1 < nbid_r && b + 1 < b_end) out[qi * max_blocks + b + 1] = sy;
                }
            }
        }
    }
#endif
}
#endif
// block_topk_kernel's threshold over a list in shared memory: the largest key k such that the weighted entries with
// a key >= k reach `width`, 8 bits a pass with that kernel's digit rule (the largest digit whose cells at or above it
// reach the width, else 0).  unit: every entry weighs 1 (the sample); else a listed block weighs R and the tail block
// n_bid w_tail.  Every thread of the CTA calls it; it ends synchronized.
#ifdef STRATA_Q4_OPT
__device__ __forceinline__ uint32_t tp_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width,
                                              bool unit, int64_t n_bid, int w_tail, int* hist, int* s_misc) {
#else
__device__ uint32_t tp_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width,
                              bool unit, int64_t n_bid, int w_tail, int* hist, int* s_misc) {
#endif
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TPB_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i0 = 0; i0 < n; i0 += TPB_T) {       // the same trip count in every thread: whole warps match
            const int i = i0 + t;
            const uint32_t k = i < n ? key[i] : 0u;
            const bool hit = i < n && (k & hi_mask) == (prefix & hi_mask);
            const bool tail = hit && !unit && blk[i] == n_bid;
            const int d = (int) ((k >> shift) & 255u);
            const int g = hit && !tail ? d : 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
            // no __match_any_sync on 6.x: one add per thread (integer atomics: the same sums, only more of them)
            if (g < 256) atomicAdd(&hist[d], unit ? 1 : R);
#else
            const unsigned grp = __match_any_sync(0xffffffffu, g);   // one add per digit and warp
            if (g < 256 && lane == __ffs(grp) - 1) atomicAdd(&hist[d], (unit ? 1 : R) * __popc(grp));
#endif
            if (tail) atomicAdd(&hist[d], w_tail);
        }
        __syncthreads();
        if (warp == 0) {                              // the digit: lane l holds digits 8l .. 8l + 7
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;                          // cells in this lane's digits and every higher one
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= width) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = __ballot_sync(0xffffffffu, best >= 0);
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl_sync(0xffffffffu, best, top), csel = __shfl_sync(0xffffffffu, best_cum, top);
            const int all = __shfl_sync(0xffffffffu, suf, 0), h0 = __shfl_sync(0xffffffffu, v[0], 0);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;   // digit 0: every cell of digits 1..255 is above it
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    return prefix;
}

// Per query: the blocks to score again.  1. the coefficients P, Q (qsa_two_pass.hpp) from the query's head norms;
// 2. a candidate threshold F from every 32nd block (only when the blocks outnumber the list): the ks-th largest
// sampled S1 - eps; 3. one read of every block: the candidates (S1 + eps >= F), the cells with S1 - eps >= F (at least
// `width` of them, so the threshold T of today's row and the single-pass one T1 are both >= F and every block that
// matters below is a candidate) and E = the largest candidate eps; 4. T1 over the candidates; 5. T lies in
// [max(T1 - E, F), T1 + E]: a candidate whose interval reaches it (and is not the exact tail block) is listed for a
// re-score, by its column residue b % 8.  A query that cannot be settled (no bound for some candidate, a list or a
// residue list full, too few cells above F) is flagged: its 16-query tile is scored again in full.
__global__ void __launch_bounds__(TPB_T) tp_band_kernel(const float* __restrict__ scores,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        const float2* __restrict__ kn, float2* __restrict__ qc,
                                                        int* __restrict__ mode, int* __restrict__ cnt,
                                                        int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;                                           // [kCandCap] S1 keys (first: the sample)
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap);  // [kCandCap] their blocks
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_cnt[8];
    __shared__ float s_e[TPB_T / 32], s_P, s_Q, s_E;
    __shared__ double s_hn[TPB_T / 32][2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {                              // every cell is selected: qsa_block_topk reads no score
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull); }
        return;
    }
    {   // 1. a = sum_h |tf32(q_h)|, c = sum_h |tf32(q_h - tf32(q_h))|, rounded up; warps 4h .. 4h + 3 hold head h
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        const float hx = __uint_as_float(tf32_hi(x));
        const float lx = __uint_as_float(tf32_hi(x - hx));
        double sh = __dmul_ru((double) hx, (double) hx), sl = __dmul_ru((double) lx, (double) lx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
            sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
        }
        if (lane == 0) { s_hn[warp][0] = sh; s_hn[warp][1] = sl; }
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        if (t == 0) {
            double a = 0.0, c = 0.0;
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                double eh = 0.0, el = 0.0;
                for (int w = 0; w < 4; ++w) { eh = __dadd_ru(eh, s_hn[4 * hh + w][0]); el = __dadd_ru(el, s_hn[4 * hh + w][1]); }
                a = __dadd_ru(a, __dsqrt_ru(eh));
                c = __dadd_ru(c, __dsqrt_ru(el));
            }
            double P = 0.0, Q = 0.0;
            tp::coefficients(a, c, P, Q);             // RN in double: far inside kSlack
            s_P = __double2float_ru(P);
            s_Q = __double2float_ru(Q);
        }
        __syncthreads();
    }
    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    float F = -tp_inf();
    if (!full && nb > tp::kCandCap) {                 // 2. the sample
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;                          // no bound, or no cells: the lowest key
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                k = order_key(sc[b]);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        const uint32_t fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
        if (fk != 0u) F = tp_key_float(fk);
    }
    int wf = 0;
    float emax = 0.0f;
    bool bad = false;
    if (!full) {                                      // 3. one read of every block
        for (int64_t b = t; b < nb; b += TPB_T) {
            float lo, hi, e = 0.0f, s;
            int w;
            if (b < n_bid) {
                w = R;
                s = sc[b];
                if (!tp_interval(s, kn[b], P, Q, lo, hi, e)) { bad = true; continue; }
            } else {
                w = w_tail;
                if (w == 0) continue;
                s = lo = hi = sc[b];                  // the tail kernel's score: today's
            }
            if (lo >= F) wf += w;
            if (hi >= F) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < tp::kCandCap) { c_key[pos] = order_key(s); c_blk[pos] = (int32_t) b; }
                emax = fmaxf(emax, e);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wf += __shfl_xor_sync(0xffffffffu, wf, o);
        emax = fmaxf(emax, __shfl_xor_sync(0xffffffffu, emax, o));
    }
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; s_e[warp] = emax; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        float E = 0.0f;
        for (int w = 0; w < TPB_T / 32; ++w) { W += s_wf[w]; E = fmaxf(E, s_e[w]); }
        s_misc[0] = W;
        s_E = E;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        // 4. T1, then 5. the window [lo_b, hi_b] that holds today's threshold
        const uint32_t t1k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        const float T1 = tp_key_float(t1k), E = s_E;
        const float lo_b = fmaxf(__fsub_rd(T1, E), F), hi_b = __fadd_ru(T1, E);
        for (int i = t; i < n; i += TPB_T) {
            const int64_t b = c_blk[i];
            if (b >= n_bid) continue;                 // the tail block holds today's score already
            float lo, hi, e;
            tp_interval(tp_key_float(c_key[i]), kn[b], P, Q, lo, hi, e);   // bounded in 3: the same result
            if (hi >= lo_b && lo <= hi_b) {
                const int r = (int) (b & 7);
                const int p = atomicAdd(&s_cnt[r], 1);
                if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// The listed blocks scored again exactly as block_scores_tc_kernel scores them: the query in its row of the m16
// tile (qi % 16), each block in its column of the n8 tile (b % 8), the same TF32 splits, the same three MMAs per step
// in the same order into the same accumulator, the same relu sum.  The other rows and columns hold zeros where
// today's kernel holds other queries and blocks; an MMA output element depends only on its own row of A, column of B
// and accumulator, so the element is today's bit for bit (qsa_two_pass_parity and STRATA_SELECT_TWO_PASS_CHECK
// compare every one with today's kernel).  Warp w takes tiles w, w + 4, ...: tile j holds the j-th listed block of
// every residue.
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(128) tp_rescore_kernel(const float* __restrict__ pooled,
                                                         const float* __restrict__ q_idx, int64_t max_blocks,
                                                         const int* __restrict__ mode, const int* __restrict__ cnt,
                                                         const int* __restrict__ ids, const int* __restrict__ tiles,
                                                         float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ int s_cnt[8];
    const int64_t qi = blockIdx.x;
    if (mode[qi] != 1 || tiles[qi / TC_QT] != 0) return;   // nothing listed, or the full kernel takes the tile
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    int ntile = 0;
    for (int r = 0; r < 8; ++r) ntile = max(ntile, s_cnt[r]);
    const int row = (int) (qi % TC_QT);
    const bool mine0 = gid == (row & 7) && row < 8, mine1 = gid == (row & 7) && row >= 8;
    const int* lst = ids + qi * 8 * tp::kResCap;
    for (int j = warp; j < ntile; j += 4) {
        const int bcol = j < s_cnt[gid] ? lst[gid * tp::kResCap + j] : -1;   // this lane's column: gid
        const size_t kr_off = (size_t) (bcol >= 0 ? bcol : 0) * IDX_DIM;
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
#ifdef STRATA_Q4_OPT
            const float kx0 = bcol >= 0 ? load_pooled_f1<FP16, FP8>(pooled, kr_off + k0 + tig) : 0.f;
            const float kx1 = bcol >= 0 ? load_pooled_f1<FP16, FP8>(pooled, kr_off + k0 + tig + 4) : 0.f;
#else
            const float kx0 = bcol >= 0 ? load_pooled_f1<FP16>(pooled, kr_off + k0 + tig) : 0.f;
            const float kx1 = bcol >= 0 ? load_pooled_f1<FP16>(pooled, kr_off + k0 + tig + 4) : 0.f;
#endif
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sq + h * IDX_DIM + k0 + tig;
                const float x0 = mine0 ? qa[0] : 0.f, x1 = mine1 ? qa[0] : 0.f;
                const float x2 = mine0 ? qa[4] : 0.f, x3 = mine1 ? qa[4] : 0.f;
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        if (gid == (row & 7)) {                       // row `row`, columns 2 tig and 2 tig + 1
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int c = 2 * tig + jj;
                if (j >= s_cnt[c]) continue;
                const int64_t b = lst[c * tp::kResCap + j];
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = row >= 8 ? (jj ? acc[h][3] : acc[h][2]) : (jj ? acc[h][1] : acc[h][0]);
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// A flagged 16-query tile scored again in full: block_scores_tc_kernel's body as it is above, the CTA taking the tile
// (blockIdx.y) only when the band kernel flagged it and striding over its 128-block ranges.  Each 32-block tile is
// computed exactly as today's kernel computes it (the same shared-memory tiles, warps, MMAs and sums), so every
// score of the tile is today's.
#ifdef STRATA_Q4_OPT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(128) tp_full_kernel(const float* __restrict__ pooled,
                                                      const float* __restrict__ q_idx,
                                                      const int32_t* __restrict__ steps, int64_t nq,
                                                      int64_t max_blocks, int64_t reach,
                                                      const int* __restrict__ tiles, float* __restrict__ out) {
    if (tiles[blockIdx.y] == 0) return;
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    (void) lo_nbid;
    for (int64_t x = blockIdx.x; x * TC_NB * TC_ITER < reach; x += gridDim.x) {
        for (int it = 0; it < TC_ITER; ++it) {
            const int64_t b0 = (x * TC_ITER + it) * TC_NB;
            if (b0 >= reach || b0 >= hi_nbid) break;
            __syncthreads();
            for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
                const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#ifdef STRATA_Q4_OPT
                if (b0 + r < hi_nbid) v = load_pooled_f4<FP16, FP8>(pooled, (size_t) (b0 + r) * (IDX_DIM / 4) + c);
#else
                if (b0 + r < hi_nbid) v = load_pooled_f4<FP16>(pooled, (size_t) (b0 + r) * (IDX_DIM / 4) + c);
#endif
                *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
            }
            __syncthreads();
            float acc[IDX_HEADS][4];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
            const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
            for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
                const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
                uint32_t bh[2], bl[2];
                bh[0] = tf32_hi(kx0);
                bh[1] = tf32_hi(kx1);
                bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
                bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* qa = sQ + h * IDX_DIM + k0 + tig;
                    const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                    const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                    uint32_t ah[4], al[4];
                    ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                    al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                    al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                    al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                    al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                    mma_tf32(acc[h], al, bh);
                    mma_tf32(acc[h], ah, bl);
                    mma_tf32(acc[h], ah, bh);
                }
            }
            const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qr = gid + half * 8;
                const int64_t qi = q0 + qr;
                if (qi >= nq) continue;
                const int nbq = s_nbid[qr];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t b = bc + j;
                    if (b >= nbq || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc[h][half * 2 + j];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }
}

// STRATA_SELECT_TWO_PASS_CHECK: one query against today's row and ids.  Ids: every entry qsa_block_topk wrote.  Scored-
// again blocks (listed, the tail, or every block of a full query): bitwise today's score.  Kept blocks: |S1 - S3| <= eps.
__global__ void __launch_bounds__(256) tp_check_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ ref, const int32_t* __restrict__ ref_ids,
                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                       int64_t cap, const float2* __restrict__ kn,
                                                       const float2* __restrict__ qc, const int* __restrict__ mode,
                                                       const int* __restrict__ cnt, const int* __restrict__ lists,
                                                       const int* __restrict__ tiles) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : tiles[qi / TC_QT] != 0 ? 2 : mode[qi];   // a flagged tile: every block scored again
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        for (int r = 0; r < 8; ++r) {
            const int c = cnt[qi * 8 + r];
            for (int j = t; j < c; j += 256) {
                const int b = lists[(qi * 8 + r) * tp::kResCap + j];
                atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool exact = md == 2 || b == n_bid || ((tp_mark[b >> 5] >> (b & 31)) & 1u);
            if (exact) {
                ++again;
                again_dif += __float_as_uint(s1[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float e = __fmaf_ru(pq.x, kn[b].y, __fmaf_ru(pq.y, kn[b].x, tp::kAbs));
                const double d = fabs((double) s1[b] - (double) s3[b]);
                kept_out += !(d <= (double) e);
                const float r = (float) (d / (double) e);
                ratio = fmaxf(ratio, r == r ? r : tp_inf());
            }
        }
        atomicAdd(&s_acc[1], again);
        atomicAdd(&s_acc[2], again_dif);
        atomicAdd(&s_acc[3], kept);
        atomicAdd(&s_acc[4], kept_out);
        atomicMax(&s_ratio, __float_as_uint(ratio));
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_tp_stats[tp::kChkQueries], 1ull);
        if (s_acc[0]) atomicAdd(&g_tp_stats[tp::kChkIdQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kChkIdEntries], s_acc[0]);
        atomicAdd(&g_tp_stats[tp::kChkRescored], s_acc[1]);
        atomicAdd(&g_tp_stats[tp::kChkRescoredDiff], s_acc[2]);
        atomicAdd(&g_tp_stats[tp::kChkKept], s_acc[3]);
        atomicAdd(&g_tp_stats[tp::kChkKeptOut], s_acc[4]);
        atomicMax(&g_tp_stats[tp::kChkRatioMax], (unsigned long long) s_ratio);
    }
}
#ifdef STRATA_Q4_OPT

// ==== Opt-in Pass-1 3-Pass Ozaki INT8 IMMA.16832 + FP16-out Two-Pass Indexer (STRATA_QWEN4_TP_SCORE1_I8=1, default=0, sm_80+) ====
// Upgrades tp_score1_fp16tc_kernel (HMMA.F32 + FP32 out) to full-rate 3-pass split2 mma.sync.aligned.m16n8k32.s8
// (qh*kh + qh*kl + ql*kh: 48 IMMA.16832 = 768 TC cycles vs 32 HMMA.F32 = 1024 TC cycles = 1.33x TC + 2x less FP16 DRAM
// write on BOTH sm_89 and sm_86; 12,864 B SMEM -> 4 CTAs/SM, STACK=0 LOCAL=0) writing 2 B/block FP16 into row qi's first
// half, paired with 100% deterministic Cauchy-Schwarz + exact [L_T, U_T] order-statistic tp_band_i8_f16_kernel (immune to
// attention-sink norm spikes -> ~50 band blocks & ~0% fallback even at 131K with 12x outliers), exact 3xTF32
// tp_rescore_i8_f16_kernel (3-level FP16 sentinels), and coalesced 2-pass FP16 block_topk_f16_kernel (0 top-k error vs
// exact 3xTF32; automatic per-tile FP32 fallback via tp_full_kernel on FP16 overflow / band cap overflow).
constexpr int TPI_QT = 32;
constexpr int TPI_NB = 16;

struct SmemTpI8 {
    __align__(16) uint32_t sKh[TPI_NB][IDX_DIM / 4];        //  2,048 B (16 x 128 int8 hi, 0-way XOR-swizzled for ldmatrix.x4)
    __align__(16) uint32_t sKl[TPI_NB][IDX_DIM / 4];        //  2,048 B (16 x 128 int8 lo, 0-way XOR-swizzled for ldmatrix.x4)
    __align__(16) float sKScale[TPI_NB];                    //     64 B (per-block symmetric scale amax / 127)
    __align__(16) float sQScale[IDX_HEADS][TPI_QT];         //    512 B (per-(head, query) scale amax / 127)
    __align__(16) float2 red[IDX_HEADS][TPI_QT][TPI_NB / 2];//  8,192 B (0-way XOR-swizzled head reduction; also 2 KiB/warp Q staging)
};
static_assert(sizeof(SmemTpI8) <= 24576, "SmemTpI8 must stay <= 24 KiB for 4 CTAs/SM on sm_86 and sm_89");

struct TpF16RowMeta {
    int32_t above_cells;   // exact cells strictly above the band (key > v_above)
    uint16_t v_below;      // FP16 sentinel for band blocks with S3 < T_exact
    uint16_t v_eq;         // FP16 sentinel for band blocks with S3 == T_exact
    uint16_t v_above;      // FP16 sentinel for band blocks with S3 > T_exact
    uint16_t pad;
    int32_t width;         // target selection width
};
static_assert(sizeof(TpF16RowMeta) == 16, "TpF16RowMeta occupies the last 4 floats of row qi");

__device__ __forceinline__ int tp_i8_red_swz(int r) {
    return ((r >> 1) & 1) << 2;
}

__device__ __forceinline__ void pack_split2_s8x4(float f0, float f1, float f2, float f3,
                                                 uint32_t& out_hi, uint32_t& out_lo) {
    auto sp = [](float f, uint32_t& hb, uint32_t& lb) __attribute__((always_inline)) {
        int X = __float2int_rn(f);
        if (X > 32512) X = 32512;
        else if (X < -32512) X = -32512;
        const int h = (X + 128) >> 8;
        const int l = X - (h << 8);
        hb = static_cast<uint32_t>(h) & 0xffu;
        lb = static_cast<uint32_t>(l) & 0xffu;
    };
    uint32_t h0, l0, h1, l1, h2, l2, h3, l3;
    sp(f0, h0, l0);
    sp(f1, h1, l1);
    sp(f2, h2, l2);
    sp(f3, h3, l3);
    out_hi = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    out_lo = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
}

__device__ __forceinline__ bool tp_interval_i8(float s, float2 kn, float P, float Q, float& lo, float& hi, float& e) {
    if (!(fabsf(s) <= 65504.0f)) return false;
    const float e_f16 = __fmaf_ru(0x1p-10f, fabsf(s), 1e-6f);
    e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, e_f16));
    if (!(e <= tp::kMaxEps)) return false;
    lo = __fsub_rd(s, e);
    hi = __fadd_ru(s, e);
    return true;
}

__device__ __forceinline__ uint16_t tp_f32_to_f16_ru_nonneg(float x) {
    if (!(x <= 65504.0f)) return 0x7c00u;
    if (x <= 0.0f) return 0x0000u;
    return __half_as_ushort(__float2half_ru(x));
}

__device__ __forceinline__ uint16_t tp_f32_to_f16_rd_nonneg(float x) {
    if (x <= 0.0f || !(x == x)) return 0x0000u;
    if (x >= 65504.0f) return 0x7bffu;
    return __half_as_ushort(__float2half_rd(x));
}

template <bool FP16 = false, bool FP8 = false>
__global__ void __launch_bounds__(256)
tp_keys_i8_kernel(const float* __restrict__ pooled, int64_t n_blocks, float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
    const float x[4] = {v.x, v.y, v.z, v.w};
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool finite_k = (amax <= FLT_MAX);
    const bool ok_k = finite_k && (amax > 1e-35f);
    const float inv_k256 = ok_k ? (32512.0f / amax) : 0.0f;
    const float sc_k = ok_k ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float sc_kl = sc_k * (1.0f / 256.0f);
    double sk = 0.0, sd = 0.0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int X = __float2int_rn(x[j] * inv_k256);
        if (X > 32512) X = 32512;
        else if (X < -32512) X = -32512;
        const int h = (X + 128) >> 8;
        const int l = X - (h << 8);
        const float kh = (float) h * sc_k + (float) l * sc_kl;
        const float dk = x[j] - kh;
        sk = __dadd_ru(sk, __dmul_ru((double) x[j], (double) x[j]));
        sd = __dadd_ru(sd, __dmul_ru((double) dk, (double) dk));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sk = __dadd_ru(sk, __shfl_xor_sync(0xffffffffu, sk, o));
        sd = __dadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
    }
    if (lane == 0) {
        float kn_x = finite_k ? __double2float_ru(__dsqrt_ru(sk)) : tp_inf();
        float kn_y = finite_k ? __double2float_ru(__dsqrt_ru(sd)) : tp_inf();
        if (!(kn_x <= FLT_MAX)) kn_x = tp_inf();
        if (!(kn_y <= FLT_MAX)) kn_y = tp_inf();
        kn[b] = make_float2(kn_x, kn_y);
    }
}

template <bool POOLED_FP16, bool POOLED_FP8 = false>
__global__ void __launch_bounds__(128, 4)
tp_score1_i8_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                    const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                    int iters_per_cta, float* __restrict__ out, int* __restrict__ tiles) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach;
    (void) iters_per_cta; (void) out; (void) tiles;
    __trap();
#else
    __shared__ __align__(16) SmemTpI8 S;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TPI_QT;
    if (blockIdx.y == 0) {
        if (t == 0) tiles[blockIdx.x * 2] = 0;
        if (t == 1 && q0 + TC_QT < nq) tiles[blockIdx.x * 2 + 1] = 0;
    }
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    const int64_t b_first = (int64_t) blockIdx.y * (int64_t) iters_per_cta * TPI_NB;
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;
    const int64_t b_end = b_lim < reach ? b_lim : reach;
    int n_iters = (int) ((b_end - b_first + TPI_NB - 1) / TPI_NB);
    if (n_iters > iters_per_cta) n_iters = iters_per_cta;

    // Coalesced 1-pass float4 q_idx load + per-(query, head) 16-bit split2 INT8 pack via warp-private S.red[h] (0-way).
    uint32_t aqh[2][4][4], aql[2][4][4];
    {
        uint32_t* const sQh = reinterpret_cast<uint32_t*>(&S.red[h][0][0]);
        uint32_t* const sQl = sQh + 256;
        const int q_rswz = gid << 2;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int64_t rbase = q0 + m * 16 + half * 8;
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int64_t row = rbase + rr;
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < nq) {
                        v = reinterpret_cast<const float4*>(q_idx + row * (IDX_HEADS * IDX_DIM) + h * IDX_DIM)[lane];
                    }
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const bool q_ok = (amax > 1e-35f && amax <= FLT_MAX);
                    const float inv_q256 = q_ok ? (32512.0f / amax) : 0.0f;
                    const float sc_q = q_ok ? (amax * (1.0f / 127.0f)) : 0.0f;
                    if (lane == 0) S.sQScale[h][m * 16 + half * 8 + rr] = sc_q;
                    uint32_t ph, pl;
                    pack_split2_s8x4(v.x * inv_q256, v.y * inv_q256, v.z * inv_q256, v.w * inv_q256, ph, pl);
                    const int qidx = rr * 32 + (lane ^ (rr << 2));
                    sQh[qidx] = ph;
                    sQl[qidx] = pl;
                }
                __syncwarp();
                const uint32_t* const qh_row = sQh + gid * 32;
                const uint32_t* const ql_row = sQl + gid * 32;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int c0 = (8 * s + tig) ^ q_rswz;
                    const int c1 = (8 * s + 4 + tig) ^ q_rswz;
                    aqh[m][s][half]     = qh_row[c0];
                    aqh[m][s][half + 2] = qh_row[c1];
                    aql[m][s][half]     = ql_row[c0];
                    aql[m][s][half + 2] = ql_row[c1];
                }
                __syncwarp();
            }
        }
    }

    for (int it = 0; it < n_iters; ++it) {
        const int64_t b0 = b_first + (int64_t) it * TPI_NB;
        {
            const int kr = t >> 3, kq = t & 7, kr_swz = kr & 7;
            const bool valid_k = (b0 + kr) < b_end;
            const size_t kbase = (size_t) (b0 + kr) * (IDX_DIM / 4);
            float4 kv[4];
            float amax_k = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int s_eff = s ^ (kr & 3);
                kv[s] = valid_k ? load_pooled_f4<POOLED_FP16, POOLED_FP8>(pooled, kbase + 8 * s_eff + kq)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
                amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv[s].x), fabsf(kv[s].y)), fmaxf(fabsf(kv[s].z), fabsf(kv[s].w))));
            }
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 1));
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 2));
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 4));
            const bool k_ok = (amax_k > 1e-35f && amax_k <= FLT_MAX);
            const float inv_k256 = k_ok ? (32512.0f / amax_k) : 0.0f;
            if (kq == 0) S.sKScale[kr] = k_ok ? (amax_k * (1.0f / 127.0f)) : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int s_eff = s ^ (kr & 3);
                const int col = ((2 * s_eff + (kq >> 2)) ^ kr_swz) * 4 + (kq & 3);
                uint32_t kh, kl;
                pack_split2_s8x4(kv[s].x * inv_k256, kv[s].y * inv_k256, kv[s].z * inv_k256, kv[s].w * inv_k256, kh, kl);
                S.sKh[kr][col] = kh;
                S.sKl[kr][col] = kl;
            }
        }
        __syncthreads();  // Barrier A: S.sKh/S.sKl ready AND previous tile's S.red reads complete

        {
            const int ld_sub = lane >> 3;
            const int ld_r = ((ld_sub >> 1) << 3) + (lane & 7);
            const int ld_k16 = ld_sub & 1;
            const int ld_rswz = ld_r & 7;
            const int red_swz_a = tp_i8_red_swz(gid);
            const int red_swz_b = tp_i8_red_swz(gid + 8);
            auto combine_relu = [](int32_t dh, int32_t dl, float sc) __attribute__((always_inline)) -> float {
                const float d = fmaf(static_cast<float>(dl), 1.0f / 256.0f, static_cast<float>(dh));
                return d > 0.0f ? d * sc : 0.0f;
            };
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                int32_t hi_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                int32_t lo_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int ld_c16 = (2 * s + ld_k16) ^ ld_rswz;
                    const uint32_t addr_h = static_cast<uint32_t>(__cvta_generic_to_shared(&S.sKh[ld_r][ld_c16 * 4]));
                    uint32_t bh0, bh1, bh2, bh3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bh0), "=r"(bh1), "=r"(bh2), "=r"(bh3) : "r"(addr_h));
                    mma_s8_k32(hi_acc[0], aqh[m][s][0], aqh[m][s][1], aqh[m][s][2], aqh[m][s][3], bh0, bh1);
                    mma_s8_k32(hi_acc[1], aqh[m][s][0], aqh[m][s][1], aqh[m][s][2], aqh[m][s][3], bh2, bh3);
                    mma_s8_k32(lo_acc[0], aql[m][s][0], aql[m][s][1], aql[m][s][2], aql[m][s][3], bh0, bh1);
                    mma_s8_k32(lo_acc[1], aql[m][s][0], aql[m][s][1], aql[m][s][2], aql[m][s][3], bh2, bh3);

                    const uint32_t addr_l = static_cast<uint32_t>(__cvta_generic_to_shared(&S.sKl[ld_r][ld_c16 * 4]));
                    uint32_t bl0, bl1, bl2, bl3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bl0), "=r"(bl1), "=r"(bl2), "=r"(bl3) : "r"(addr_l));
                    mma_s8_k32(lo_acc[0], aqh[m][s][0], aqh[m][s][1], aqh[m][s][2], aqh[m][s][3], bl0, bl1);
                    mma_s8_k32(lo_acc[1], aqh[m][s][0], aqh[m][s][1], aqh[m][s][2], aqh[m][s][3], bl2, bl3);
                }
                const float qsa = S.sQScale[h][m * 16 + gid];
                const float qsb = S.sQScale[h][m * 16 + gid + 8];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c2 = n * 4 + tig;
                    const int c = c2 * 2;
                    const float ks0 = S.sKScale[c], ks1 = S.sKScale[c + 1];
                    S.red[h][m * 16 + gid][c2 ^ red_swz_a] = make_float2(
                        combine_relu(hi_acc[n][0], lo_acc[n][0], qsa * ks0),
                        combine_relu(hi_acc[n][1], lo_acc[n][1], qsa * ks1));
                    S.red[h][m * 16 + gid + 8][c2 ^ red_swz_b] = make_float2(
                        combine_relu(hi_acc[n][2], lo_acc[n][2], qsb * ks0),
                        combine_relu(hi_acc[n][3], lo_acc[n][3], qsb * ks1));
                }
            }
        }
        __syncthreads();  // Barrier B: all S.sKh/S.sKl reads & S.red writes complete

        {
            const int er0 = t >> 3, ec2 = t & 7;
            const int64_t b = b0 + 2 * ec2;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = er0 + p * 16;
                const int swz_c = ec2 ^ tp_i8_red_swz(r);
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int64_t qi = q0 + r;
                if (qi < nq && b < nbid_r && b < b_end) {
                    const float2 s0 = S.red[0][r][swz_c];
                    const float2 s1 = S.red[1][r][swz_c];
                    const float2 s2 = S.red[2][r][swz_c];
                    const float2 s3 = S.red[3][r][swz_c];
                    const float sx = ((s0.x + s1.x) + s2.x) + s3.x;
                    const float sy = ((s0.y + s1.y) + s2.y) + s3.y;
                    uint16_t* const row_h = reinterpret_cast<uint16_t*>(out + qi * max_blocks);
                    if (b + 1 < nbid_r && b + 1 < b_end) {
                        const __half2 h2 = __floats2half2_rn(sx, sy);
                        *reinterpret_cast<uint32_t*>(row_h + b) = *reinterpret_cast<const uint32_t*>(&h2);
                    } else {
                        row_h[b] = __half_as_ushort(__float2half_rn(sx));
                    }
                }
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(32)
block_scores_tail_f16_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    if (n_kv % R != 0) {
        if (threadIdx.x == 0) reinterpret_cast<uint16_t*>(out + qi * max_blocks)[n_bid] = 0x7c00u;  // +Inf (+1e9 sentinel)
        return;
    }
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = qsa_dot4_fma(k4, q4);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) reinterpret_cast<uint16_t*>(out + qi * max_blocks)[n_bid] = __half_as_ushort(__float2half_rn(score));
}

// Writes exact FP32 tail block n_bid ONLY for flagged fallback tiles (tiles[qi / TC_QT] != 0) after tp_full_kernel.
__global__ void __launch_bounds__(32)
block_scores_tail_flagged_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                 const int* __restrict__ tiles, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    if (tiles[qi / TC_QT] == 0) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = qsa_dot4_fma(k4, q4);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

__global__ void __launch_bounds__(TPB_T)
tp_band_i8_f16_kernel(float* __restrict__ scores, const float* __restrict__ q_idx,
                      const int32_t* __restrict__ steps, int64_t max_blocks,
                      const float2* __restrict__ kn, float2* __restrict__ qc,
                      int* __restrict__ mode, int* __restrict__ cnt,
                      int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap);
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_cnt[8];
    __shared__ float s_P, s_Q, s_qmax[IDX_HEADS][4];
    __shared__ double s_hn[TPB_T / 32][4], s_rt[IDX_HEADS][4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull); }
        return;
    }
    // 1. 100% deterministic Cauchy-Schwarz query norms for 3-pass split2 INT8 IMMA (double, rounded up).
    {
        const int hh = t >> 7, hw = (t >> 5) & 3;
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        float am = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) s_qmax[hh][hw] = am;
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        const float amax_h = fmaxf(fmaxf(s_qmax[hh][0], s_qmax[hh][1]), fmaxf(s_qmax[hh][2], s_qmax[hh][3]));
        const bool ok_q = (amax_h > 1e-35f && amax_h <= FLT_MAX);
        const float inv_q256 = ok_q ? (32512.0f / amax_h) : 0.0f;
        const float sc_q = ok_q ? (amax_h * (1.0f / 127.0f)) : 0.0f;
        const float sc_ql = sc_q * (1.0f / 256.0f);
        int X = __float2int_rn(x * inv_q256);
        if (X > 32512) X = 32512;
        else if (X < -32512) X = -32512;
        const int hi_i = (X + 128) >> 8;
        const int lo_i = X - (hi_i << 8);
        const float ql_f = (float) lo_i * sc_ql;
        const float qhat = (float) hi_i * sc_q + ql_f;
        const float dq = x - qhat;
        double sqh = __dmul_ru((double) qhat, (double) qhat);
        double sdq = __dmul_ru((double) dq, (double) dq);
        double sql = __dmul_ru((double) ql_f, (double) ql_f);
        double sqx = __dmul_ru((double) x, (double) x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sqh = __dadd_ru(sqh, __shfl_xor_sync(0xffffffffu, sqh, o));
            sdq = __dadd_ru(sdq, __shfl_xor_sync(0xffffffffu, sdq, o));
            sql = __dadd_ru(sql, __shfl_xor_sync(0xffffffffu, sql, o));
            sqx = __dadd_ru(sqx, __shfl_xor_sync(0xffffffffu, sqx, o));
        }
        if (lane == 0) {
            s_hn[warp][0] = sqh;
            s_hn[warp][1] = sdq;
            s_hn[warp][2] = sql;
            s_hn[warp][3] = sqx;
        }
        __syncthreads();
        if (t < IDX_HEADS * 4) {
            const int head = t >> 2, comp = t & 3;
            double acc = 0.0;
            for (int j = 0; j < 4; ++j) acc = __dadd_ru(acc, s_hn[head * 4 + j][comp]);
            s_rt[head][comp] = __dsqrt_ru(acc);
        }
        __syncthreads();
        if (t == 0) {
            bool all_fin = true;
            double sum_qh = 0.0, sum_dq = 0.0, sum_ql = 0.0, sum_qx = 0.0;
            for (int head = 0; head < IDX_HEADS; ++head) {
                const float am_hd = fmaxf(fmaxf(s_qmax[head][0], s_qmax[head][1]),
                                          fmaxf(s_qmax[head][2], s_qmax[head][3]));
                if (!(am_hd <= FLT_MAX)) all_fin = false;
                sum_qh = __dadd_ru(sum_qh, s_rt[head][0]);
                sum_dq = __dadd_ru(sum_dq, s_rt[head][1]);
                sum_ql = __dadd_ru(sum_ql, s_rt[head][2]);
                sum_qx = __dadd_ru(sum_qx, s_rt[head][3]);
            }
            constexpr double kQlFac = 11.313708498984761 / 254.0;   // sqrt(128) / 254 (upper bound: ||kl|| <= kQlFac * ||k||)
            constexpr double kHeadF32 = tp::kG3 + 8.0 * 0x1p-23;    // 3xTF32 + FP32 head-sum allowance
            constexpr double kScale = (1.0 + tp::kG3) * tp::kSlack;
            if (!all_fin) {
                s_P = tp_inf();
                s_Q = tp_inf();
            } else {
                const double q_term = __dadd_ru(sum_dq, __dadd_ru(__dmul_ru(kQlFac, sum_ql), __dmul_ru(kHeadF32, sum_qx)));
                s_P = __double2float_ru(__dmul_ru(kScale, sum_qh));
                s_Q = __double2float_ru(__dmul_ru(kScale, q_term));
            }
        }
        __syncthreads();
    }
    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const uint16_t* const row_h = reinterpret_cast<const uint16_t*>(scores + qi * max_blocks);
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    float F = -tp_inf();

    // 2. Sample candidate threshold F from FP16 row_h lower bounds.
    if (!full && nb > tp::kCandCap) {
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;
            if (b < n_bid) {
                float lo, hi, e;
                const float sf = __half2float(__ushort_as_half(row_h[b]));
                if (tp_interval_i8(sf, kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                k = order_key(__half2float(__ushort_as_half(row_h[b])));
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        const uint32_t fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
        if (fk != 0u) F = tp_key_float(fk);
    }

    // 3. Single read of every FP16 block in row_h (50% less DRAM read than FP32); collect lo keys for hi >= F.
    int wf = 0;
    bool bad = false;
    if (!full) {
        for (int64_t b = t; b < nb; b += TPB_T) {
            float lo, hi, e = 0.0f, s;
            int w;
            if (b < n_bid) {
                w = R;
                s = __half2float(__ushort_as_half(row_h[b]));
                if (!tp_interval_i8(s, kn[b], P, Q, lo, hi, e)) { bad = true; continue; }
            } else {
                w = w_tail;
                if (w == 0) continue;
                s = lo = hi = __half2float(__ushort_as_half(row_h[b]));
            }
            if (lo >= F) wf += w;
            if (hi >= F) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < tp::kCandCap) { c_key[pos] = order_key(lo); c_blk[pos] = (int32_t) b; }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wf += __shfl_xor_sync(0xffffffffu, wf, o);
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        for (int w = 0; w < TPB_T / 32; ++w) W += s_wf[w];
        s_misc[0] = W;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;

    int total_above = 0;
    uint16_t v_below = 0u, v_eq = 1u, v_above = 2u;
    if (!full) {
        // 4. Exact order-statistic enclosure T_exact in [L_T, U_T] (immune to sink-block norm spikes!):
        //    L_T = max(F, width-th largest lo(b)), U_T = width-th largest hi(b) over c_blk.
        float lo_b = F, hi_b = F;
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                for (int i = t; i < n; i += TPB_T) {
                    const int64_t b = c_blk[i];
                    float hi;
                    if (b < n_bid) {
                        float lo_tmp, e_tmp;
                        const float sf = __half2float(__ushort_as_half(row_h[b]));
                        tp_interval_i8(sf, kn[b], P, Q, lo_tmp, hi, e_tmp);
                    } else {
                        hi = __half2float(__ushort_as_half(row_h[b]));
                    }
                    c_key[i] = order_key(hi);
                }
                __syncthreads();
            }
            const uint32_t tk = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
            const float tv = tp_key_float(tk);
            if (pass == 0) lo_b = fmaxf(tv, F);
            else hi_b = fmaxf(tv, lo_b);
        }

        // 5. 3-level ordered FP16 sentinels (v_below < v_eq < v_above < 0x7bffu) & rescore band listing.
        uint16_t h_lo = tp_f32_to_f16_rd_nonneg(lo_b);
        uint16_t h_hi = tp_f32_to_f16_ru_nonneg(hi_b);
        if (h_hi < h_lo + 2u) h_hi = (uint16_t) (h_lo + 2u);
        if (h_hi >= 0x7bffu) {
            full = true;
        } else {
            v_below = h_lo;
            v_above = h_hi;
            v_eq = (uint16_t) ((h_lo + h_hi) >> 1);
            int my_above = 0;
            for (int i = t; i < n; i += TPB_T) {
                const int64_t b = c_blk[i];
                if (b >= n_bid) {
                    if (w_tail > 0) my_above += w_tail;
                    continue;
                }
                const uint16_t hs = row_h[b];
                const float sf = __half2float(__ushort_as_half(hs));
                float lo, hi, e;
                tp_interval_i8(sf, kn[b], P, Q, lo, hi, e);
                const bool def_above = (lo > hi_b) && (hs > v_above);
                const bool def_below = (hi < lo_b) && (hs < v_below);
                if (def_above) {
                    my_above += R;
                } else if (!def_below) {
                    const int r = (int) (b & 7);
                    const int p = atomicAdd(&s_cnt[r], 1);
                    if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) my_above += __shfl_xor_sync(0xffffffffu, my_above, o);
            if (lane == 0) s_wf[warp] = my_above;
            __syncthreads();
            if (t == 0) {
                for (int w = 0; w < TPB_T / 32; ++w) total_above += s_wf[w];
            }
        }
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap || total_above > width || (total_above == width && tot > 0) ||
            total_above + tot * R < width) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            TpF16RowMeta meta{};
            meta.above_cells = total_above;
            meta.v_below = v_below;
            meta.v_eq = v_eq;
            meta.v_above = v_above;
            meta.pad = 0u;
            meta.width = (int32_t) width;
            *reinterpret_cast<TpF16RowMeta*>(scores + qi * max_blocks + max_blocks - 4) = meta;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// Rescores listed band blocks in bit-exact 3xTF32, computes exact FP32 threshold inside the band in SMEM,
// and writes exact 3-level FP16 sentinels (v_above / v_eq / v_below) back into row_h for 0-error FP16 top-k.
template <bool FP16 = false, bool FP8 = false>
__global__ void __launch_bounds__(128)
tp_rescore_i8_f16_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx, int64_t max_blocks,
                         const int* __restrict__ mode, const int* __restrict__ cnt, const int* __restrict__ ids,
                         const int* __restrict__ tiles, float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ uint32_t s_bkey[8 * tp::kResCap];
    __shared__ int32_t s_bblk[8 * tp::kResCap];
    __shared__ int s_cnt[8], s_off[9], hist[256], s_digit, s_above;
    const int64_t qi = blockIdx.x;
    if (mode[qi] != 1 || tiles[qi / TC_QT] != 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    if (t == 0) {
        int acc_o = 0;
        for (int r = 0; r < 8; ++r) { s_off[r] = acc_o; acc_o += s_cnt[r]; }
        s_off[8] = acc_o;
    }
    __syncthreads();
    const int total_band = s_off[8];
    if (total_band <= 0) return;
    int ntile = 0;
    for (int r = 0; r < 8; ++r) ntile = max(ntile, s_cnt[r]);
    const int row = (int) (qi % TC_QT);
    const bool mine0 = gid == (row & 7) && row < 8, mine1 = gid == (row & 7) && row >= 8;
    const int* lst = ids + qi * 8 * tp::kResCap;
    for (int j = warp; j < ntile; j += 4) {
        const int bcol = j < s_cnt[gid] ? lst[gid * tp::kResCap + j] : -1;
        const size_t kr_off = (size_t) (bcol >= 0 ? bcol : 0) * IDX_DIM;
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = bcol >= 0 ? load_pooled_f1<FP16, FP8>(pooled, kr_off + k0 + tig) : 0.f;
            const float kx1 = bcol >= 0 ? load_pooled_f1<FP16, FP8>(pooled, kr_off + k0 + tig + 4) : 0.f;
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sq + h * IDX_DIM + k0 + tig;
                const float x0 = mine0 ? qa[0] : 0.f, x1 = mine1 ? qa[0] : 0.f;
                const float x2 = mine0 ? qa[4] : 0.f, x3 = mine1 ? qa[4] : 0.f;
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        if (gid == (row & 7)) {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int c = 2 * tig + jj;
                if (j >= s_cnt[c]) continue;
                const int b = lst[c * tp::kResCap + j];
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = row >= 8 ? (jj ? acc[h][3] : acc[h][2]) : (jj ? acc[h][1] : acc[h][0]);
                    score += d > 0.0f ? d : 0.0f;
                }
                const int idx = s_off[c] + j;
                s_bkey[idx] = order_key(score);
                s_bblk[idx] = b;
            }
        }
    }
    __syncthreads();

    const TpF16RowMeta meta = *reinterpret_cast<const TpF16RowMeta*>(out + qi * max_blocks + max_blocks - 4);
    const int need = meta.width - meta.above_cells;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += 128) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < total_band; i += 128) {
            const uint32_t k = s_bkey[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], R);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr_exact = prefix;
    uint16_t* const row_h = reinterpret_cast<uint16_t*>(out + qi * max_blocks);
    for (int i = t; i < total_band; i += 128) {
        const uint32_t k = s_bkey[i];
        row_h[s_bblk[i]] = (k > thr_exact) ? meta.v_above : ((k == thr_exact) ? meta.v_eq : meta.v_below);
    }
}

__global__ void __launch_bounds__(256)
tp_check_f16_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                    const float* __restrict__ ref, const int32_t* __restrict__ ref_ids,
                    const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
                    const float2* __restrict__ kn, const float2* __restrict__ qc,
                    const int* __restrict__ mode, const int* __restrict__ cnt,
                    const int* __restrict__ lists, const int* __restrict__ tiles) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : tiles[qi / TC_QT] != 0 ? 2 : mode[qi];
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        for (int r = 0; r < 8; ++r) {
            const int c = cnt[qi * 8 + r];
            for (int j = t; j < c; j += 256) {
                const int b = lists[(qi * 8 + r) * tp::kResCap + j];
                atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1_f32 = scores + qi * max_blocks;
        const uint16_t* s1_h = reinterpret_cast<const uint16_t*>(scores + qi * max_blocks);
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool exact = md == 2 || b == n_bid || ((tp_mark[b >> 5] >> (b & 31)) & 1u);
            if (exact) {
                ++again;
                if (md == 2) again_dif += __float_as_uint(s1_f32[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float sf = __half2float(__ushort_as_half(s1_h[b]));
                const float e_f16 = __fmaf_ru(0x1p-10f, fabsf(sf), 1e-6f);
                const float e = __fmaf_ru(pq.x, kn[b].y, __fmaf_ru(pq.y, kn[b].x, e_f16));
                const double d = fabs((double) sf - (double) s3[b]);
                kept_out += !(d <= (double) e);
                const float r = (float) (d / (double) e);
                ratio = fmaxf(ratio, r == r ? r : tp_inf());
            }
        }
        atomicAdd(&s_acc[1], again);
        atomicAdd(&s_acc[2], again_dif);
        atomicAdd(&s_acc[3], kept);
        atomicAdd(&s_acc[4], kept_out);
        atomicMax(&s_ratio, __float_as_uint(ratio));
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_tp_stats[tp::kChkQueries], 1ull);
        if (s_acc[0]) atomicAdd(&g_tp_stats[tp::kChkIdQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kChkIdEntries], s_acc[0]);
        atomicAdd(&g_tp_stats[tp::kChkRescored], s_acc[1]);
        atomicAdd(&g_tp_stats[tp::kChkRescoredDiff], s_acc[2]);
        atomicAdd(&g_tp_stats[tp::kChkKept], s_acc[3]);
        atomicAdd(&g_tp_stats[tp::kChkKeptOut], s_acc[4]);
        atomicMax(&g_tp_stats[tp::kChkRatioMax], (unsigned long long) s_ratio);
    }
}
#endif  // STRATA_Q4_OPT

// The card runs qsa_block_scores_tc's tensor-core kernel (the reference of the two-pass scores), and the full kernel
// takes its shared memory.  The same dispatch rule as qsa_block_scores_tc: sm_80+, STRATA_QSA_WARP not set.
bool tp_device_ok() {
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        int major = 0;
        bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const char* w = std::getenv("STRATA_QSA_WARP");
        const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : strata::cc_major_of(major);
        const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
        good = good && cc >= 8 &&
               cudaFuncSetAttribute(block_scores_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess &&
               cudaFuncSetAttribute(block_scores_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess &&
#ifdef STRATA_Q4_OPT
               cudaFuncSetAttribute(block_scores_tc_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess &&
               cudaFuncSetAttribute(tp_full_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
#endif
               cudaFuncSetAttribute(tp_full_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess &&
               cudaFuncSetAttribute(tp_full_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        cudaGetLastError();
        ok[dev] = good ? 1 : 2;
    }
    return ok[dev] == 1;
}
}  // namespace

bool qsa_two_pass_on() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_TWO_PASS"));
    if (!status.requested()) return false;
    // the card current at this call (a layer split can mix cards): sm_75 or STRATA_QSA_WARP=1|select keep the other
    // scorer there, so the switch says once that it is not used; checked here too, so a short prompt says it as well
    if (!tp_device_ok()) (void) status.on("this CUDA card or with STRATA_QSA_WARP");
    return true;
}
bool qsa_two_pass_check_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_TWO_PASS_CHECK");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
int64_t qsa_two_pass_min_blocks() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_SELECT_TWO_PASS_MIN");
        const long long x = e ? std::atoll(e) : (long long) two_pass::kMinBlocksDefault;
        return (int64_t) (x < 0 ? 0 : x);
    }();
    return v;
}
#ifdef STRATA_Q4_OPT
bool qsa_paged_tc_on() {
    const char* q4 = std::getenv("STRATA_Q4_OPT");
    if (q4 != nullptr && q4[0] == '0') return false;
    const char* v = std::getenv("STRATA_QWEN4_QSA_PAGED_TC");
    if (v != nullptr && v[0] == '0' && v[1] == '\0') return false;
    return true;
}
uint64_t qsa_gather_paged_pooled_bytes(int64_t n_blocks, bool pooled_fp16, bool pooled_fp8) {
    if (n_blocks < 0) return 0;
    const uint64_t row_bytes = pooled_fp8 ? ((uint64_t) IDX_DIM * sizeof(uint8_t))
                             : (pooled_fp16 ? ((uint64_t) IDX_DIM * sizeof(uint16_t))
                                            : ((uint64_t) IDX_DIM * sizeof(float)));
    const uint64_t raw = ((uint64_t) n_blocks + 1u) * row_bytes;
    return (raw + 255u) & ~uint64_t(255u);
}
bool qsa_gather_paged_pooled(const float* pooled, const int32_t* page_table, int64_t n_blocks,
                             const QsaShapes& s, void* dst, uint64_t dst_bytes, void* stream,
                             bool pooled_fp16, bool pooled_fp8) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    if (n_blocks < 0 || dst == nullptr || (reinterpret_cast<uintptr_t>(dst) & 15u) != 0) return false;
    if (n_blocks > 0 && (pooled == nullptr || page_table == nullptr)) return false;
    const uintptr_t src_align = pooled_fp8 ? uintptr_t(3u) : (pooled_fp16 ? uintptr_t(7u) : uintptr_t(15u));
    if (pooled != nullptr && (reinterpret_cast<uintptr_t>(pooled) & src_align) != 0) return false;
    const uint64_t need = qsa_gather_paged_pooled_bytes(n_blocks, pooled_fp16, pooled_fp8);
    if (need == 0 || dst_bytes < need) return false;
    const int64_t blocks = (n_blocks + 8) / 8;
    const unsigned grid = (unsigned) (blocks > 65535 ? 65535 : blocks);
    if (pooled_fp8)
        qsa_gather_paged_pooled_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(
            pooled, page_table, n_blocks, dst);
    else if (pooled_fp16)
        qsa_gather_paged_pooled_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
            pooled, page_table, n_blocks, dst);
    else
        qsa_gather_paged_pooled_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(
            pooled, page_table, n_blocks, dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_gather_paged_pooled: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif

uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }

#ifdef STRATA_Q4_OPT
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool pooled_fp16, bool pooled_fp8) {
#else
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool pooled_fp16) {
#endif
    if (!qsa_two_pass_on() || !tp_device_ok() || n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    if (n_blocks <= 0) return true;
    float2* kn = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + L.kn);
#ifdef STRATA_Q4_OPT
    if (tp_score1_i8_enabled() && max_blocks >= 16 && (reinterpret_cast<uintptr_t>(pooled) & 15u) == 0) {
        if (pooled_fp8)
            tp_keys_i8_kernel<false, true><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
        else if (pooled_fp16)
            tp_keys_i8_kernel<true, false><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
        else
            tp_keys_i8_kernel<false, false><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    } else if (pooled_fp8)
        tp_keys_kernel<false, true><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    else if (pooled_fp16)
        tp_keys_kernel<true, false><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    else
        tp_keys_kernel<false, false><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
#else
    if (pooled_fp16)
        tp_keys_kernel<true><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    else
        tp_keys_kernel<false><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass keys: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

#ifdef STRATA_Q4_OPT
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool pooled_fp16, bool pooled_fp8) {
#else
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool pooled_fp16) {
#endif
    if (nq <= 0) return true;
    if (!qsa_two_pass_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        nq > nq_cap || nq_cap > 4096 || !tp_device_ok())
        return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float2* kn = reinterpret_cast<const float2*>(base + L.kn);
    float2* qc = reinterpret_cast<float2*>(base + L.qc);
    int* mode = reinterpret_cast<int*>(base + L.mode);
    int* cnt = reinterpret_cast<int*>(base + L.cnt);
    int* ids = reinterpret_cast<int*>(base + L.ids);
    int* tiles = reinterpret_cast<int*>(base + L.tiles);
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, "qsa select: two-pass scores on (STRATA_SELECT_TWO_PASS=1): calls whose last query has %lld+ "
                             "blocks score every block in single-pass TF32 and again in 3xTF32 where the bound reaches the "
                             "cut-off (the same cells as the 3xTF32 scorer)\n", (long long) qsa_two_pass_min_blocks());
    const unsigned qtiles = (unsigned) ((nq + TC_QT - 1) / TC_QT);
    const int64_t per = (int64_t) TC_NB * TP1_ITER;
#ifdef STRATA_Q4_OPT
    if (tp_score1_i8_enabled() && max_blocks >= 16 && (reinterpret_cast<uintptr_t>(pooled) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            static std::atomic<int> tp_i8_bin_ok[64];
            int iok = tp_i8_bin_ok[dev].load(std::memory_order_acquire);
            if (iok == 0) {
                strata::core::ScopedCaptureRelaxed capture_guard;
                cudaFuncAttributes fa0{}, fa1{}, fa2{};
                const bool ok80 =
                    cudaFuncGetAttributes(&fa0, tp_score1_i8_kernel<false, false>) == cudaSuccess &&
                    fa0.binaryVersion >= 80 &&
                    cudaFuncGetAttributes(&fa1, tp_score1_i8_kernel<true, false>) == cudaSuccess &&
                    fa1.binaryVersion >= 80 &&
                    cudaFuncGetAttributes(&fa2, tp_score1_i8_kernel<false, true>) == cudaSuccess &&
                    fa2.binaryVersion >= 80;
                if (ok80) {
                    cudaFuncSetAttribute(tp_score1_i8_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tp_score1_i8_kernel<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tp_score1_i8_kernel<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                cudaGetLastError();
                iok = ok80 ? 1 : -1;
                tp_i8_bin_ok[dev].store(iok, std::memory_order_release);
            }
            static std::atomic<int> tp_i8_sms[64];
            int sms = tp_i8_sms[dev].load(std::memory_order_acquire);
            if (sms == 0) {
                int mp = 0;
                if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || mp <= 0) {
                    cudaGetLastError();
                    mp = 64;
                }
                sms = mp;
                tp_i8_sms[dev].store(sms, std::memory_order_release);
            }
            const int64_t qtiles_i8 = (nq + TPI_QT - 1) / TPI_QT;
            const int64_t total_btiles = (reach + TPI_NB - 1) / TPI_NB;
            const int64_t target_ctas = (int64_t) sms * 4;
            const int64_t target_btiles = std::max<int64_t>(1, (target_ctas + qtiles_i8 - 1) / qtiles_i8);
            int64_t iters_i8 = std::max<int64_t>(4, (total_btiles + target_btiles - 1) / target_btiles);
            int64_t btiles_i8 = (total_btiles + iters_i8 - 1) / iters_i8;
            if (btiles_i8 > 65535) {
                iters_i8 = (total_btiles + 65534) / 65535;
                btiles_i8 = (total_btiles + iters_i8 - 1) / iters_i8;
            }
            if (iok > 0 && btiles_i8 > 0 && btiles_i8 <= 65535 && qtiles_i8 <= 65535 && iters_i8 <= 65535) {
                const dim3 grid_i8((unsigned) qtiles_i8, (unsigned) btiles_i8);
                if (pooled_fp8)
                    tp_score1_i8_kernel<false, true><<<grid_i8, 128, 0, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, (int) iters_i8, scores, tiles);
                else if (pooled_fp16)
                    tp_score1_i8_kernel<true, false><<<grid_i8, 128, 0, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, (int) iters_i8, scores, tiles);
                else
                    tp_score1_i8_kernel<false, false><<<grid_i8, 128, 0, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, (int) iters_i8, scores, tiles);
                block_scores_tail_f16_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
                tp_band_i8_f16_kernel<<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(
                    scores, q_idx, steps, max_blocks, kn, qc, mode, cnt, ids, tiles);
                if (pooled_fp8)
                    tp_rescore_i8_f16_kernel<false, true><<<(unsigned) nq, 128, 0, st>>>(
                        pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
                else if (pooled_fp16)
                    tp_rescore_i8_f16_kernel<true, false><<<(unsigned) nq, 128, 0, st>>>(
                        pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
                else
                    tp_rescore_i8_f16_kernel<false, false><<<(unsigned) nq, 128, 0, st>>>(
                        pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
                const int64_t ranges = (reach + (int64_t) TC_NB * TC_ITER - 1) / ((int64_t) TC_NB * TC_ITER);
                const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
                if (pooled_fp8)
                    tp_full_kernel<false, true><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
                else if (pooled_fp16)
                    tp_full_kernel<true, false><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
                else
                    tp_full_kernel<false, false><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
                block_scores_tail_flagged_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, tiles, scores);
                tp_f16_tag_set(dev, scores, tiles, max_blocks);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass scores (i8): %s\n", cudaGetErrorString(e)); std::exit(1); }
                return true;
            }
        } else {
            cudaGetLastError();
        }
    }
    tp_f16_tag_clear_current(scores);
    bool used_fp16_tc = false;
    static const bool tp_fp16_tc_env = [] {
        const char* q4 = std::getenv("STRATA_Q4_OPT");
        if (q4 != nullptr && q4[0] == '0') return false;
        const char* v = std::getenv("STRATA_QWEN4_QSA_TPSCORE_FP16_TC");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (tp_fp16_tc_env && (reinterpret_cast<uintptr_t>(pooled) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            static std::atomic<int> tp_f16_bin_ok[64];
            int fok = tp_f16_bin_ok[dev].load(std::memory_order_acquire);
            if (fok == 0) {
                strata::core::ScopedCaptureRelaxed capture_guard;
                cudaFuncAttributes fa0{}, fa1{};
                const bool ok80 =
                    cudaFuncGetAttributes(&fa0, tp_score1_fp16tc_kernel<true>) == cudaSuccess &&
                    fa0.binaryVersion >= 80 &&
                    cudaFuncGetAttributes(&fa1, tp_score1_fp16tc_kernel<false>) == cudaSuccess &&
                    fa1.binaryVersion >= 80;
                cudaGetLastError();
                fok = ok80 ? 1 : -1;
                tp_f16_bin_ok[dev].store(fok, std::memory_order_release);
            }
            static std::atomic<int> tp_f16_sms[64];
            int sms = tp_f16_sms[dev].load(std::memory_order_acquire);
            if (sms == 0) {
                int mp = 0;
                if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || mp <= 0) {
                    cudaGetLastError();
                    mp = 64;
                }
                sms = mp;
                tp_f16_sms[dev].store(sms, std::memory_order_release);
            }
            const int64_t qtiles_f16 = (nq + TPF_QT - 1) / TPF_QT;
            const int64_t total_btiles = (reach + TPF_NB - 1) / TPF_NB;
            const int64_t target_ctas = (int64_t) sms * 4;
            const int64_t target_btiles = std::max<int64_t>(1, (target_ctas + qtiles_f16 - 1) / qtiles_f16);
            int64_t iters_f16 = std::max<int64_t>(4, (total_btiles + target_btiles - 1) / target_btiles);
            int64_t btiles_f16 = (total_btiles + iters_f16 - 1) / iters_f16;
            if (btiles_f16 > 65535) {
                iters_f16 = (total_btiles + 65534) / 65535;
                btiles_f16 = (total_btiles + iters_f16 - 1) / iters_f16;
            }
            if (fok > 0 && btiles_f16 > 0 && btiles_f16 <= 65535 && qtiles_f16 <= 65535 && iters_f16 <= 65535) {
                static std::atomic<bool> carve_tp_f16[64];
                if (!carve_tp_f16[dev].load(std::memory_order_acquire)) {
                    strata::core::ScopedCaptureRelaxed capture_guard;
                    cudaFuncSetAttribute(tp_score1_fp16tc_kernel<true, false>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tp_score1_fp16tc_kernel<false, false>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(tp_score1_fp16tc_kernel<false, true>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaGetLastError();
                    carve_tp_f16[dev].store(true, std::memory_order_release);
                }
                const dim3 grid_f16((unsigned) qtiles_f16, (unsigned) btiles_f16);
                if (pooled_fp8)
                    tp_score1_fp16tc_kernel<false, true><<<grid_f16, 128, 0, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, (int) iters_f16, scores, tiles);
                else if (pooled_fp16)
                    tp_score1_fp16tc_kernel<true, false><<<grid_f16, 128, 0, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, (int) iters_f16, scores, tiles);
                else
                    tp_score1_fp16tc_kernel<false, false><<<grid_f16, 128, 0, st>>>(
                        pooled, q_idx, steps, nq, max_blocks, reach, (int) iters_f16, scores, tiles);
                used_fp16_tc = true;
            }
        } else {
            cudaGetLastError();
        }
    }
    if (!used_fp16_tc) {
        static const bool tp_score1_4cta_env = [] {
            const char* q4 = std::getenv("STRATA_Q4_OPT");
            if (q4 != nullptr && q4[0] == '0') return false;
            const char* v = std::getenv("STRATA_QSA_TP_SCORE1_4CTA");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        bool used_4cta = false;
        if (tp_score1_4cta_env && (reinterpret_cast<uintptr_t>(pooled) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0) {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                static std::atomic<int> tp4_bin_ok[64];
                int fok = tp4_bin_ok[dev].load(std::memory_order_acquire);
                if (fok == 0) {
                    strata::core::ScopedCaptureRelaxed capture_guard;
                    cudaFuncAttributes fa0{}, fa1{}, fa2{};
                    const bool ok80 =
                        cudaFuncGetAttributes(&fa0, tp_score1_4cta_kernel<false, false>) == cudaSuccess &&
                        fa0.binaryVersion >= 80 &&
                        cudaFuncGetAttributes(&fa1, tp_score1_4cta_kernel<true, false>) == cudaSuccess &&
                        fa1.binaryVersion >= 80 &&
                        cudaFuncGetAttributes(&fa2, tp_score1_4cta_kernel<false, true>) == cudaSuccess &&
                        fa2.binaryVersion >= 80;
                    if (ok80) {
                        cudaFuncSetAttribute(tp_score1_4cta_kernel<false, false>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        cudaFuncSetAttribute(tp_score1_4cta_kernel<true, false>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        cudaFuncSetAttribute(tp_score1_4cta_kernel<false, true>,
                                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    }
                    cudaGetLastError();
                    fok = ok80 ? 1 : -1;
                    tp4_bin_ok[dev].store(fok, std::memory_order_release);
                }
                if (fok > 0) {
                    const dim3 g4(qtiles, (unsigned) ((reach + per - 1) / per));
                    if (pooled_fp8)
                        tp_score1_4cta_kernel<false, true><<<g4, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
                    else if (pooled_fp16)
                        tp_score1_4cta_kernel<true, false><<<g4, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
                    else
                        tp_score1_4cta_kernel<false, false><<<g4, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
                    used_4cta = true;
                }
            } else {
                cudaGetLastError();
            }
        }
        if (!used_4cta) {
            if (pooled_fp8)
                tp_score1_kernel<false, true><<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
            else if (pooled_fp16)
                tp_score1_kernel<true, false><<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
            else
                tp_score1_kernel<false, false><<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
        }
    }
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    tp_band_kernel<<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(scores, q_idx, steps, max_blocks, kn, qc,
                                                                                 mode, cnt, ids, tiles);
    if (pooled_fp8)
        tp_rescore_kernel<false, true><<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    else if (pooled_fp16)
        tp_rescore_kernel<true, false><<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    else
        tp_rescore_kernel<false, false><<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const int64_t ranges = (reach + (int64_t) TC_NB * TC_ITER - 1) / ((int64_t) TC_NB * TC_ITER);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    if (pooled_fp8)
        tp_full_kernel<false, true><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
    else if (pooled_fp16)
        tp_full_kernel<true, false><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
    else
        tp_full_kernel<false, false><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
#else
    if (pooled_fp16)
        tp_score1_kernel<true><<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    else
        tp_score1_kernel<false><<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    tp_band_kernel<<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(scores, q_idx, steps, max_blocks, kn, qc,
                                                                                 mode, cnt, ids, tiles);
    if (pooled_fp16)
        tp_rescore_kernel<true><<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    else
        tp_rescore_kernel<false><<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const int64_t ranges = (reach + (int64_t) TC_NB * TC_ITER - 1) / ((int64_t) TC_NB * TC_ITER);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    if (pooled_fp16)
        tp_full_kernel<true><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
    else
        tp_full_kernel<false><<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, tiles, scores);
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream) {
    if (nq <= 0 || scratch == nullptr) return;
    const size_t mark = (size_t) ((max_blocks + 31) / 32) * 4;
    if (mark > 48 * 1024) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "qsa two-pass check: %lld blocks are too many to check\n", (long long) max_blocks);
        return;
    }
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
#ifdef STRATA_Q4_OPT
    const int* tp_tiles_chk = nullptr;
    if (tp_f16_tag_get_current(scores, max_blocks, tp_tiles_chk)) {
        tp_check_f16_kernel<<<(unsigned) nq, 256, mark, (cudaStream_t) stream>>>(
            scores, ids, ref_scores, ref_ids, steps, max_blocks, cap, reinterpret_cast<const float2*>(base + L.kn),
            reinterpret_cast<const float2*>(base + L.qc), reinterpret_cast<const int*>(base + L.mode),
            reinterpret_cast<const int*>(base + L.cnt), reinterpret_cast<const int*>(base + L.ids),
            reinterpret_cast<const int*>(base + L.tiles));
    } else
#endif
    tp_check_kernel<<<(unsigned) nq, 256, mark, (cudaStream_t) stream>>>(
        scores, ids, ref_scores, ref_ids, steps, max_blocks, cap, reinterpret_cast<const float2*>(base + L.kn),
        reinterpret_cast<const float2*>(base + L.qc), reinterpret_cast<const int*>(base + L.mode),
        reinterpret_cast<const int*>(base + L.cnt), reinterpret_cast<const int*>(base + L.ids),
        reinterpret_cast<const int*>(base + L.tiles));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass check: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_scores_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                           const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, const QsaShapes& s,
#ifdef STRATA_Q4_OPT
                           float* scores, void* stream, bool pooled_fp16, bool pooled_paged, bool pooled_fp8,
                           bool defer_uncomm, bool shared_prefix_dedup) {
#else
                           float* scores, void* stream, bool pooled_fp16) {
#endif
    if (cap_runs <= 0 || !meta || !slot_qsa) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_meta: unsupported geometry\n");
        std::exit(1);
    }
#ifdef STRATA_Q4_OPT
#if !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    if (pooled_paged) {
        const dim3 grid(256u, (unsigned) cap_runs);
        const cudaStream_t st = (cudaStream_t) stream;
        const bool early = scores_early_exit();
        if (shared_prefix_dedup) {
            if (pooled_fp8)
                block_scores_shared_prefix_meta_kernel<false, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else if (pooled_fp16)
                block_scores_shared_prefix_meta_kernel<true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else
                block_scores_shared_prefix_meta_kernel<false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            if (pooled_fp8 && defer_uncomm)
                block_scores_runs_meta_paged_kernel<false, true, true, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
            else if (pooled_fp8)
                block_scores_runs_meta_paged_kernel<false, true, false, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
            else if (pooled_fp16)
                block_scores_runs_meta_paged_kernel<true, false, false, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
            else
                block_scores_runs_meta_paged_kernel<false, false, false, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
        } else {
            if (pooled_fp8 && defer_uncomm)
                block_scores_runs_meta_paged_kernel<false, true, true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
            else if (pooled_fp8)
                block_scores_runs_meta_paged_kernel<false, true, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
            else if (pooled_fp16)
                block_scores_runs_meta_paged_kernel<true, false, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
            else
                block_scores_runs_meta_paged_kernel<false, false, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_meta paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    static const int run_share = [] {
        const char* v = std::getenv("STRATA_QSA_SCORES_META_RUN_SHARE");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : 0;
    }();
    const dim3 grid(256u, (unsigned) cap_runs);
    const cudaStream_t st = (cudaStream_t) stream;
#ifdef STRATA_Q4_OPT
    if (run_share > 0 && !(pooled_fp8 && defer_uncomm)) {
#else
    if (run_share > 0) {
#endif
        const bool nq2 = (cap_S <= 2 || run_share == 2);
#ifdef STRATA_Q4_OPT
        if (pooled_fp8) {
            if (nq2)
                block_scores_runs_meta_rows_kernel<2, false, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else
                block_scores_runs_meta_rows_kernel<4, false, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
        } else if (pooled_fp16) {
            if (nq2)
                block_scores_runs_meta_rows_kernel<2, true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else
                block_scores_runs_meta_rows_kernel<4, true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
        } else {
            if (nq2)
                block_scores_runs_meta_rows_kernel<2, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else
                block_scores_runs_meta_rows_kernel<4, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
        }
#else
        if (pooled_fp16) {
            if (nq2)
                block_scores_runs_meta_rows_kernel<2, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else
                block_scores_runs_meta_rows_kernel<4, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
        } else {
            if (nq2)
                block_scores_runs_meta_rows_kernel<2, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
            else
                block_scores_runs_meta_rows_kernel<4, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                    meta, slot_qsa, q_idx, steps, max_blocks, scores);
        }
#endif
    } else {
        const bool early = scores_early_exit();
#ifdef STRATA_Q4_OPT
        if (pooled_fp8 && defer_uncomm)
            block_scores_runs_meta_kernel<false, true, true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
        else if (pooled_fp8)
            block_scores_runs_meta_kernel<false, true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
        else if (pooled_fp16)
            block_scores_runs_meta_kernel<true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
        else
            block_scores_runs_meta_kernel<false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
#else
        if (pooled_fp16)
            block_scores_runs_meta_kernel<true><<<grid, SCORE_WARPS * 32, 0, st>>>(
                meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
        else
            block_scores_runs_meta_kernel<false><<<grid, SCORE_WARPS * 32, 0, st>>>(
                meta, slot_qsa, q_idx, steps, max_blocks, scores, early);
#endif
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_meta: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_topk_meta(const BatchStepMeta* meta, const float* scores, const int32_t* steps, int64_t cap_S,
                         int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream) {
    if (cap_S <= 0 || !meta) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk_meta: unsupported geometry or cap\n");
        std::exit(1);
    }
    const int64_t fit = (int64_t) TK_T * TK_PER;
    const float tau_prune = qsa_tau_prune();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (qsa_topk_reg_nospill_on()) {
        launch_block_topk_nospill(scores, steps, cap_S, max_blocks, cap, ids, tau_prune, meta, (cudaStream_t) stream, max_blocks);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk_meta (nospill): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    if (max_blocks > fit)
        block_topk_wide_kernel<false><<<(unsigned) cap_S, TK_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids, tau_prune, meta);
    else
        block_topk_reg_kernel<TK_PER><<<(unsigned) cap_S, TK_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids, tau_prune, meta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk_meta: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
// STRATA_SELECT_LONG_META=1 (CUDA, opt-in): BatchStepMeta-gated 2-kernel multi-CTA top-k (part + merge)
// over the caller's multi_scratch (qsa_topk_multi_scratch_ints).
//
// Partition p in 0..MP_P-1 scans blocks [lo_p, hi_p) of query qi (skipping qi >= meta->active_S and n_kv <= width)
// and emits the candidate blocks (order_key, block_id) that contribute >= 1 cell to slice p's local weighted top
// `width` in strictly ascending block_id order (at most ceil((width - 1) / R) + 2 <= 514 <= MP_CAP_PER_PART blocks).
// Every block contributing >= 1 cell to the global weighted top `width` must also contribute >= 1 cell to its own
// slice's local weighted top `width`, and concatenating slices 0..MP_P-1 yields <= MP_P * MP_CAP_PER_PART candidates
// in globally ascending block_id order with exact original weights (R, or wtail on n_bid).  block_topk_multi_merge_kernel
// then runs the exact 4-pass weighted radix threshold + lowest-block tie-break + ascending cell emit in one CTA per
// query, bitwise identical to block_topk_wide_kernel<false> and qsa_block_topk_ref.
constexpr int MP_P = 8;
constexpr int MP_PART_T = 512;
constexpr int MP_PART_W = MP_PART_T / 32;
constexpr int MP_PART_U = 4;
constexpr int MP_CAP_PER_PART = 520;
constexpr int MP_SCRATCH_HDR = 16;
constexpr int MP_SCRATCH_KEYS = MP_SCRATCH_HDR;
constexpr int MP_SCRATCH_BIDS = MP_SCRATCH_KEYS + MP_P * MP_CAP_PER_PART;
constexpr int MP_SCRATCH_END = MP_SCRATCH_BIDS + MP_P * MP_CAP_PER_PART;
static_assert(MP_SCRATCH_END <= MT_Q_INTS, "part+merge candidates fit inside MT_Q_INTS per query");

constexpr int MP_MERGE_T = 512;
constexpr int MP_MERGE_W = MP_MERGE_T / 32;
constexpr int MP_MERGE_PER = 9;
static_assert(MP_MERGE_W * MP_MERGE_PER * 32 >= MP_P * MP_CAP_PER_PART, "merge registers cover all part candidates");

__device__ __forceinline__ void mp_choose_digit(const int* s_tot, int64_t width, int shift,
                                                uint32_t& prefix, int& above,
                                                int* s_scan_w, int& s_digit, int& s_above) {
    const int t = (int) threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int v = 0, x = 0;
    if (t < 256) {
        v = s_tot[255 - t];
        x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) s_scan_w[warp] = x;
    }
    __syncthreads();
    if (t < 256) {
        int inc = x;
        for (int w2 = 0; w2 < warp; ++w2) inc += s_scan_w[w2];
        const int before = above + inc - v;
        if (before < width && (above + inc >= width || t == 255)) {
            s_digit = 255 - t;
            s_above = before;
        }
    }
    __syncthreads();
    prefix |= (uint32_t) s_digit << shift;
    above = s_above;
    __syncthreads();
}

__global__ void __launch_bounds__(MP_PART_T) block_topk_multi_part_kernel(
    const BatchStepMeta* __restrict__ meta,
    const float* __restrict__ scores,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    int32_t* __restrict__ multi_scratch) {
    const int p = (int) blockIdx.x;
    const int qi = (int) blockIdx.y;
    if (meta != nullptr && qi >= meta->active_S) return;

    const int32_t* st = steps + (int64_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per_cta = (nbe + MP_P - 1) / MP_P;
    const int64_t lo = (int64_t) p * per_cta < nbe ? (int64_t) p * per_cta : nbe;
    const int64_t hi = lo + per_cta < nbe ? lo + per_cta : nbe;
    const int64_t slice_nb = hi - lo;

    int32_t* qs = multi_scratch + (int64_t) qi * MT_Q_INTS;
    uint32_t* dst_keys = reinterpret_cast<uint32_t*>(qs + MP_SCRATCH_KEYS + p * MP_CAP_PER_PART);
    int32_t* dst_bids = qs + MP_SCRATCH_BIDS + p * MP_CAP_PER_PART;

    if (slice_nb <= 0) {
        if (t == 0) qs[p] = 0;
        return;
    }

    const float* sc = scores + (int64_t) qi * max_blocks;
    const int64_t slice_cells = slice_nb * R - ((wtail > 0 && hi == nbe) ? (R - wtail) : 0);
    if (slice_cells <= width) {
        for (int64_t i = t; i < slice_nb; i += MP_PART_T) {
            const int64_t b = lo + i;
            dst_keys[i] = order_key(__ldg(sc + b));
            dst_bids[i] = (int32_t) b;
        }
        if (t == 0) qs[p] = (int32_t) slice_nb;
        return;
    }

    __shared__ int hist[MP_PART_W][256];
    __shared__ int s_hist_tot[256];
    __shared__ int s_scan_w[8];
    __shared__ int s_eq[MP_PART_W];
    __shared__ int s_blk_off[MP_PART_W];
    __shared__ int s_digit, s_above;

    const int64_t n_rows32 = (slice_nb + 31) / 32;
    const int rpw = (int) ((n_rows32 + MP_PART_W - 1) / MP_PART_W);
    const int64_t w_lo_raw = lo + (int64_t) warp * rpw * 32;
    const int64_t w_lo = w_lo_raw < hi ? w_lo_raw : hi;
    const int64_t w_hi = w_lo + (int64_t) rpw * 32 < hi ? w_lo + (int64_t) rpw * 32 : hi;

    auto load_u = [&](int j0, uint32_t (&key)[MP_PART_U]) {
#pragma unroll
        for (int u = 0; u < MP_PART_U; ++u) {
            const int64_t b = w_lo + (int64_t) (j0 + u) * 32 + lane;
            key[u] = (j0 + u < rpw && b < w_hi) ? order_key(__ldg(sc + b)) : 0u;
        }
    };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        uint32_t key[MP_PART_U];
        if (rpw > 0) load_u(0, key);
#pragma unroll 1
        for (int j0 = 0; j0 < rpw; j0 += MP_PART_U) {
            if (j0 > 0) load_u(j0, key);
#pragma unroll
            for (int u = 0; u < MP_PART_U; ++u) {
                if (j0 + u >= rpw) break;
                const int64_t b = w_lo + (int64_t) (j0 + u) * 32 + lane;
                const int bin = (b < w_hi && (key[u] & hi_mask) == prefix) ? (int) ((key[u] >> shift) & 255) : -1;
                const unsigned pend = __ballot_sync(0xffffffffu, bin >= 0);
                if (pend) {
                    const int leader = __ffs(pend) - 1;
                    const int lb = __shfl_sync(0xffffffffu, bin, leader);
                    const unsigned same = __ballot_sync(0xffffffffu, bin == lb);
                    if (lane == leader) atomicAdd(&hist[warp][lb], __popc(same) * R);
                    else if (bin >= 0 && bin != lb) atomicAdd(&hist[warp][bin], R);
                }
                if (bin >= 0 && b == n_bid) atomicAdd(&hist[warp][bin], wtail - R);
            }
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < MP_PART_W; ++w2) sum += hist[w2][t];
            s_hist_tot[t] = sum;
        }
        __syncthreads();
        mp_choose_digit(s_hist_tot, width, shift, prefix, above, s_scan_w, s_digit, s_above);
    }

    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);

    int eq_cells = 0;
    {
        uint32_t key[MP_PART_U];
        if (rpw > 0) load_u(0, key);
#pragma unroll 1
        for (int j0 = 0; j0 < rpw; j0 += MP_PART_U) {
            if (j0 > 0) load_u(j0, key);
#pragma unroll
            for (int u = 0; u < MP_PART_U; ++u) {
                if (j0 + u >= rpw) break;
                const int64_t b = w_lo + (int64_t) (j0 + u) * 32 + lane;
                if (b < w_hi && key[u] == thr) eq_cells += (b == n_bid ? wtail : R);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) eq_cells += __shfl_xor_sync(0xffffffffu, eq_cells, o);
    if (lane == 0) s_eq[warp] = eq_cells;
    __syncthreads();
    if (t == 0) {
        int eb = 0;
        for (int w2 = 0; w2 < MP_PART_W; ++w2) {
            const int e2 = s_eq[w2];
            s_eq[w2] = eb;
            eb += e2;
        }
    }
    __syncthreads();

    auto scan_or_emit = [&](bool do_emit, int out_base) -> int {
        int run_eq = s_eq[warp];
        int blk_cnt = 0;
        uint32_t key[MP_PART_U];
        if (rpw > 0) load_u(0, key);
#pragma unroll 1
        for (int j0 = 0; j0 < rpw; j0 += MP_PART_U) {
            if (j0 > 0) load_u(j0, key);
#pragma unroll
            for (int u = 0; u < MP_PART_U; ++u) {
                if (j0 + u >= rpw) break;
                const int64_t b = w_lo + (int64_t) (j0 + u) * 32 + lane;
                const int w = b < w_hi ? (b == n_bid ? wtail : R) : 0;
                const uint32_t k = key[u];
                const int my_gt = (w && k > thr) ? w : 0;
                const int my_eq = (w && k == thr) ? w : 0;
                if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
                int pe = my_eq;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, pe, o);
                    if (lane >= o) pe += y;
                }
                const int left = eq_budget - (run_eq + pe - my_eq);
                const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                const bool sel_blk = (my_gt + take) > 0;
                const unsigned mask = __ballot_sync(0xffffffffu, sel_blk);
                const int n_sel = __popc(mask);
                if (do_emit && n_sel > 0) {
                    const int off = __popc(mask & ((1u << lane) - 1u));
                    if (sel_blk) {
                        dst_keys[out_base + blk_cnt + off] = k;
                        dst_bids[out_base + blk_cnt + off] = (int32_t) b;
                    }
                }
                blk_cnt += n_sel;
                run_eq += __shfl_sync(0xffffffffu, pe, 31);
            }
        }
        return blk_cnt;
    };

    const int my_blks = scan_or_emit(false, 0);
    if (lane == 0) s_blk_off[warp] = my_blks;
    __syncthreads();
    if (t == 0) {
        int bo = 0;
        for (int w2 = 0; w2 < MP_PART_W; ++w2) {
            const int c2 = s_blk_off[w2];
            s_blk_off[w2] = bo;
            bo += c2;
        }
        qs[p] = bo;
    }
    __syncthreads();
    (void) scan_or_emit(true, s_blk_off[warp]);
}

__global__ void __launch_bounds__(MP_MERGE_T) block_topk_multi_merge_kernel(
    const BatchStepMeta* __restrict__ meta,
    const int32_t* __restrict__ steps,
    int64_t cap,
    int32_t* __restrict__ ids,
    const int32_t* __restrict__ multi_scratch) {
    const int qi = (int) blockIdx.x;
    if (meta != nullptr && qi >= meta->active_S) return;

    const int32_t* st = steps + (int64_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    int32_t* out = ids + (int64_t) qi * cap;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += MP_MERGE_T) out[j] = (int32_t) j;
        return;
    }

    __shared__ int hist[MP_MERGE_W][256];
    __shared__ int s_hist_tot[256];
    __shared__ int s_scan_w[8];
    __shared__ int s_gt[MP_MERGE_W], s_eq[MP_MERGE_W];
    __shared__ int s_part_off[MP_P + 1];
    __shared__ int s_digit, s_above, s_total_sel;

    const int32_t* qs = multi_scratch + (int64_t) qi * MT_Q_INTS;
    const uint32_t* src_keys = reinterpret_cast<const uint32_t*>(qs + MP_SCRATCH_KEYS);
    const int32_t* src_bids = qs + MP_SCRATCH_BIDS;

    if (t == 0) {
        int off = 0;
        s_part_off[0] = 0;
#pragma unroll
        for (int p = 0; p < MP_P; ++p) {
            off += qs[p];
            s_part_off[p + 1] = off;
        }
    }
    __syncthreads();

    const int M = s_part_off[MP_P];
    const int m_rows = (M + 31) >> 5;
    const int m_rpw = (m_rows + MP_MERGE_W - 1) / MP_MERGE_W;
    const int w_m0 = warp * m_rpw * 32 < M ? warp * m_rpw * 32 : M;
    const int w_m1 = w_m0 + m_rpw * 32 < M ? w_m0 + m_rpw * 32 : M;
    const int wtail = (int) (n_kv - n_bid * R);

    uint32_t mk[MP_MERGE_PER];
    int32_t mb[MP_MERGE_PER];
#pragma unroll
    for (int u = 0; u < MP_MERGE_PER; ++u) {
        const int m = w_m0 + u * 32 + lane;
        if (u < m_rpw && m < w_m1) {
            int p = 0;
#pragma unroll
            for (int q = 1; q < MP_P; ++q) {
                if (m >= s_part_off[q]) p = q;
            }
            const int idx = p * MP_CAP_PER_PART + (m - s_part_off[p]);
            mk[u] = src_keys[idx];
            mb[u] = src_bids[idx];
        } else {
            mk[u] = 0u;
            mb[u] = -1;
        }
    }

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int u = 0; u < MP_MERGE_PER; ++u) {
            const int32_t b = mb[u];
            if (b >= 0 && (mk[u] & hi_mask) == prefix) {
                const int w = ((int64_t) b == n_bid) ? wtail : R;
                atomicAdd(&hist[warp][(mk[u] >> shift) & 255], w);
            }
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < MP_MERGE_W; ++w2) sum += hist[w2][t];
            s_hist_tot[t] = sum;
        }
        __syncthreads();
        mp_choose_digit(s_hist_tot, width, shift, prefix, above, s_scan_w, s_digit, s_above);
    }

    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);
    int gt = 0, eq = 0;
#pragma unroll
    for (int u = 0; u < MP_MERGE_PER; ++u) {
        const int32_t b = mb[u];
        if (b >= 0) {
            const int w = ((int64_t) b == n_bid) ? wtail : R;
            if (mk[u] > thr) gt += w;
            else if (mk[u] == thr) eq += w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < MP_MERGE_W; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
        s_total_sel = sb;
    }
    __syncthreads();

    int run_sel = s_gt[warp], run_eq = s_eq[warp];
#pragma unroll
    for (int u = 0; u < MP_MERGE_PER; ++u) {
        if (u < m_rpw) {
            const int32_t b = mb[u];
            const int w = b >= 0 ? (((int64_t) b == n_bid) ? wtail : R) : 0;
            const uint32_t k = mk[u];
            const int my_gt = (w && k > thr) ? w : 0;
            const int my_eq = (w && k == thr) ? w : 0;
            if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) != 0u) {
                int pe = my_eq;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, pe, o);
                    if (lane >= o) pe += y;
                }
                const int left = eq_budget - (run_eq + pe - my_eq);
                const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
                const int my_sel = my_gt + take;
                int ps = my_sel;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, ps, o);
                    if (lane >= o) ps += y;
                }
                int32_t* dst = out + run_sel + ps - my_sel;
                for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) ((int64_t) b * R + c);
                run_eq += __shfl_sync(0xffffffffu, pe, 31);
                run_sel += __shfl_sync(0xffffffffu, ps, 31);
            }
        }
    }
    const int actual_sel = s_total_sel;
    if (actual_sel < width) {
        for (int64_t j = actual_sel + t; j < width; j += MP_MERGE_T) out[j] = -1;
    }
}
}  // namespace

bool qsa_select_long_meta_on() {
    const char* v = std::getenv("STRATA_SELECT_LONG_META");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

void qsa_block_topk_long_meta(const BatchStepMeta* meta, const float* scores, const int32_t* steps, int64_t cap_S,
                              int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                              int32_t* multi_scratch) {
    if (cap_S <= 0 || !meta) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk_long_meta: unsupported geometry or cap\n");
        std::exit(1);
    }
    const float tau_prune = qsa_tau_prune();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (qsa_topk_reg_nospill_on() &&
        !(max_blocks > (int64_t) TK_T * TK_PER_MAX && qsa_select_long_meta_on() &&
          multi_scratch != nullptr && tau_prune <= 0.0f && cap_S <= MT_MAXQ && s.idx_top_k <= 2048)) {
        launch_block_topk_nospill(scores, steps, cap_S, max_blocks, cap, ids, tau_prune, meta, (cudaStream_t) stream, max_blocks);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk_long_meta (nospill): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    if (max_blocks > (int64_t) TK_T * TK_PER_MAX) {
        if (qsa_select_long_meta_on() && multi_scratch != nullptr && tau_prune <= 0.0f &&
            cap_S <= MT_MAXQ && s.idx_top_k <= 2048) {
            const cudaStream_t st = (cudaStream_t) stream;
            block_topk_multi_part_kernel<<<dim3((unsigned) MP_P, (unsigned) cap_S), MP_PART_T, 0, st>>>(
                meta, scores, steps, max_blocks, multi_scratch);
            block_topk_multi_merge_kernel<<<(unsigned) cap_S, MP_MERGE_T, 0, st>>>(
                meta, steps, cap, ids, multi_scratch);
        } else {
            block_topk_wide_kernel<false><<<(unsigned) cap_S, TK_T, 0, (cudaStream_t) stream>>>(
                scores, steps, max_blocks, cap, ids, tau_prune, meta);
        }
    } else if (max_blocks <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) cap_S, TK_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids, tau_prune, meta);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) cap_S, TK_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, ids, tau_prune, meta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk_long_meta: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_tp_stats) != cudaSuccess) { cudaGetLastError(); return false; }
    const size_t bytes = sizeof(unsigned long long) * two_pass::kStatCount;
    if (cudaMemcpyAsync(out, p, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        (reset && cudaMemsetAsync(p, 0, bytes, st) != cudaSuccess) || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
#else   // HIP: the two-pass scorer is CUDA-only (the gfx12 WMMA scorer has another arithmetic); nothing runs
bool qsa_select_long_meta_on() { return false; }
bool qsa_two_pass_on() {   // false; a set switch says once that it is not used here
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_TWO_PASS"));
    return status.on("HIP");
}
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() { return two_pass::kMinBlocksDefault; }
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }
#ifdef STRATA_Q4_OPT
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*, bool, bool) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t, bool, bool) { return false; }
#else
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t) { return false; }
#endif
void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }
#ifdef STRATA_Q4_OPT
bool qsa_paged_tc_on() { return false; }
uint64_t qsa_gather_paged_pooled_bytes(int64_t n_blocks, bool pooled_fp16, bool pooled_fp8) {
    if (n_blocks < 0) return 0;
    const uint64_t row_bytes = pooled_fp8 ? ((uint64_t) IDX_DIM * sizeof(uint8_t))
                             : (pooled_fp16 ? ((uint64_t) IDX_DIM * sizeof(uint16_t))
                                            : ((uint64_t) IDX_DIM * sizeof(float)));
    return (((uint64_t) n_blocks + 1u) * row_bytes + 255u) & ~uint64_t(255u);
}
bool qsa_gather_paged_pooled(const float*, const int32_t*, int64_t, const QsaShapes&, void*, uint64_t, void*, bool, bool) {
    return false;
}
#endif
#endif

// =================================================================================================
// PR 3.2 (STRATA_QSA_LSA_SCAN): LSA (arXiv:2610.42147) Zero-Materialization 3-Pass QSA Indexer
// =================================================================================================
namespace {

constexpr int kLsaShortlistCap = 4096;   // 4096 * 8 B = 32 KiB/query shortlist (vs 1.05 MiB/query full score row at 1M!)
constexpr int kLsaSampleCap = 10240;     // 10240 * 4 B = 40 KiB SMEM: EXACT 32-bit order keys (0 quantization widening!)
constexpr int kLsaSampleStride = 23;   // prime stride + stratified jitter prevents periodic aliasing
constexpr float kLsaSafetyDelta = 1e-4f;

inline bool lsa_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

__device__ __forceinline__ float lsa_float_from_order_key(uint32_t ok) {
    const uint32_t bits = (ok & 0x80000000u) ? (ok & 0x7fffffffu) : (~ok);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int lsa_block_scan_256(int val, int* s_warp) {
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp[lane] = w;
    }
    __syncthreads();
    const int base = warp > 0 ? s_warp[warp - 1] : 0;
    __syncthreads();
    return base + x - val;
}

// Pass 1: Floyd-Rivest stride-24 register/SMEM exact 32-bit histogram -> conservative threshold theta[qi] (0 HBM score writes!)
__global__ void __launch_bounds__(256)
k_qsa_sample_threshold(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                       const int32_t* __restrict__ steps, int64_t max_blocks,
                       int target_cands, float* __restrict__ theta_out,
                       int32_t* __restrict__ cnt_out, int32_t* __restrict__ fail_out) {
    __shared__ uint32_t s_ok[kLsaSampleCap];   // 40,960 B: exact 32-bit order keys (no 16-bit bin bloat!)
    __shared__ uint32_t s_hist[256];           //  1,024 B
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];

    if (t == 0) {
        cnt_out[qi] = 0;
        fail_out[qi] = 0;
    }
    if (n_kv <= width || n_bid <= 512) {
        if (t == 0) theta_out[qi] = -FLT_MAX;
        return;
    }
    const int64_t nb = n_bid < max_blocks ? n_bid : max_blocks;
    int stride = kLsaSampleStride;
    while ((nb + stride - 1) / stride > kLsaSampleCap) stride += 6;
    const int n_samp = (int) ((nb + stride - 1) / stride);

    // Load this query's 4 indexer heads into registers (16 floats/lane)
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;

    // Stratified prime-stride scan computing exact sum_h ReLU(q_h . k_b) in registers using 6-shuffle reduce-scatter
    const int q_jit = (int) ((qi * 7) % stride);
    for (int si = warp; si < n_samp; si += 8) {
        int64_t b = (int64_t) si * stride + ((si * 13 + q_jit) % stride);
        if (b >= nb) b = nb - 1;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            d[h] = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
        float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
        r += __shfl_xor_sync(0xffffffffu, r, 4);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        r += __shfl_xor_sync(0xffffffffu, r, 1);
        const float s1 = __shfl_sync(0xffffffffu, r, 8);
        const float s2 = __shfl_sync(0xffffffffu, r, 16);
        const float s3 = __shfl_sync(0xffffffffu, r, 24);
        if (lane == 0) {
            float score = 0.0f;
            if (r > 0.0f) score += r;
            if (s1 > 0.0f) score += s1;
            if (s2 > 0.0f) score += s2;
            if (s3 > 0.0f) score += s3;
            s_ok[si] = order_key(score);
        }
    }
    __syncthreads();

    // Floyd-Rivest conservative sample rank admitting ~target_cands (768..1024) blocks
    int need = (target_cands + stride - 1) / stride + 4;
    if (need > n_samp) need = n_samp;
    if (need < 1) need = 1;

    // 4-pass 256-bin exact 32-bit radix select over s_ok[0..n_samp-1] (0 HBM traffic)
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0u;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n_samp; i += 256) {
            const uint32_t k = s_ok[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= need) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    if (t == 0) {
        const float th = lsa_float_from_order_key(prefix);
        theta_out[qi] = th - kLsaSafetyDelta;
    }
}

// Pass 2 (Exact / Pre-sm80 / HIP): Exact FP32 warp dot products filtering score >= theta[qi] in registers
__global__ void __launch_bounds__(256)
k_qsa_fp32_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                     int64_t nq, int64_t max_blocks, int64_t reach,
                     const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                     int32_t* __restrict__ shortlist_cnt) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const float th = theta[qi];

    // Load query once per warp
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    // Block 0, warp 0 appends the unfinished tail block n_bid (+1e9f) if present
    if (blockIdx.x == 0 && warp == 0 && (n_kv % R) != 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0) {
            score += 1e9f;
            const int pos = atomicAdd(&shortlist_cnt[qi], 1);
            if (pos < kLsaShortlistCap) {
                shortlist[qi * kLsaShortlistCap + pos] =
                    ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) n_bid);
            }
        }
    }

    // Each CTA scans 256 blocks (8 warps x 32 blocks/warp), compacting survivors in SMEM
    __shared__ uint64_t s_buf[256];
    __shared__ int s_n;
    __shared__ int s_gbase;
    if (t == 0) s_n = 0;
    __syncthreads();

    const int64_t b_base = (int64_t) blockIdx.x * 256;
    const int64_t b_end = n_bid < reach ? n_bid : reach;
    const int64_t b_lim = b_end < max_blocks ? b_end : max_blocks;
    for (int step_b = 0; step_b < 32; ++step_b) {
        const int64_t b = b_base + step_b * 8 + warp;
        if (b >= b_lim) break;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0 && score >= th) {
            const int lp = atomicAdd(&s_n, 1);
            if (lp < 256) s_buf[lp] = ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
        }
    }
    __syncthreads();
    const int n_surv = s_n < 256 ? s_n : 256;
    if (n_surv > 0) {
        if (t == 0) s_gbase = atomicAdd(&shortlist_cnt[qi], n_surv);
        __syncthreads();
        const int gb = s_gbase;
        if (t < n_surv && gb + t < kLsaShortlistCap) {
            shortlist[qi * kLsaShortlistCap + gb + t] = s_buf[t];
        }
    }
}

#if !defined(__HIPCC__)
// Pass 2 (sm_80+ Fast): Tiled Ozaki 3xFP16 m16n8k16 Tensor-Core scan (22-bit precision, 2x TC throughput, single K-stage,
// 4 CTAs/SM on sm_120) filtering score >= theta[qi] IN REGISTERS (0 HBM score matrix writes!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128, 3)
#endif
k_qsa_tc_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t nq, int64_t max_blocks, int64_t reach,
                   const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                   int32_t* __restrict__ shortlist_cnt) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) reach; (void) theta; (void) shortlist; (void) shortlist_cnt;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Fp16x3 U;
    __shared__ float s_theta[TC_QT];
    __shared__ int32_t s_nbid[TC_QT];
    __shared__ int32_t s_nkv[TC_QT];
    __shared__ int32_t s_width[TC_QT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;

    if (t < TC_QT) {
        const int64_t qi = q0 + t;
        if (qi < nq) {
            const int32_t* st = steps + qi * kStepCount;
            s_nkv[t] = st[kStepNKv];
            s_nbid[t] = st[kStepNBid];
            s_width[t] = st[kStepWidth];
            s_theta[t] = theta[qi];
        } else {
            s_nkv[t] = 0;
            s_nbid[t] = 0;
            s_width[t] = 0;
            s_theta[t] = FLT_MAX;
        }
    }
    __syncthreads();

    int hi_nbid = 0;
    bool any_sparse = false;
#pragma unroll
    for (int r = 0; r < TC_QT; ++r) {
        if (s_nkv[r] > s_width[r]) {
            any_sparse = true;
            if (s_nbid[r] > hi_nbid) hi_nbid = s_nbid[r];
        }
    }
    if (!any_sparse || b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    // CTA blockIdx.y == 0 also scores and appends the unfinished tail block n_bid (+1e9f) for each query in [q0..q0+15]
    if (blockIdx.y == 0) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int r = h; r < TC_QT; r += 4) {
            const int64_t qi = q0 + r;
            if (qi < nq && s_nkv[r] > s_width[r] && (s_nkv[r] % R) != 0 && s_nbid[r] < max_blocks) {
                const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int ih = 0; ih < IDX_HEADS; ++ih) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb + ih * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    if (d > 0.0f) score += d;
                }
                if (lane == 0) {
                    score += 1e9f;
                    const int pos = atomicAdd(&shortlist_cnt[qi], 1);
                    if (pos < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + pos] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) s_nbid[r]);
                    }
                }
            }
        }
    }

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const int64_t row_a = q0 + gid;
        const int64_t row_b = q0 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            pack_ozaki_fp16x2(va0.x, va0.y, aq_hi[s][0], aq_lo[s][0]);
            pack_ozaki_fp16x2(vb0.x, vb0.y, aq_hi[s][1], aq_lo[s][1]);
            pack_ozaki_fp16x2(va1.x, va1.y, aq_hi[s][2], aq_lo[s][2]);
            pack_ozaki_fp16x2(vb1.x, vb1.y, aq_hi[s][3], aq_lo[s][3]);
        }
    }

    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int i = t; i < TC_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            uint32_t kh0, kl0, kh1, kl1;
            pack_ozaki_fp16x2(v.x, v.y, kh0, kl0);
            pack_ozaki_fp16x2(v.z, v.w, kh1, kl1);
            const bool is_lo = (c & 2) != 0;
            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, is_lo ? kh0 : kl0, 2);
            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, is_lo ? kh1 : kl1, 2);
            const uint4 packed = is_lo ? make_uint4(recv0, kl0, recv1, kl1) : make_uint4(kh0, recv0, kh1, recv1);
            const int col_swz = (2 * c) ^ ((r & 3) << 2);
            *reinterpret_cast<uint4*>(&U.sK[r][col_swz]) = packed;
        }
        __syncthreads();
        float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_hi[n][0] = acc_hi[n][1] = acc_hi[n][2] = acc_hi[n][3] = 0.f;
            acc_lo[n][0] = acc_lo[n][1] = acc_lo[n][2] = acc_lo[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c_hi = (8 * s + tig) ^ ((gid & 3) << 2);
            const int c_lo = c_hi ^ 4;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2* kr = &U.sK[n * 8 + gid][0];
                const uint2 kh = kr[c_hi];
                const uint2 kl = kr[c_lo];
                mma_f16_k16<false>(acc_lo[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kl.x, kl.y);
                mma_f16_k16<false>(acc_hi[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kh.x, kh.y);
                mma_f16_k16<false>(acc_lo[n], aq_lo[s][0], aq_lo[s][1], aq_lo[s][2], aq_lo[s][3], kh.x, kh.y);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float v0 = fmaf(acc_lo[n][0], kOzakiF16InvScale, acc_hi[n][0]);
            const float v1 = fmaf(acc_lo[n][1], kOzakiF16InvScale, acc_hi[n][1]);
            const float v2 = fmaf(acc_lo[n][2], kOzakiF16InvScale, acc_hi[n][2]);
            const float v3 = fmaf(acc_lo[n][3], kOzakiF16InvScale, acc_hi[n][3]);
            *reinterpret_cast<float2*>(&U.red[h][gid][c])     = make_float2(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) = make_float2(fmaxf(v2, 0.0f), fmaxf(v3, 0.0f));
        }
        __syncthreads();
        // Register-level threshold filter & warp-ballot shortlist compaction (0 HBM score matrix writes!)
        const int64_t b = b0 + lane;
#pragma unroll
        for (int qs = 0; qs < 4; ++qs) {
            const int r = h * 4 + qs;
            const int64_t qi = q0 + r;
            const bool valid = (qi < nq) && (s_nkv[r] > s_width[r]) && (b < s_nbid[r]) && (b < max_blocks);
            float score = 0.0f;
            if (valid) {
                score = (U.red[0][r][lane] + U.red[1][r][lane]) + (U.red[2][r][lane] + U.red[3][r][lane]);
            }
            const bool keep = valid && (score >= s_theta[r]);
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
                const int n_surv = __popc(mask);
                const int rank = __popc(mask & lane_mask);
                int base = 0;
                if (lane == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (keep && base + rank < kLsaShortlistCap) {
                    shortlist[qi * kLsaShortlistCap + base + rank] =
                        ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                }
            }
        }
    }
#endif
}
#endif


#if defined(__HIPCC__)
// STRATA_R9700_Q4 (gfx1201): Fused FP16 WMMA shortlist scan (0 HBM score matrix writes! 25x less VRAM traffic at 128K!).
// Exact 32,768 B LDS -> 2 CTAs/CU, 8 B-waves x 2 Q-tiles, filters score >= theta[qi] in registers via 16-lane ballot.
__global__ void __launch_bounds__(256, 2)
k_qsa_wmma_shortlist_r9700(const _Float16* __restrict__ pooled_f16, const float* __restrict__ dead,
                           const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                           int64_t nq, int64_t max_blocks, int64_t reach,
                           const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                           int32_t* __restrict__ shortlist_cnt) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

    const int64_t qi_l = q0 + lane;
    int nb_ql = 0, nkv_ql = 0, width_ql = 0;
    float th_ql = FLT_MAX;
    if (qi_l < nq) {
        const int32_t* st = steps + qi_l * kStepCount;
        nkv_ql = st[kStepNKv];
        nb_ql = st[kStepNBid];
        width_ql = st[kStepWidth];
        th_ql = theta[qi_l];
    }
    const bool sparse_l = (qi_l < nq) && (nkv_ql > width_ql);
    int hi_nbid = sparse_l ? nb_ql : 0;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    const int64_t b_first = (int64_t) blockIdx.y * WITER_R97 * 8 * 16;
    if (hi_nbid <= 0 || b_first >= reach || b_first >= hi_nbid) return;

    // blockIdx.y == 0 also scores and appends the unfinished tail block n_bid (+1e9f) for each sparse query in [q0..q0+31]
    if (blockIdx.y == 0) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int r = warp; r < WQT_R97; r += 8) {
            const int64_t qi = q0 + r;
            const int nkv_r = __shfl_sync(0xffffffffu, nkv_ql, r);
            const int wid_r = __shfl_sync(0xffffffffu, width_ql, r);
            const int nbid_r = __shfl_sync(0xffffffffu, nb_ql, r);
            if (qi < nq && nkv_r > wid_r && (nkv_r % R) != 0 && nbid_r < max_blocks) {
                const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int ih = 0; ih < IDX_HEADS; ++ih) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb + ih * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    if (d > 0.0f) score += d;
                }
                if (lane == 0) {
                    score += 1e9f;
                    const int pos = atomicAdd(&shortlist_cnt[qi], 1);
                    if (pos < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + pos] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) nbid_r);
                    }
                }
            }
        }
    }

    for (int i = t; i < WQT_R97 * IDX_HEADS * (IDX_DIM / 8); i += 256) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        sel_h8 hv;
        hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
        hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
        hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
        hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
        hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
        hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
        hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
        hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
        *reinterpret_cast<sel_h8*>(&sq[h][qr][(c8 ^ (qr & 7)) * 8]) = hv;
    }
    __syncthreads();

    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;
    const uint32_t l16_mask = (1u << l16) - 1u;
    const int nb_eff_ql = sparse_l ? nb_ql : 0;

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const _Float16* kp = pooled_f16 + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc1[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            sel_h8 Bh_k = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (rv) Bh_k = *reinterpret_cast<const sel_h8*>(kp + kk * 16);
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah0 = *reinterpret_cast<const sel_h8*>(&sq[h][l16][c8]);
                acc0[h] = wmma_f16(Ah0, Bh_k, acc0[h]);
                if (has_q1) {
                    const sel_h8 Ah1 = *reinterpret_cast<const sel_h8*>(&sq[h][16 + l16][c8]);
                    acc1[h] = wmma_f16(Ah1, Bh_k, acc1[h]);
                }
            }
        }
        const int64_t b = b0 + l16;
        const bool b_ok = (b < max_blocks) && (b < hi_nbid);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = 8 * g + i;
            const int nb_r = __shfl_sync(0xffffffffu, nb_eff_ql, qr);
            const float th_r = __shfl_sync(0xffffffffu, th_ql, qr);
            const int64_t qi = q0 + qr;
            float score = 0.0f;
            const bool valid = b_ok && (qi < nq) && (b < nb_r);
            if (valid) {
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc0[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
            }
            const bool keep = valid && (score >= th_r);
            const uint32_t m32 = __ballot_sync(0xffffffffu, keep);
            const uint32_t m16 = (g == 0) ? (m32 & 0xffffu) : (m32 >> 16);
            if (m16 != 0u) {
                const int n_surv = __popc(m16);
                const int rank = __popc(m16 & l16_mask);
                int base = 0;
                if (l16 == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                base = __shfl_sync(0xffffffffu, base, g * 16);
                if (keep && base + rank < kLsaShortlistCap) {
                    shortlist[qi * kLsaShortlistCap + base + rank] =
                        ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                }
            }
        }
        if (has_q1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qr = 16 + 8 * g + i;
                const int nb_r = __shfl_sync(0xffffffffu, nb_eff_ql, qr);
                const float th_r = __shfl_sync(0xffffffffu, th_ql, qr);
                const int64_t qi = q0 + qr;
                float score = 0.0f;
                const bool valid = b_ok && (qi < nq) && (b < nb_r);
                if (valid) {
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc1[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                }
                const bool keep = valid && (score >= th_r);
                const uint32_t m32 = __ballot_sync(0xffffffffu, keep);
                const uint32_t m16 = (g == 0) ? (m32 & 0xffffu) : (m32 >> 16);
                if (m16 != 0u) {
                    const int n_surv = __popc(m16);
                    const int rank = __popc(m16 & l16_mask);
                    int base = 0;
                    if (l16 == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                    base = __shfl_sync(0xffffffffu, base, g * 16);
                    if (keep && base + rank < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + base + rank] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) reach; (void) theta; (void) shortlist; (void) shortlist_cnt;
    __trap();
#endif
}
#endif


#if defined(__HIPCC__)
// STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score QSA selection (HALVES 257.7 GB -> 128.8 GB HBM traffic at 128K!).
// All QSA scores are >= 0.0f, so IEEE-754 non-negative FP16 bits (0x0000..0x7bff) are strictly monotonic unsigned ints!
__device__ __forceinline__ void sel_lds_barrier() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void w2_bitonic_sort_u32_lds(uint32_t* arr, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = arr[i], b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            sel_lds_barrier();
        }
    }
}

// Tail block (dead) gets 0x7c00 (+inf FP16) so it always ranks #1, matching +1e9f in FP32.
__global__ void __launch_bounds__(256, 2)
block_scores_wmma_h16_r9700_kernel(const _Float16* __restrict__ pooled_f16, const float* __restrict__ q_idx,
                                   const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                   uint16_t* __restrict__ out) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

    for (int i = t; i < WQT_R97 * IDX_HEADS * (IDX_DIM / 8); i += 256) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        sel_h8 hv;
        hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
        hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
        hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
        hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
        hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
        hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
        hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
        hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
        *reinterpret_cast<sel_h8*>(&sq[h][qr][(c8 ^ (qr & 7)) * 8]) = hv;
    }
    sel_lds_barrier();

    const int64_t qi_l = q0 + lane;
    int nb_ql = 0, nkv_ql = 0, wid_ql = 0;
    if (qi_l < nq) {
        const int32_t* st = steps + qi_l * kStepCount;
        nkv_ql = st[kStepNKv];
        nb_ql = st[kStepNBid];
        wid_ql = st[kStepWidth];
    }
    const bool sparse_l = (qi_l < nq) && (nkv_ql > wid_ql);
    const int nb_eff_ql = sparse_l ? nb_ql : 0;
    int hi_nbid = nb_eff_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    if (hi_nbid <= 0) return;

    // blockIdx.y == 0 writes the unfinished tail block sentinel 0x7c00 (+inf FP16) for each sparse query
    if (blockIdx.y == 0 && warp == 0 && sparse_l && (nkv_ql - nb_ql * R) > 0 && nb_ql < max_blocks) {
        out[qi_l * max_blocks + nb_ql] = 0x7c00u;
    }

    int lo_nbid = nb_eff_ql;
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 1));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 2));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 4));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 8));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 16));


    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;
    const bool full_q = (q0 + 32) <= nq && ((max_blocks & 1) == 0);

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
        const _Float16* kp = pooled_f16 + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc1[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            sel_h8 Bh_k = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (rv) Bh_k = *reinterpret_cast<const sel_h8*>(kp + kk * 16);
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah0 = *reinterpret_cast<const sel_h8*>(&sq[h][l16][c8]);
                acc0[h] = wmma_f16(Ah0, Bh_k, acc0[h]);
                if (has_q1) {
                    const sel_h8 Ah1 = *reinterpret_cast<const sel_h8*>(&sq[h][16 + l16][c8]);
                    acc1[h] = wmma_f16(Ah1, Bh_k, acc1[h]);
                }
            }
        }
        const int64_t b = b0 + l16;
        if (full_q && (b0 + 16) <= lo_nbid && (b0 + 16) <= max_blocks) {
            // Fast branchless packed uint32_t stores (2x fewer global_store instructions, 4B aligned!)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d0 = acc0[h][i], d1 = acc1[h][i];
                    s0 += d0 > 0.0f ? d0 : 0.0f;
                    s1 += d1 > 0.0f ? d1 : 0.0f;
                }
                const uint32_t h0 = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) fminf(s0, 65504.f));
                const uint32_t h1 = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) fminf(s1, 65504.f));
                const uint32_t h0_hi = __shfl_xor_sync(0xffffffffu, h0, 1);
                const uint32_t h1_hi = __shfl_xor_sync(0xffffffffu, h1, 1);
                if ((l16 & 1) == 0) {
                    const int64_t qi0 = q0 + 8 * g + i;
                    *reinterpret_cast<uint32_t*>(&out[qi0 * max_blocks + b]) = h0 | (h0_hi << 16);
                    *reinterpret_cast<uint32_t*>(&out[(qi0 + 16) * max_blocks + b]) = h1 | (h1_hi << 16);
                }
            }
        } else if (b < max_blocks && b < hi_nbid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t qi0 = q0 + 8 * g + i;
                const int nb0 = __shfl_sync(0xffffffffu, nb_eff_ql, 8 * g + i);
                if (qi0 < nq && b < nb0) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc0[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi0 * max_blocks + b] = __builtin_bit_cast(uint16_t, (_Float16) fminf(score, 65504.f));
                }
            }
            if (has_q1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t qi1 = q0 + 16 + 8 * g + i;
                    const int nb1 = __shfl_sync(0xffffffffu, nb_eff_ql, 16 + 8 * g + i);
                if (qi1 < nq && b < nb1) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < IDX_HEADS; ++h) {
                            const float d = acc1[h][i];
                            score += d > 0.0f ? d : 0.0f;
                        }
                        out[qi1 * max_blocks + b] = __builtin_bit_cast(uint16_t, (_Float16) fminf(score, 65504.f));
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#endif
}

// 4-CTA/CU 256-thread FP16-score top-k: reads uint4 (8 FP16 scores/load, 2x less HBM read than FP32 topk_v2!),
// 1024-bin 10-bit histogram (4 KB LDS, zero-bin register accumulator), 1-pass 32-bin resolve, 100% exact tie-break!
struct alignas(16) H16TopkSmem {
    union {
        int hist[4][996];                    // 15,936 B (0x7c00 >> 5 = 992 < 996; total LDS = 16,128 B <= 16,384 B -> 4 CTAs/CU!)
        struct {
            uint16_t ckey[2048];             //  4,096 B (full 15-bit key)
            int32_t  cidx[2048];             //  8,192 B
            uint32_t win[640];               //  2,560 B
        } p2;
    } u;
};

__global__ void __launch_bounds__(256, 4)
block_topk_wide_h16_r9700_kernel(const uint16_t* __restrict__ scores, const int32_t* __restrict__ steps,
                                 int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ H16TopkSmem S;
    __shared__ int s_h32[32];
    __shared__ int s_wscan[8];
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_sub_d, s_sub_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const uint16_t* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 1) & 7u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n8 = (nb_valid - lead) >> 3;
    const int64_t tail0 = lead + (n8 << 3);
    const uint4* sc8 = reinterpret_cast<const uint4*>(sc + lead);

    // Pass 1: 4-way privatized 996-bin histogram on u >> 5 (0..992) + zero-vector skip + pair-coalesced atomicAdd(2*R)!
#pragma unroll
    for (int i = t; i < 3984; i += 256) (&S.u.hist[0][0])[i] = 0;
    sel_lds_barrier();

    int* const my_h = S.u.hist[warp & 3];
    int zcnt = 0;
    auto add_pair = [&](uint32_t w) {
        if (w == 0u) { zcnt += 2 * R; return; }
        const uint32_t b0 = (w & 0xffffu) >> 5;
        const uint32_t b1 = w >> 21;
        if (b0 == b1) {
            if (b0 == 0u) zcnt += 2 * R; else atomicAdd(&my_h[b0], 2 * R);
        } else {
            if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
            if (b1 == 0u) zcnt += R; else atomicAdd(&my_h[b1], R);
        }
    };
    if (t < lead) {
        const uint32_t b0 = (uint32_t) sc[t] >> 5;
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    for (int64_t i = t; i < n8; i += 256) {
        const uint4 v = sc8[i];
        if ((v.x | v.y | v.z | v.w) == 0u) {
            zcnt += 8 * R;
        } else {
            add_pair(v.x);
            add_pair(v.y);
            add_pair(v.z);
            add_pair(v.w);
        }
    }
    if (tail0 + t < nb_valid) {
        const uint32_t b0 = (uint32_t) sc[tail0 + t] >> 5;
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    if (zcnt > 0) atomicAdd(&my_h[0], zcnt);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&S.u.hist[0][sc[n_bid] >> 5], w_tail - R);
    }
    sel_lds_barrier();

    // Prefix scan descending across 996 bins (4 bins/thread for t < 249)
    int local = 0;
    int bc[4] = {0, 0, 0, 0};
    const int base_desc = 995 - 4 * t;
    if (t < 249) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            bc[j] = (S.u.hist[0][bin] + S.u.hist[1][bin]) + (S.u.hist[2][bin] + S.u.hist[3][bin]);
            local += bc[j];
        }
    }
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    sel_lds_barrier();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) prev += s_wscan[w2];
    const int bef = prev + x - local, aft = prev + x;
    if (bef < width && (aft >= width || t == 255)) {
        int cum = bef, found = base_desc - 3, f_bef = cum, f_cnt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            const int cnt = bc[j];
            if (cum + cnt >= width) { found = bin; f_bef = cum; f_cnt = cnt; break; }
            cum += cnt;
        }
        s_d0 = found; s_above0 = f_bef; s_eq0 = f_cnt;
    }
    sel_lds_barrier();

    const uint32_t d0 = (uint32_t) s_d0;
    const uint32_t d0_sh = d0 << 5;
    const uint32_t d0_hi = (d0 + 1u) << 5;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    uint32_t u_thr = 0u;
    int above_thr = above0;
    bool used_smem_cand = (width <= 2048) && (eq0 <= 2048 * R);
    if (used_smem_cand) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; }
        sel_lds_barrier();
        auto push_u = [&](int64_t b, uint32_t u) {
            if (u >= d0_hi) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < 640) S.u.p2.win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < 2048) { S.u.p2.ckey[p] = (uint16_t) u; S.u.p2.cidx[p] = (int32_t) b; }
            }
        };
        auto check_pair = [&](int64_t b, uint32_t w) {
            const uint32_t u0 = w & 0xffffu, u1 = w >> 16;
            if (u0 >= d0_sh) push_u(b, u0);
            if (u1 >= d0_sh) push_u(b + 1, u1);
        };
        if (t < lead) { const uint32_t u = sc[t]; if (u >= d0_sh) push_u(t, u); }
        for (int64_t i = t; i < n8; i += 256) {
            const uint4 v = sc8[i];
            const int64_t b = lead + (i << 3);
            check_pair(b + 0, v.x);
            check_pair(b + 2, v.y);
            check_pair(b + 4, v.z);
            check_pair(b + 6, v.w);
        }
        if (tail0 + t < nb_valid) { const uint32_t u = sc[tail0 + t]; if (u >= d0_sh) push_u(tail0 + t, u); }
        sel_lds_barrier();

        const int n_cand = s_n_cand;
        if (n_cand <= 2048 && s_n_gt <= 640) {
            if (t < 32) s_h32[t] = 0;
            sel_lds_barrier();
            for (int i = t; i < n_cand; i += 256) atomicAdd(&s_h32[S.u.p2.ckey[i] & 31u], weight(S.u.p2.cidx[i]));
            sel_lds_barrier();
            if (t == 0) {
                int cum = above0, sd = 0;
                for (int d = 31; d >= 0; --d) {
                    if (cum + s_h32[d] >= width) { sd = d; break; }
                    cum += s_h32[d];
                }
                s_sub_d = sd; s_sub_above = cum;
            }
            sel_lds_barrier();
            u_thr = d0_sh | (uint32_t) s_sub_d;
            above_thr = s_sub_above;
            const int eq_budget = width - above_thr;
            for (int i = t; i < n_cand; i += 256) {
                const uint32_t k = S.u.p2.ckey[i];
                if (k > u_thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < 640) S.u.p2.win[p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                } else if (k == u_thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            sel_lds_barrier();
            const int n_gt_all = s_n_gt, n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= 640) {
                if (n_eq_all > 0 && eq_budget > 0) {
                    if (t == 0) s_n_eq = 0;
                    sel_lds_barrier();
                    for (int i = t; i < n_cand; i += 256) {
                        if (S.u.p2.ckey[i] == u_thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            S.u.p2.win[n_gt_all + p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                        }
                    }
                    sel_lds_barrier();
                    int eq_p2 = 1; while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += 256)
                        reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i] = (i < n_eq_all) ? S.u.p2.win[n_gt_all + i] : 0xffffffffu;
                    sel_lds_barrier();
                    w2_bitonic_sort_u32_lds(reinterpret_cast<uint32_t*>(S.u.p2.cidx), eq_p2, t, 256);
                    if (t == 0) {
                        int rem = eq_budget, added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t ent = reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i];
                            const int w = (int) (ent & 7u), tk = rem < w ? rem : w;
                            S.u.p2.win[n_gt_all + added] = (ent & ~7u) | (uint32_t) tk;
                            rem -= tk; ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    sel_lds_barrier();
                }
                const int n_win = s_n_gt;
                int wp2 = 1; while (wp2 < n_win) wp2 <<= 1;
                for (int i = n_win + t; i < wp2; i += 256) S.u.p2.win[i] = 0xffffffffu;
                sel_lds_barrier();
                w2_bitonic_sort_u32_lds(S.u.p2.win, wp2, t, 256);
                int base_off = 0;
                for (int blk0 = 0; blk0 < n_win; blk0 += 256) {
                    const int idx = blk0 + t;
                    const int c0 = idx < n_win ? (int) (S.u.p2.win[idx] & 7u) : 0;
                    int p0 = c0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p0, o);
                        if (lane >= o) p0 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p0;
                    sel_lds_barrier();
                    int wp = 0;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) wp += s_wscan[w2];
                    const int off = base_off + wp + p0 - c0;
                    if (t == 255) s_sub_above = base_off + wp + p0;
                    sel_lds_barrier();
                    base_off = s_sub_above;
                    if (idx < n_win) {
                        const int32_t b = (int32_t) (S.u.p2.win[idx] >> 3);
                        for (int c = 0; c < c0; ++c) out[off + c] = b * R + c;
                    }
                    sel_lds_barrier();
                }
                return;
            }
        }
    }

    if (t < 32) s_h32[t] = 0;
    sel_lds_barrier();
    for (int64_t b = t; b < nb_valid; b += 256) {
        const uint16_t u = sc[b];
        if ((uint32_t) (u >> 5) == d0) atomicAdd(&s_h32[u & 31u], weight(b));
    }
    sel_lds_barrier();
    if (t == 0) {
        int cum = above0, sd = 0;
        for (int d = 31; d >= 0; --d) {
            if (cum + s_h32[d] >= width) { sd = d; break; }
            cum += s_h32[d];
        }
        s_sub_d = sd; s_sub_above = cum;
    }
    sel_lds_barrier();
    u_thr = d0_sh | (uint32_t) s_sub_d;
    int eq_rem = width - s_sub_above;
    int out_pos = 0;
    for (int64_t base = 0; base < nb_valid; base += 256) {
        const int64_t b = base + t;
        const uint16_t u = b < nb_valid ? sc[b] : 0u;
        const bool is_gt = (b < nb_valid) && (u > u_thr);
        const bool is_eq = (b < nb_valid) && (u == u_thr);
        const int w = b < nb_valid ? weight(b) : 0;
        int e_ex = is_eq ? w : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, e_ex, o);
            if (lane >= o) e_ex += y;
        }
        if (lane == 31) s_wscan[warp] = e_ex;
        sel_lds_barrier();
        int e_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) e_wp += s_wscan[w2];
        const int eq_bef = e_wp + e_ex - (is_eq ? w : 0);
        const int eq_tot = e_wp + e_ex;
        if (t == 255) s_n_eq = eq_tot;
        sel_lds_barrier();
        const int take_eq = (is_eq && eq_bef < eq_rem) ? min(w, eq_rem - eq_bef) : 0;
        const int take = is_gt ? w : take_eq;
        int p_ex = take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, p_ex, o);
            if (lane >= o) p_ex += y;
        }
        if (lane == 31) s_wscan[warp] = p_ex;
        sel_lds_barrier();
        int p_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) p_wp += s_wscan[w2];
        const int my_off = out_pos + p_wp + p_ex - take;
        if (t == 255) s_n_gt = out_pos + p_wp + p_ex;
        sel_lds_barrier();
        for (int c = 0; c < take; ++c) out[my_off + c] = (int32_t) (b * R + c);
        out_pos = s_n_gt;
        eq_rem = max(0, eq_rem - s_n_eq);
        sel_lds_barrier();
    }
}
#endif   // __HIPCC__

// without full sort (SORT_OUT=false in fast mode; SORT_OUT=true in exact mode sorts only the <=513 winning block IDs).
template <bool SORT_OUT>
__global__ void __launch_bounds__(256)
k_qsa_radix64_expand(const uint64_t* __restrict__ shortlist, const int32_t* __restrict__ shortlist_cnt,
                     const int32_t* __restrict__ steps, int64_t cap,
                     int32_t* __restrict__ ids, int32_t* __restrict__ fail_out) {
    __shared__ uint64_t s_ent[kLsaShortlistCap];
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above, s_eq_tot;
    __shared__ uint32_t s_win_b[1024];
    __shared__ int s_win_cnt;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        if (t == 0) fail_out[qi] = 0;
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }

    const int cnt = shortlist_cnt[qi];
    if (cnt <= 0 || cnt > kLsaShortlistCap) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }

    auto weight = [&](uint32_t b) -> int {
        return (int64_t) b < n_bid ? R : (int) (n_kv - n_bid * R);
    };

    const uint64_t* src = shortlist + qi * kLsaShortlistCap;
    int my_cells = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = src[i];
        s_ent[i] = e;
        const uint32_t b = ~(uint32_t) e;
        my_cells += weight(b);
    }
    const int cells_before = lsa_block_scan_256(my_cells, s_warp);
    if (t == 255) s_eq_tot = cells_before + my_cells;
    __syncthreads();
    if (s_eq_tot < (int) width) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }
    if (t == 0) fail_out[qi] = 0;

    // 4-pass 8-bit radix cutoff on upper 32 bits (ordered_fp32 score)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const uint32_t sk = (uint32_t) (e >> 32);
            if ((sk & hi_mask) == (prefix & hi_mask)) {
                const int w = weight(~(uint32_t) e);
                if (w > 0) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
            }
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Tie-break on lower 32 bits (~block_id) via 4-pass 8-bit radix cutoff only when eq_cells > eq_budget
    int my_eq = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = s_ent[i];
        if ((uint32_t) (e >> 32) == thr) my_eq += weight(~(uint32_t) e);
    }
    const int eq_pre = lsa_block_scan_256(my_eq, s_warp);
    if (t == 255) s_eq_tot = eq_pre + my_eq;
    __syncthreads();

    uint32_t id_thr = 0u;
    int id_eq_rem = eq_budget;
    const bool need_id_tie = (eq_budget > 0 && s_eq_tot > eq_budget);
    if (need_id_tie) {
        uint32_t id_pref = 0;
        int id_above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[t] = 0;
            __syncthreads();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int i = t; i < cnt; i += 256) {
                const uint64_t e = s_ent[i];
                if ((uint32_t) (e >> 32) == thr) {
                    const uint32_t inv_b = (uint32_t) e;
                    if ((inv_b & hi_mask) == (id_pref & hi_mask)) {
                        const int w = weight(~inv_b);
                        if (w > 0) atomicAdd(&s_hist[(inv_b >> shift) & 255u], (uint32_t) w);
                    }
                }
            }
            __syncthreads();
            if (t == 0) {
                int cum = id_above, d = 255;
                for (; d > 0; --d) {
                    if (cum + (int) s_hist[d] >= eq_budget) break;
                    cum += (int) s_hist[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            id_pref |= (uint32_t) s_digit << shift;
            id_above = s_above;
            __syncthreads();
        }
        id_thr = id_pref;
        id_eq_rem = eq_budget - id_above;
    }

    auto take_cells = [&](uint64_t e) -> int {
        const uint32_t sk = (uint32_t) (e >> 32);
        const uint32_t inv_b = (uint32_t) e;
        const int w = weight(~inv_b);
        if (w <= 0) return 0;
        if (sk > thr) return w;
        if (sk < thr || eq_budget <= 0) return 0;
        if (!need_id_tie) return w;
        if (inv_b > id_thr) return w;
        if (inv_b == id_thr) return id_eq_rem < w ? id_eq_rem : w;
        return 0;
    };

    if constexpr (!SORT_OUT) {
        // Direct emit without any sort!
        int my_sel = 0;
        for (int i = t; i < cnt; i += 256) my_sel += take_cells(s_ent[i]);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const int64_t b = (int64_t) (~(uint32_t) e);
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
            }
        }
    } else {
        // Exact mode: collect <= 513 winning blocks (packed (b << 3) | tk) and sort only the winners
        if (t == 0) s_win_cnt = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const uint32_t b = ~(uint32_t) e;
                const int pos = atomicAdd(&s_win_cnt, 1);
                if (pos < 1024) s_win_b[pos] = (b << 3) | (uint32_t) tk;
            }
        }
        __syncthreads();
        const int nw = s_win_cnt < 1024 ? s_win_cnt : 1024;
        int n2 = 1;
        while (n2 < nw) n2 <<= 1;
        for (int i = nw + t; i < n2; i += 256) s_win_b[i] = 0xffffffffu;
        __syncthreads();
        for (int kk = 2; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                for (int i = t; i < n2; i += 256) {
                    const int p = i ^ j;
                    if (p > i) {
                        const bool up = (i & kk) == 0;
                        const uint32_t a = s_win_b[i], b = s_win_b[p];
                        if ((a > b) == up) { s_win_b[i] = b; s_win_b[p] = a; }
                    }
                }
                __syncthreads();
            }
        }
        // Emit cells in ascending block order
        int my_sel = 0;
        const int per = (nw + 255) / 256;
        const int i0 = t * per;
        const int i1 = i0 + per < nw ? i0 + per : nw;
        for (int i = i0; i < i1; ++i) my_sel += (int) (s_win_b[i] & 7u);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = i0; i < i1; ++i) {
            const uint32_t packed = s_win_b[i];
            const int64_t b = (int64_t) (packed >> 3);
            const int tk = (int) (packed & 7u);
            for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// On-GPU exact fallback (0 D2H sync, 0 score matrix): only runs for queries where fail[qi] != 0
__global__ void __launch_bounds__(256)
k_qsa_lsa_fallback(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t max_blocks, int64_t cap, const int32_t* __restrict__ fail_in,
                   int32_t* __restrict__ ids) {
    const int64_t qi = blockIdx.x;
    if (fail_in[qi] == 0) return;
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const int64_t nb = (n_bid + 1) < max_blocks ? (n_bid + 1) : max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    auto score_block = [&](int64_t b) -> uint32_t {
        const float* key = (b == n_bid) ? dead : (pooled + b * IDX_DIM);
        const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) sc += d;
        }
        if (b == n_bid && (n_kv % R) != 0) sc += 1e9f;
        return order_key(sc);
    };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = warp; b < nb; b += 8) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t sk = score_block(b);
            if (lane == 0 && (sk & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Partition blocks contiguously across 8 warps so output is ascending
    const int64_t per_w = (nb + 7) / 8;
    const int64_t b0 = (int64_t) warp * per_w;
    const int64_t b1 = (b0 + per_w < nb) ? (b0 + per_w) : nb;
    int w_gt = 0, w_eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) w_gt += w;
            else if (sk == thr) w_eq += w;
        }
    }
    if (lane == 0) s_warp[warp] = w_eq;
    __syncthreads();
    int eq_before = 0;
    for (int w = 0; w < warp; ++w) eq_before += s_warp[w];
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > w_eq) my_eq = w_eq;
    __syncthreads();
    if (lane == 0) s_warp[warp] = w_gt + my_eq;
    __syncthreads();
    int wpos = 0;
    for (int w = 0; w < warp; ++w) wpos += s_warp[w];
    int eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
            } else if (sk == thr && eq_left > 0) {
                const int tk = eq_left < w ? eq_left : w;
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
                eq_left -= tk;
            }
        }
    }
}

struct LsaDevBuf {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
LsaDevBuf g_lsa_buf[64];

void* lsa_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_lsa_buf[dev].bytes >= need && g_lsa_buf[dev].ptr) return g_lsa_buf[dev].ptr;
    if (g_lsa_buf[dev].ptr) {
        cudaFree(g_lsa_buf[dev].ptr);
        g_lsa_buf[dev].ptr = nullptr;
        g_lsa_buf[dev].bytes = 0;
    }
    if (cudaMalloc(&g_lsa_buf[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_lsa_buf[dev].ptr = nullptr;
        return nullptr;
    }
    g_lsa_buf[dev].bytes = need;
    return g_lsa_buf[dev].ptr;
}

}  // namespace

bool qsa_lsa_scan_enabled() {
    const char* v = std::getenv("STRATA_QSA_LSA_SCAN");
    if (v && v[0]) return lsa_env_truthy("STRATA_QSA_LSA_SCAN");
#if defined(__HIPCC__)
    if (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) return true;
#endif
    return lsa_env_truthy("STRATA_Q4_ARCH") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT");
}

bool qsa_lsa_exact_mode() {
    return lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
           lsa_env_truthy("STRATA_QSA_LSA_SCAN_EXACT");
}

int64_t qsa_lsa_min_blocks() {
    const char* v = std::getenv("STRATA_QSA_LSA_MIN_TOK");
#if defined(__HIPCC__)
    const int64_t dflt_tok = (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) ? 2048 : 65536;
#else
    const int64_t dflt_tok = 65536;
#endif
    int64_t min_tok = (v && v[0]) ? (int64_t) std::atoll(v) : dflt_tok;
    if (min_tok < 2048) min_tok = 2048;
    return (min_tok + R - 1) / R;
}

int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks) {
    if (max_blocks <= 0) return 1;
    int64_t need = (n_kv >> 2) + 1;
    if (need < 1) need = 1;
    if (need >= max_blocks) return max_blocks;
    if (need <= 256) return max_blocks < 256 ? max_blocks : 256;
    int64_t p = 256;
    while ((p << 1) <= need) p <<= 1;
    const int64_t step = p >> 3;   // 0.125 * 2^e -> 1.000, 1.125, 1.250, ..., 2.000 * 2^e
    int64_t bucket = ((need + step - 1) / step) * step;
    if (bucket > max_blocks) bucket = max_blocks;
    return bucket;
}

uint64_t qsa_lsa_scratch_bytes(int64_t nq) {
    if (nq <= 0) return 0;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    return al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t)) +
           al16((uint64_t) nq * sizeof(float)) +
           al16((uint64_t) nq * sizeof(int32_t)) +
           al16((uint64_t) nq * sizeof(int32_t));
}

bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch, uint64_t scratch_bytes,
                          int64_t pooled_prep_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score WMMA + 4-CTA/CU FP16 top-k (halves 257 GB -> 128 GB at 128K!).
    // Reuses caller's sel_scores buffer as uint16_t[nq, max_blocks] (half its FP32 size -> 0 extra VRAM!).
    if (!qsa_lsa_exact_mode() && sel_gfx12_device() && strata::core::r9700_pf_fast() &&
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", true) &&
        scratch != nullptr && scratch_bytes >= (uint64_t) nq * (uint64_t) ((reach + 7) & ~7) * sizeof(uint16_t)) {
        const int64_t sc_ld = (reach + 7) & ~7;
        static _Float16* s_h16_pf = nullptr;
        static int64_t s_h16_pf_cap = 0;
        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
        const int64_t need_f16 = conv_blocks * IDX_DIM;
        if (need_f16 > s_h16_pf_cap) {
            if (s_h16_pf) (void) cudaFree(s_h16_pf);
            s_h16_pf = nullptr; s_h16_pf_cap = 0;
            if (cudaMalloc((void**) &s_h16_pf, (size_t) need_f16 * sizeof(_Float16)) == cudaSuccess) s_h16_pf_cap = need_f16;
            else (void) cudaGetLastError();
        }
        if (s_h16_pf != nullptr) {
            cudaStream_t st = (cudaStream_t) stream;
            if (pooled_prep_blocks >= 0) {
                const int64_t nv8 = need_f16 / 8;
                pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, s_h16_pf, nv8);
            }
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
            block_scores_wmma_h16_r9700_kernel<<<grid, 256, 0, st>>>(s_h16_pf, q_idx, steps, nq, sc_ld, reach, h16_sc);
            block_topk_wide_h16_r9700_kernel<<<(unsigned) nq, 256, 0, st>>>(h16_sc, steps, sc_ld, cap, ids);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_select_h16_r9700: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
#endif
    const uint64_t need = qsa_lsa_scratch_bytes(nq);
    uint8_t* base = nullptr;
    if (scratch && scratch_bytes >= need) {
        base = static_cast<uint8_t*>(scratch);
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        base = static_cast<uint8_t*>(lsa_get_scratch(dev, need));
        if (!base) return false;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    uint64_t* d_shortlist = reinterpret_cast<uint64_t*>(base);
    base += al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t));
    float* d_theta = reinterpret_cast<float*>(base);
    base += al16((uint64_t) nq * sizeof(float));
    int32_t* d_cnt = reinterpret_cast<int32_t*>(base);
    base += al16((uint64_t) nq * sizeof(int32_t));
    int32_t* d_fail = reinterpret_cast<int32_t*>(base);

    cudaStream_t st = (cudaStream_t) stream;
    const bool exact = qsa_lsa_exact_mode();
    const int target_cands = exact ? 1024 : 896;

    // Pass 1: Floyd-Rivest stride-24 register/SMEM threshold estimation (0 HBM score writes!)
    k_qsa_sample_threshold<<<(unsigned) nq, 256, 0, st>>>(
        pooled, q_idx, steps, max_blocks, target_cands, d_theta, d_cnt, d_fail);

    // Pass 2: Tiled scan filtering score >= theta_i - 1e-4 in registers -> global shortlist
    bool use_tc = false;
#if !defined(__HIPCC__)
    if (!exact && nq >= 8 && std::getenv("STRATA_QSA_WARP") == nullptr) {
        static int sm80_ok[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (sm80_ok[dev] == 0) {
                int maj = 0;
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                sm80_ok[dev] = (maj >= 8) ? 1 : 2;
            }
            use_tc = (sm80_ok[dev] == 1);
        }
    }
#endif
    bool hip_wmma_used = false;
#if defined(__HIPCC__)
    if (!exact && nq >= 8 && sel_gfx12_device() && strata::core::r9700_pf_fast()) {
        static _Float16* s_lsa_pf16 = nullptr;
        static int64_t s_lsa_pf16_cap = 0;
        const int64_t need_f16 = reach * IDX_DIM;
        if (need_f16 > s_lsa_pf16_cap) {
            if (s_lsa_pf16) (void) cudaFree(s_lsa_pf16);
            s_lsa_pf16 = nullptr; s_lsa_pf16_cap = 0;
            if (cudaMalloc((void**) &s_lsa_pf16, (size_t) need_f16 * sizeof(_Float16)) == cudaSuccess) s_lsa_pf16_cap = need_f16;
            else (void) cudaGetLastError();
        }
        if (s_lsa_pf16 != nullptr) {
            const int64_t nv8 = need_f16 / 8;
            pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, s_lsa_pf16, nv8);
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            k_qsa_wmma_shortlist_r9700<<<grid, 256, 0, st>>>(
                s_lsa_pf16, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
            hip_wmma_used = true;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (use_tc) {
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT),
                        (unsigned) ((reach + TC2_ITER * TC_NB - 1) / (TC2_ITER * TC_NB)));
        k_qsa_tc_shortlist<<<grid, 128, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    } else
#endif
    if (!hip_wmma_used) {
        const dim3 grid((unsigned) ((reach + 255) / 256), (unsigned) nq);
        k_qsa_fp32_shortlist<<<grid, 256, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    }

    // Pass 3: 4-pass 8-bit radix cutoff on packed (ordered_fp32(score) << 32) | (~block_id)
    if (exact || hip_wmma_used) {
        k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    } else {
        k_qsa_radix64_expand<false><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }

    // Automatic on-GPU fallback for any query that overflowed/underflowed shortlist (0 D2H sync!)
    k_qsa_lsa_fallback<<<(unsigned) nq, 256, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// =================================================================================================
// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering
// =================================================================================================
namespace {

std::atomic<int> g_ward_lsa_override{-1};   // -1 = env, 0 = off, 1 = on (--qsa-lsa)

__device__ __forceinline__ uint16_t ward_f32_to_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t) ((bits + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float ward_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t) h) << 16);
}

// Parallel Mutual-Nearest-Neighbor Ward Clustering of one 512-token window (128 4-token blocks -> 64 BF16 centroids,
// max 8 blocks/centroid). Window 0 pins the first 4 sink blocks (0..3) as exact unmerged singletons.
// Grid: (n_windows), Block: 128 threads (1 thread per initial block).
__global__ void __launch_bounds__(128)
k_qsa_ward_cluster_window(const float* __restrict__ ix_pooled, int win0, int n_wins,
                          const int32_t* __restrict__ d_step_opt, QsaWardState st) {
    const int win = win0 + (int) blockIdx.x;
    if (win < 0 || win >= st.max_wins) return;
    if (d_step_opt != nullptr) {
        const int n_bid = d_step_opt[kStepNBid];
        const int want_wins = (n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                  ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                  : 0;
        if (win >= want_wins) return;
    }
    if (win < *st.clustered_wins) return;

    // 32 KiB BF16 keys + 4 KiB members + ~2 KiB metadata = ~38.5 KiB static SMEM (<= 48 KiB on all SMs)
    __shared__ uint16_t s_key[kWardWinBlocks][IDX_DIM];
    __shared__ float s_norm2[kWardWinBlocks];
    __shared__ int32_t s_mem[kWardWinBlocks][kWardMaxMembers];
    __shared__ uint8_t s_cnt[kWardWinBlocks];
    __shared__ uint8_t s_alive[kWardWinBlocks];
    __shared__ uint8_t s_pin[kWardWinBlocks];
    __shared__ int16_t s_nn[kWardWinBlocks];
    __shared__ float s_nn_cost[kWardWinBlocks];
    __shared__ uint8_t s_merge[kWardWinBlocks];
    __shared__ int s_out_idx[kWardWinBlocks];
    __shared__ int s_active;

    const int i = threadIdx.x;   // 0..127
    const int b_base = win * kWardWinBlocks;

    // Load 128 block keys into BF16 SMEM and compute L2 norm^2
    const float* src = ix_pooled + (size_t) (b_base + i) * IDX_DIM;
    float n2 = 0.0f;
    for (int d = 0; d < IDX_DIM; ++d) {
        const uint16_t h = ward_f32_to_bf16(src[d]);
        s_key[i][d] = h;
        const float v = ward_bf16_to_f32(h);
        n2 = fmaf(v, v, n2);
    }
    s_norm2[i] = n2;
    s_mem[i][0] = b_base + i;
    for (int m = 1; m < kWardMaxMembers; ++m) s_mem[i][m] = -1;
    s_cnt[i] = 1;
    s_alive[i] = 1;
    s_pin[i] = (win == 0 && i < kWardSinkBlocks) ? 1 : 0;
    if (i == 0) s_active = kWardWinBlocks;
    __syncthreads();

    // Parallel Mutual-NN Ward Clustering rounds until exactly 64 centroids remain
    for (int iter = 0; iter < kWardWinBlocks && s_active > kWardCentroids; ++iter) {
        int best_j = -1;
        float best_cost = FLT_MAX;
        if (s_alive[i] && !s_pin[i] && s_cnt[i] < kWardMaxMembers) {
            const float ni = (float) s_cnt[i];
            const float n2i = s_norm2[i];
            for (int j = 0; j < kWardWinBlocks; ++j) {
                if (j == i || !s_alive[j] || s_pin[j]) continue;
                const int sum_n = (int) s_cnt[i] + (int) s_cnt[j];
                if (sum_n > kWardMaxMembers) continue;
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < IDX_DIM; ++d) {
                    dot = fmaf(ward_bf16_to_f32(s_key[i][d]), ward_bf16_to_f32(s_key[j][d]), dot);
                }
                const float dist2 = fmaxf(0.0f, n2i + s_norm2[j] - 2.0f * dot);
                const float cost = (ni * (float) s_cnt[j] / (float) sum_n) * dist2;
                if (cost < best_cost || (cost == best_cost && (best_j < 0 || j < best_j))) {
                    best_cost = cost;
                    best_j = j;
                }
            }
        }
        s_nn[i] = (int16_t) best_j;
        s_nn_cost[i] = best_cost;
        s_merge[i] = 0;
        __syncthreads();

        if (i == 0) {
            const int need = s_active - kWardCentroids;
            int* cand = s_out_idx;
            int nc = 0;
            for (int a = 0; a < kWardWinBlocks; ++a) {
                const int b = (int) s_nn[a];
                if (b > a && s_alive[a] && s_alive[b] && (int) s_nn[b] == a) {
                    cand[nc++] = a;
                }
            }
            if (nc == 0) {
                // Fallback when no mutual-NN pair remains: pick the single lowest-cost valid pair
                int ga = -1;
                float gc = FLT_MAX;
                for (int a = 0; a < kWardWinBlocks; ++a) {
                    if (s_alive[a] && s_nn[a] >= 0 && s_nn_cost[a] < gc) {
                        gc = s_nn_cost[a];
                        ga = a;
                    }
                }
                if (ga >= 0) {
                    s_merge[ga] = 1;
                    s_active -= 1;
                } else {
                    s_active = kWardCentroids;   // no valid merge left (capacity cap)
                }
            } else if (nc <= need) {
                for (int k = 0; k < nc; ++k) s_merge[cand[k]] = 1;
                s_active -= nc;
            } else {
                // Select the `need` lowest-cost mutual-NN pairs (nc <= 64, simple partial selection)
                for (int k = 0; k < need; ++k) {
                    int bi = k;
                    for (int m = k + 1; m < nc; ++m) {
                        if (s_nn_cost[cand[m]] < s_nn_cost[cand[bi]]) bi = m;
                    }
                    const int tmp = cand[k]; cand[k] = cand[bi]; cand[bi] = tmp;
                    s_merge[cand[k]] = 1;
                }
                s_active -= need;
            }
        }
        __syncthreads();

        // Execute selected mutual-NN merges in parallel (pairs are strictly disjoint!)
        if (s_merge[i]) {
            const int j = (int) s_nn[i];
            const int ni = (int) s_cnt[i];
            const int nj = (int) s_cnt[j];
            const int nt = ni + nj;
            const float wi = (float) ni / (float) nt;
            const float wj = (float) nj / (float) nt;
            float new_n2 = 0.0f;
            for (int d = 0; d < IDX_DIM; ++d) {
                const float v = wi * ward_bf16_to_f32(s_key[i][d]) + wj * ward_bf16_to_f32(s_key[j][d]);
                const uint16_t h = ward_f32_to_bf16(v);
                s_key[i][d] = h;
                const float vh = ward_bf16_to_f32(h);
                new_n2 = fmaf(vh, vh, new_n2);
            }
            s_norm2[i] = new_n2;
            for (int m = 0; m < nj && (ni + m) < kWardMaxMembers; ++m) {
                s_mem[i][ni + m] = s_mem[j][m];
            }
            s_cnt[i] = (uint8_t) nt;
            s_alive[j] = 0;
        }
        __syncthreads();
    }

    // Compact remaining <= 64 alive centroids to global Ward state
    if (i == 0) {
        int out_c = 0;
        for (int a = 0; a < kWardWinBlocks; ++a) {
            if (s_alive[a] && out_c < kWardCentroids) s_out_idx[a] = out_c++;
            else s_out_idx[a] = -1;
        }
    }
    __syncthreads();

    const int oc = s_out_idx[i];
    if (oc >= 0) {
        const size_t gid = (size_t) win * kWardCentroids + (size_t) oc;
        uint16_t* dst_k = st.centroids + gid * IDX_DIM;
        for (int d = 0; d < IDX_DIM; ++d) dst_k[d] = s_key[i][d];
        int32_t* dst_m = st.members + gid * kWardMaxMembers;
        for (int m = 0; m < kWardMaxMembers; ++m) dst_m[m] = s_mem[i][m];
        st.member_cnt[gid] = s_cnt[i];
    }
    __syncthreads();
    if (i == 0) atomicMax(st.clustered_wins, win + 1);
}

#if !defined(__HIPCC__)
// BF16 Tensor Core scorer for Ward centroids (sm_80+): reads BF16 ward.centroids directly as uint2 (2x smaller loads,
// 2x fewer items = 4x less HBM read traffic than base_tc, 0 key conversion, m16n8k16 BF16 MMA at 2x peak TC throughput!).
__global__ void __launch_bounds__(128, 3)
k_qsa_ward_score_tc(QsaWardState ward, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                    int64_t nq, int64_t item_stride, float* __restrict__ item_scores) {
#if !STRATA_SEL_SM80
    (void) ward; (void) q_idx; (void) steps; (void) nq; (void) item_stride; (void) item_scores;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;

    const int cw_all = *ward.clustered_wins;
    int my_ncent = 0;
    if (q0 + lane < nq) {
        const int32_t* st = steps + (q0 + lane) * kStepCount;
        if (st[kStepNKv] > st[kStepWidth]) {
            const int n_bid = st[kStepNBid];
            const int cw_q = (n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                 ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                 : 0;
            const int cw = cw_all < cw_q ? cw_all : cw_q;
            my_ncent = cw * kWardCentroids;
        }
    }
    int hi_ncent = my_ncent;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_ncent = max(hi_ncent, __shfl_xor_sync(0xffffffffu, hi_ncent, o));
    if (b_first >= hi_ncent || b_first >= item_stride) return;
    const int64_t c_lim = (int64_t) hi_ncent < item_stride ? (int64_t) hi_ncent : item_stride;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<true>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<true>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<true>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<true>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t c0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (c0 >= c_lim) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            uint2 raw = make_uint2(0u, 0u);
            if (c0 + r < c_lim) {
                raw = reinterpret_cast<const uint2*>(ward.centroids + (c0 + r) * IDX_DIM)[c];
            }
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = raw;
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int swz = gid << 2;
            const int k0_i = (8 * s + tig) ^ swz;
            const int k1_i = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[k0_i], k1 = kr[k1_i];
                mma_f16_k16<true>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<true>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&U.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nc_r = __shfl_sync(0xffffffffu, my_ncent, r);
            const int64_t qi = q0 + r, cid = c0 + c;
            if (qi >= nq || cid >= nc_r || cid >= item_stride) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            item_scores[qi * item_stride + cid] = score;
        }
    }
#endif
}
#endif

// Score exact recent tail blocks (cw*128 .. n_bid) per query (<= 256 blocks -> <10 us, 1 CTA per query)
__global__ void __launch_bounds__(256)
k_qsa_ward_score_tail(QsaWardState ward, const float* __restrict__ ix_pooled, const float* __restrict__ dead,
                      const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                      int64_t max_blocks, int64_t item_stride, float* __restrict__ item_scores) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_exact = (n_bid + 1) - b_exact0;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    for (int64_t j = warp; j < n_exact; j += 8) {
        const int64_t idx = n_cent + j;
        const int64_t b = b_exact0 + j;
        if (idx >= item_stride || b >= max_blocks) break;
        const float* key = (b == n_bid) ? dead : (ix_pooled + b * IDX_DIM);
        const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0) {
            if (b == n_bid && (n_kv % R) != 0) score += 1e9f;
            item_scores[qi * item_stride + idx] = score;
        }
    }
}

// Generic warp fallback scorer (HIP / pre-sm80 / small nq < 8): scores centroids + exact recent tail
__global__ void __launch_bounds__(256)
k_qsa_ward_score_items(QsaWardState ward, const float* __restrict__ ix_pooled, const float* __restrict__ dead,
                       const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                       int64_t nq, int64_t max_blocks, int64_t item_stride,
                       float* __restrict__ item_scores) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_exact = (n_bid + 1) - b_exact0;
    const int64_t n_items = n_cent + n_exact;

    const int64_t idx = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_items || idx >= item_stride) return;
    const int lane = threadIdx.x & 31;

    float k4v[4];
    bool is_tail_boost = false;
    if (idx < n_cent) {
        const uint16_t* ck = ward.centroids + idx * IDX_DIM + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) k4v[j] = ward_bf16_to_f32(ck[j]);
    } else {
        const int64_t b = b_exact0 + (idx - n_cent);
        if (b >= max_blocks) return;
        const float* key = (b == n_bid) ? dead : (ix_pooled + b * IDX_DIM);
        const float4 kv = *reinterpret_cast<const float4*>(key + lane * 4);
        k4v[0] = kv.x; k4v[1] = kv.y; k4v[2] = kv.z; k4v[3] = kv.w;
        is_tail_boost = (b == n_bid && (n_kv % R) != 0);
    }

    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
        float d = k4v[0] * q4.x + k4v[1] * q4.y + k4v[2] * q4.z + k4v[3] * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (d > 0.0f) score += d;
    }
    if (lane == 0) {
        if (is_tail_boost) score += 1e9f;
        item_scores[qi * item_stride + idx] = score;
    }
}

constexpr int kWardTkT = 512;
constexpr int kWardTkWarps = kWardTkT / 32;
constexpr int kWardTkBins = 4096;
constexpr int kWardTkMaxCand = 2048;
constexpr int kWardTkMaxWin = 1024;

union WardTkSmem {
    int hist[kWardTkBins];
    struct {
        uint32_t ckey[kWardTkMaxCand];
        int32_t  cidx[kWardTkMaxCand];
    } c;
};

__device__ __forceinline__ int ward_block_scan_512(int val, int* s_warp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w = 0; w < kWardTkWarps; ++w) {
        if (w < warp) prev += s_warp[w];
    }
    __syncthreads();
    return prev + x - val;
}

// 2-pass 512-thread 12-bit + SMEM candidate radix select over Ward centroids + exact tail blocks, expanding winners.
// Zero item_weights HBM buffer (reads 1-byte member_cnt directly from L2). Grid: (nq), Block: 512.
__global__ void __launch_bounds__(kWardTkT, 2)
k_qsa_ward_topk_expand(QsaWardState ward, const float* __restrict__ item_scores,
                       const int32_t* __restrict__ steps,
                       int64_t item_stride, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) WardTkSmem U;
    __shared__ int32_t s_win_idx[kWardTkMaxWin];
    __shared__ int32_t s_win_tk[kWardTkMaxWin];
    __shared__ int s_h2[256];
    __shared__ int s_wscan[kWardTkWarps];
    __shared__ int s_d0, s_above0, s_eq0, s_n_win, s_n_cand, s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int width = (int) st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kWardTkT) out[j] = (int32_t) j;
        return;
    }

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_items_raw = n_cent + ((n_bid + 1) - b_exact0);
    const int64_t n_items = n_items_raw < item_stride ? n_items_raw : item_stride;
    const int w_tail = (int) (n_kv - n_bid * R);

    auto item_weight = [&](int64_t idx) -> int {
        if (idx < n_cent) return (int) ward.member_cnt[idx] * R;
        const int64_t b = b_exact0 + (idx - n_cent);
        return b < n_bid ? R : w_tail;
    };

    const float* sc = item_scores + qi * item_stride;

    // Pass 0: 12-bit 4096-bin coalesced histogram (1 global read of item_scores)
#pragma unroll
    for (int i = t; i < kWardTkBins; i += kWardTkT) U.hist[i] = 0;
    __syncthreads();
    for (int64_t i = t; i < n_items; i += kWardTkT) {
        const int w = item_weight(i);
        if (w > 0) atomicAdd(&U.hist[order_key(sc[i]) >> 20], w);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (kWardTkBins - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < kWardTkWarps; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == kWardTkT - 1)) {
        int cum = before_t, found = base_desc - 7, found_before = cum, found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin; found_before = cum; found_cnt = cnt; break;
            }
            cum += cnt;
        }
        s_d0 = found; s_above0 = found_before; s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    // Pass 1: Compact hi > d0 winners and hi == d0 border candidates into SMEM (2nd and FINAL global read!)
    if (eq0 <= kWardTkMaxCand * R) {
        if (t == 0) { s_n_win = 0; s_n_cand = 0; }
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_win, 1);
                if (p < kWardTkMaxWin) { s_win_idx[p] = (int32_t) i; s_win_tk[p] = w; }
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < kWardTkMaxCand) { U.c.ckey[p] = k; U.c.cidx[p] = (int32_t) i; }
            }
        }
        __syncthreads();
        const int n_cand = s_n_cand;
        if (n_cand <= kWardTkMaxCand && s_n_win <= kWardTkMaxWin) {
            uint32_t prefix = d0 << 20;
            int above = above0;
            const int shifts[3] = {12, 4, 0};
            const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
            const uint32_t hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = shifts[pass];
                const uint32_t mk = masks[pass];
                const uint32_t hmk = hmasks[pass];
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += kWardTkT) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], item_weight(U.c.cidx[i]));
                }
                __syncthreads();
                if (t == 0) {
                    int cum = above, d = (int) mk;
                    for (; d > 0; --d) {
                        if (cum + s_h2[d] >= width) break;
                        cum += s_h2[d];
                    }
                    s_digit = d; s_above = cum;
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
                __syncthreads();
            }
            const uint32_t thr = prefix;
            int eq_budget = width - above;
            for (int i = t; i < n_cand; i += kWardTkT) {
                if (U.c.ckey[i] > thr) {
                    const int p = atomicAdd(&s_n_win, 1);
                    if (p < kWardTkMaxWin) {
                        s_win_idx[p] = U.c.cidx[i];
                        s_win_tk[p] = item_weight(U.c.cidx[i]);
                    }
                }
            }
            __syncthreads();
            if (t == 0 && eq_budget > 0) {
                for (int i = 0; i < n_cand && eq_budget > 0; ++i) {
                    if (U.c.ckey[i] == thr) {
                        const int32_t idx = U.c.cidx[i];
                        const int w = item_weight(idx);
                        const int tk = eq_budget < w ? eq_budget : w;
                        const int p = s_n_win;
                        if (p < kWardTkMaxWin) { s_win_idx[p] = idx; s_win_tk[p] = tk; s_n_win = p + 1; }
                        eq_budget -= tk;
                    }
                }
            }
            __syncthreads();
            const int n_win = s_n_win < kWardTkMaxWin ? s_n_win : kWardTkMaxWin;
            const int per = (n_win + kWardTkT - 1) / kWardTkT;
            const int i0 = t * per;
            const int i1 = i0 + per < n_win ? i0 + per : n_win;
            int my_sel = 0;
            for (int i = i0; i < i1; ++i) my_sel += s_win_tk[i];
            int wpos = ward_block_scan_512(my_sel, s_wscan);
            for (int i = i0; i < i1; ++i) {
                const int64_t idx = (int64_t) s_win_idx[i];
                const int take = s_win_tk[i];
                if (idx < n_cent) {
                    const int mc = (int) ward.member_cnt[idx];
                    const int32_t* mem = ward.members + idx * kWardMaxMembers;
                    int rem = take;
                    for (int m = 0; m < mc && rem > 0; ++m) {
                        const int64_t b = mem[m];
                        if (b < 0) continue;
                        const int cw_b = (b < n_bid) ? R : w_tail;
                        const int tk = rem < cw_b ? rem : cw_b;
                        for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                        rem -= tk;
                    }
                } else {
                    const int64_t b = b_exact0 + (idx - n_cent);
                    for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                }
            }
            return;
        }
    }

    // Exact global fallback for degenerate distributions (many identical scores in d0)
    uint32_t prefix = d0 << 20;
    int above = above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d; s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t per = (n_items + kWardTkT - 1) / kWardTkT;
    const int64_t i0 = (int64_t) t * per;
    const int64_t i1 = (i0 + per < n_items) ? (i0 + per) : n_items;
    int gt = 0, eq = 0;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    const int eq_before = ward_block_scan_512(eq, s_wscan);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int my_sel = gt + my_eq;
    int wpos = ward_block_scan_512(my_sel, s_wscan);
    int eq_left = my_eq;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        int take = 0;
        if (k > thr) take = w;
        else if (k == thr && eq_left > 0) {
            take = eq_left < w ? eq_left : w;
            eq_left -= take;
        }
        if (take <= 0) continue;
        if (i < n_cent) {
            const int mc = (int) ward.member_cnt[i];
            const int32_t* mem = ward.members + i * kWardMaxMembers;
            int rem = take;
            for (int m = 0; m < mc && rem > 0; ++m) {
                const int64_t b = mem[m];
                if (b < 0) continue;
                const int cw_b = (b < n_bid) ? R : w_tail;
                const int tk = rem < cw_b ? rem : cw_b;
                for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                rem -= tk;
            }
        } else {
            const int64_t b = b_exact0 + (i - n_cent);
            for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

struct WardScratchDev {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
WardScratchDev g_ward_sc[64];

void* ward_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_ward_sc[dev].bytes >= need && g_ward_sc[dev].ptr) return g_ward_sc[dev].ptr;
    if (g_ward_sc[dev].ptr) {
        cudaFree(g_ward_sc[dev].ptr);
        g_ward_sc[dev].ptr = nullptr;
        g_ward_sc[dev].bytes = 0;
    }
    if (cudaMalloc(&g_ward_sc[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_ward_sc[dev].ptr = nullptr;
        return nullptr;
    }
    g_ward_sc[dev].bytes = need;
    return g_ward_sc[dev].ptr;
}

}  // namespace

void qsa_ward_lsa_set(bool on) { g_ward_lsa_override.store(on ? 1 : 0, std::memory_order_release); }

bool qsa_ward_lsa_enabled() {
    // Strictly opt-in ONLY (default OFF even under STRATA_Q4_ARCH=1; disabled in EXACT mode)
    if (lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
        lsa_env_truthy("STRATA_QSA_WARD_LSA_EXACT")) {
        return false;
    }
    const int ov = g_ward_lsa_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return lsa_env_truthy("STRATA_QSA_WARD_LSA");
}

uint64_t qsa_ward_state_bytes(int max_ctx) {
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    if (max_wins <= 0) return 64;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    return al16(n_cent * IDX_DIM * sizeof(uint16_t)) +
           al16(n_cent * kWardMaxMembers * sizeof(int32_t)) +
           al16(n_cent * sizeof(uint8_t)) + 16ull;
}

bool qsa_ward_state_assign(int max_ctx, void* base, QsaWardState& out) {
    out = QsaWardState{};
    if (!base) return false;
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    out.max_wins = max_wins;
    if (max_wins <= 0) {
        out.clustered_wins = reinterpret_cast<int32_t*>(base);
        return true;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    uint8_t* p = static_cast<uint8_t*>(base);
    out.centroids = reinterpret_cast<uint16_t*>(p); p += al16(n_cent * IDX_DIM * sizeof(uint16_t));
    out.members = reinterpret_cast<int32_t*>(p);    p += al16(n_cent * kWardMaxMembers * sizeof(int32_t));
    out.member_cnt = p;                              p += al16(n_cent * sizeof(uint8_t));
    out.clustered_wins = reinterpret_cast<int32_t*>(p);
    return true;
}

void qsa_ward_state_reset(const QsaWardState& st, void* stream) {
    if (st.clustered_wins) cudaMemsetAsync(st.clustered_wins, 0, sizeof(int32_t), (cudaStream_t) stream);
}

void qsa_ward_cluster_range(const float* ix_pooled, int n_blocks_completed, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    const int want_wins = (n_blocks_completed >= kWardWinBlocks + kWardExactTailBlocks)
                              ? ((n_blocks_completed - kWardExactTailBlocks) / kWardWinBlocks)
                              : 0;
    const int lim = want_wins < st.max_wins ? want_wins : st.max_wins;
    if (lim <= 0) return;
    // Launch across [0..lim-1]; already-clustered windows return on thread 0 in <100 ns (zero D2H sync)
    k_qsa_ward_cluster_window<<<(unsigned) lim, 128, 0, (cudaStream_t) stream>>>(ix_pooled, 0, lim, nullptr, st);
}

void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !d_step || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    // Check latest possible window inside graph without host sync; returns immediately if already clustered
    k_qsa_ward_cluster_window<<<(unsigned) st.max_wins, 128, 0, (cudaStream_t) stream>>>(
        ix_pooled, 0, st.max_wins, d_step, st);
}

bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!ward.centroids || !ward.clustered_wins || ward.max_wins <= 0 ||
        s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !ix_pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach < kWardWinBlocks + kWardExactTailBlocks) return false;
    // Upper bound on items per query: est_wins * 64 + exact tail (approx reach/2 + 256)
    const int64_t est_wins = (reach - kWardExactTailBlocks) / kWardWinBlocks;
    const int64_t max_cent = est_wins * kWardCentroids;
    const int64_t item_stride = max_cent + (reach - est_wins * kWardWinBlocks) + 16;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t sc_bytes = al16((uint64_t) nq * (uint64_t) item_stride * sizeof(float));
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    float* d_sc = static_cast<float*>(ward_get_scratch(dev, sc_bytes));
    if (!d_sc) return false;
    cudaStream_t st = (cudaStream_t) stream;

    bool use_tc = false;
#if !defined(__HIPCC__)
    if (nq >= 8 && max_cent > 0 && std::getenv("STRATA_QSA_WARP") == nullptr) {
        static int sm80_ok[64] = {};
        if (dev >= 0 && dev < 64) {
            if (sm80_ok[dev] == 0) {
                int maj = 0;
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                sm80_ok[dev] = (maj >= 8) ? 1 : 2;
            }
            use_tc = (sm80_ok[dev] == 1);
        }
    }
#endif
#if !defined(__HIPCC__)
    if (use_tc) {
        const dim3 gtc((unsigned) ((nq + TCF_QT - 1) / TCF_QT),
                       (unsigned) ((max_cent + TCF_ITER * TCF_NB - 1) / (TCF_ITER * TCF_NB)));
        k_qsa_ward_score_tc<<<gtc, 128, 0, st>>>(ward, q_idx, steps, nq, item_stride, d_sc);
        k_qsa_ward_score_tail<<<(unsigned) nq, 256, 0, st>>>(
            ward, ix_pooled, dead, q_idx, steps, max_blocks, item_stride, d_sc);
    } else
#endif
    {
        const dim3 gscore((unsigned) ((item_stride + 7) / 8), (unsigned) nq);
        k_qsa_ward_score_items<<<gscore, 256, 0, st>>>(
            ward, ix_pooled, dead, q_idx, steps, nq, max_blocks, item_stride, d_sc);
    }
    k_qsa_ward_topk_expand<<<(unsigned) nq, kWardTkT, 0, st>>>(
        ward, d_sc, steps, item_stride, cap, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_ward_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

#ifdef STRATA_Q4_OPT
// =================================================================================================
// STRATA_QSA_TOPK_GVR=1: Temporal Exact Top-K ("Guess-Verify-Refine") + Shared-Prefix Dedup Fusion
//   - Verify causality: DEFER_UNCOMM never reads uncommitted FP8 idx_pooled; force-selects trailing
//                     uncommitted pages [pos0/4 .. n_bid] with exact per-token causal mask.
//   - Deterministic tie-break: 64-bit keys (order_key(score) << 32) | ~block_idx guarantee
//                     0-diff vs exact full-sort regardless of multi-CTA atomicAdd arrival order,
//                     with bit-identical qsa_dot4_fma contraction across guess/scan/fallback.
//   - CoW split-boundary safety: Shared-prefix dedup strictly scans [0, meta->pgrp_shared_blocks[g]),
//                     excluding partial CoW split boundary pages; private suffix scans [b_start..n_bid].
// =================================================================================================
namespace {

__device__ __forceinline__ void gvr_bitonic_sort_u32(uint32_t* s, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const uint32_t a = s[i];
                    const uint32_t b = s[ixj];
                    if ((a > b) == asc) {
                        s[i] = b;
                        s[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void gvr_radix_select64(const uint64_t* __restrict__ s_k64, int n, int64_t n_bid,
                                                   int wtail, int width, int* hist,
                                                   int* s_meta, int t, int nt,
                                                   uint64_t& out_thr64, int& out_above) {
    volatile int* vs_meta = s_meta;
    uint64_t prefix = 0ull;
    int above = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        const uint64_t hi_mask = (shift == 56) ? 0ull : (~0ull << (shift + 8));
        for (int i = t; i < n; i += nt) {
            const uint64_t k = s_k64[i];
            if ((k & hi_mask) == (prefix & hi_mask)) {
                const uint32_t b = ~(uint32_t)(k & 0xffffffffu);
                const int w = ((int64_t) b == n_bid) ? wtail : R;
                atomicAdd(&hist[(int)((k >> shift) & 255ull)], w);
            }
        }
        __syncthreads();
        if (t == 0) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            vs_meta[0] = d;
            vs_meta[1] = cum;
        }
        __syncthreads();
        const uint32_t d_all = static_cast<uint32_t>(vs_meta[0]);
        above = vs_meta[1];
        prefix |= static_cast<uint64_t>(d_all) << shift;
        __syncthreads();
    }
    out_thr64 = prefix;
    out_above = above;
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM, bool IS_META>
__global__ void __launch_bounds__(256, 2) gvr_guess_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ pooled_arg, const int32_t* __restrict__ pt_arg, const float* __restrict__ dead_arg,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    const int32_t* __restrict__ prev_blocks, int prev_stride, GvrHeader* __restrict__ hdr) {
    const int qi = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    if (qi == 0 && t == 0) hdr->fallback[kGvrMaxQ] = 0;
    if (IS_META && qi >= meta->active_S) return;
    if (qi >= kGvrMaxQ) return;
    if (t == 0) {
        hdr->cand_count[qi] = 0;
        hdr->fallback[qi] = 0;
        hdr->t_guess[qi] = 0ull;
    }
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width || width <= 0 || n_bid <= 0) return;

    const int slot = IS_META ? meta->row_slot[qi] : 0;
    const float* pooled = pooled_arg;
    const int32_t* pt = pt_arg;
    const float* dead = dead_arg;
    if constexpr (IS_META) {
        const SlotQsaPtrs& sq = slot_qsa[slot];
        pooled = sq.idx_pooled;
        pt = sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr;
        dead = sq.idx_dead;
    }
    const int64_t b_comm = DEFER_UNCOMM
        ? (IS_META ? ((int64_t) steps[(size_t) meta->row_run_head[qi] * kStepCount + kStepPos] / R)
                   : ((int64_t) steps[kStepPos] / R))
        : n_bid;
    const int64_t valid_nbid = n_bid < max_blocks ? n_bid : (max_blocks - 1);
    const int wtail = (n_bid < max_blocks) ? (int) (n_kv - n_bid * R) : 0;
    const int k_need = (int) ((width - wtail + R - 1) / R);
    if (k_need <= 0 || k_need > kGvrGuessK) {
        if (t == 0) {
            hdr->fallback[qi] = 1;
            hdr->t_guess[qi] = ~0ull;
        }
        return;
    }

    __shared__ __align__(16) float s_q[IDX_HEADS * IDX_DIM];
    __shared__ uint32_t s_b[1024];
    __shared__ uint32_t s_u[kGvrGuessK + 2];
    __shared__ uint64_t s_k64[kGvrGuessK + 2];
    __shared__ int hist[256];
    __shared__ int s_meta[4];

    const float* qsrc = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 256) s_q[i] = qsrc[i];

    const int32_t* psrc = nullptr;
    if (prev_blocks != nullptr) {
        psrc = IS_META ? (prev_blocks + (size_t) slot * kGvrGuessK)
                       : (prev_blocks + (size_t) qi * prev_stride);
    }
    for (int i = t; i < 1024; i += 256) {
        uint32_t v = 0xFFFFFFFFu;
        if (i < kGvrGuessK && psrc != nullptr) {
            const int32_t cand = psrc[i];
            if (cand >= 0 && (int64_t) cand < valid_nbid) v = (uint32_t) cand;
        }
        s_b[i] = v;
    }
    __syncthreads();

    gvr_bitonic_sort_u32(s_b, 1024, t, 256);

    if (t == 0) s_meta[0] = 0;
    __syncthreads();
    for (int i = t; i < kGvrGuessK; i += 256) {
        const uint32_t v = s_b[i];
        if (v != 0xFFFFFFFFu && (i == 0 || v != s_b[i - 1])) {
            const int idx = atomicAdd(&s_meta[0], 1);
            if (idx < kGvrGuessK) s_u[idx] = v;
        }
    }
    __syncthreads();
    int n_uniq = s_meta[0];
    if (n_uniq < k_need) {
        // Cold start or post-reset stale prev_blocks: seed k_need guaranteed-distinct valid blocks
        // (attention sinks 0..3 + most recent k_need - 4 blocks), ensuring exact lower bound >= width.
        if (k_need >= 8 && valid_nbid >= k_need) {
            const uint32_t rec0 = (uint32_t) (valid_nbid - (k_need - 4));
            for (int i = t; i < k_need; i += 256)
                s_u[i] = (i < 4) ? (uint32_t) i : (rec0 + (uint32_t) (i - 4));
        } else {
            const int lim = k_need < (int) valid_nbid ? k_need : (int) valid_nbid;
            for (int i = t; i < lim; i += 256) s_u[i] = (uint32_t) i;
        }
        n_uniq = k_need < (int) valid_nbid ? k_need : (int) valid_nbid;
        __syncthreads();
    }
    int n_tot = n_uniq;
    if (wtail > 0) {
        if (t == 0) s_u[n_uniq] = (uint32_t) n_bid;
        n_tot = n_uniq + 1;
        __syncthreads();
    }

    const int warp = t >> 5;
    const int lane = t & 31;
    for (int i = warp; i < n_tot; i += 8) {
        const int64_t b = (int64_t) s_u[i];
        const bool uncomm = DEFER_UNCOMM && (b >= b_comm);
        const bool use_dead = (b == n_bid) || uncomm;
        const float4 k4 = use_dead
            ? *reinterpret_cast<const float4*>(dead + lane * 4)
            : (PAGED ? load_pooled_f4_paged<FP16, FP8>(pooled, pt, b, lane)
                     : load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane));
        float score = qsa_warp_score_qptr(k4, s_q + lane * 4);
        if (lane == 0) {
            if ((b == n_bid && wtail != 0) || (uncomm && b < n_bid)) score += 1e9f;
            s_k64[i] = gvr_key64(score, (uint32_t) b);
        }
    }
    __syncthreads();

    uint64_t thr64 = 0ull;
    int above = 0;
    gvr_radix_select64(s_k64, n_tot, n_bid, wtail, (int) width, hist, s_meta, t, 256, thr64, above);
    if (t == 0) hdr->t_guess[qi] = thr64;
}

template <bool FP16, bool FP8>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) gvr_scan_shared_prefix_meta_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    GvrHeader* __restrict__ hdr, uint64_t* __restrict__ cand_k64) {
    const int g = (int) blockIdx.y;
    if (g >= meta->n_prefix_groups) return;
    const int64_t shared_blocks = (int64_t) meta->pgrp_shared_blocks[g];
    if (shared_blocks <= 0) return;
    const int n_rows = meta->pgrp_n_rows[g];
    const int row_off = meta->pgrp_row_off[g];
    if (n_rows <= 0) return;
    const int leader_slot = meta->pgrp_leader_slot[g];
    const SlotQsaPtrs& lsq = slot_qsa[leader_slot];
    const int32_t* lpt = lsq.idx_pooled_paged ? lsq.attn_pools.page_table : nullptr;

    constexpr int TILE_Q = 16;
    __shared__ __align__(16) float qs[TILE_Q * IDX_HEADS * IDX_DIM];
    __shared__ uint64_t s_tguess[TILE_Q];
    __shared__ int s_row[TILE_Q];
    __shared__ int s_skip[TILE_Q];

    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int q0 = 0; q0 < n_rows; q0 += TILE_Q) {
        const int m = (n_rows - q0 < TILE_Q) ? (n_rows - q0) : TILE_Q;
        if (threadIdx.x < m) {
            const int row = meta->pgrp_rows[row_off + q0 + threadIdx.x];
            s_row[threadIdx.x] = row;
            s_tguess[threadIdx.x] = hdr->t_guess[row];
            const int32_t* st = steps + (size_t) row * kStepCount;
            s_skip[threadIdx.x] = (st[kStepNKv] <= st[kStepWidth] || st[kStepWidth] <= 0) ? 1 : 0;
        }
        __syncthreads();
        bool any_active = false;
        for (int i = 0; i < m; ++i) any_active |= (s_skip[i] == 0);
        if (any_active) {
            for (int i = 0; i < m; ++i) {
                if (s_skip[i]) continue;
                const float* qsrc = q_idx + (size_t) s_row[i] * IDX_HEADS * IDX_DIM;
                for (int k = threadIdx.x; k < IDX_HEADS * IDX_DIM; k += blockDim.x)
                    qs[i * IDX_HEADS * IDX_DIM + k] = qsrc[k];
            }
            __syncthreads();
            for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
                 b < shared_blocks && b < max_blocks; b += wstride) {
                const float4 k4 = load_pooled_f4_paged<FP16, FP8>(lsq.idx_pooled, lpt, b, lane);
                for (int i = 0; i < m; ++i) {
                    if (s_skip[i]) continue;
                    const float score = qsa_warp_score_qptr(k4, qs + i * IDX_HEADS * IDX_DIM + lane * 4);
                    if (lane == 0) {
                        const uint64_t k64 = gvr_key64(score, (uint32_t) b);
                        if (k64 >= s_tguess[i]) {
                            const int row = s_row[i];
                            const int pos = atomicAdd(&hdr->cand_count[row], 1);
                            if (pos < kGvrCandCap) cand_k64[(size_t) row * kGvrCandCap + pos] = k64;
                        }
                    }
                }
            }
        }
        if (q0 + TILE_Q < n_rows) __syncthreads();
    }
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM>
__device__ __forceinline__ void gvr_scan_collect_body(
    const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
    const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int row_base, int nq, int64_t max_blocks,
    int64_t b_comm, int64_t b_start, GvrHeader* __restrict__ hdr, uint64_t* __restrict__ cand_k64) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    __shared__ uint64_t s_tguess[MQ];
    __shared__ int s_skip[MQ];

    if (threadIdx.x < nq) {
        const int row = row_base + threadIdx.x;
        const int32_t* st = steps + (size_t) threadIdx.x * kStepCount;
        const int64_t nkv = st[kStepNKv];
        const int64_t width = st[kStepWidth];
        s_nkv[threadIdx.x] = nkv;
        s_nbid[threadIdx.x] = st[kStepNBid];
        s_tguess[threadIdx.x] = hdr->t_guess[row];
        s_skip[threadIdx.x] = (nkv <= width || width <= 0) ? 1 : 0;
    }
    __syncthreads();

    int64_t top = -1;
    for (int q = 0; q < nq; ++q) {
        if (!s_skip[q] && s_nbid[q] > top) top = s_nbid[q];
    }
    if (top < b_start || b_start + (int64_t) blockIdx.x * SCORE_WARPS > top) return;

    for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    for (int64_t b = b_start + (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
         b <= top && b < max_blocks; b += wstride) {
        const float4 kp = (b >= top || (DEFER_UNCOMM && b >= b_comm))
            ? make_float4(0.f, 0.f, 0.f, 0.f)
            : (PAGED ? load_pooled_f4_paged<FP16, FP8>(pooled, page_table, b, lane)
                     : load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane));
        for (int qi = 0; qi < nq; ++qi) {
            if (s_skip[qi]) continue;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const int wtail = (int) (s_nkv[qi] - n_bid * R);
            if (b == n_bid && wtail == 0) continue;
            const bool uncomm = DEFER_UNCOMM && (b >= b_comm);
            const float4 k4 = (b == n_bid || uncomm) ? kd : kp;
            float score = qsa_warp_score_qptr(k4, qs + qi * IDX_HEADS * IDX_DIM + lane * 4);
            if (lane == 0) {
                if ((b == n_bid && wtail != 0) || (uncomm && b < n_bid)) score += 1e9f;
                const uint64_t k64 = gvr_key64(score, (uint32_t) b);
                if (k64 >= s_tguess[qi]) {
                    const int row = row_base + qi;
                    const int pos = atomicAdd(&hdr->cand_count[row], 1);
                    if (pos < kGvrCandCap) cand_k64[(size_t) row * kGvrCandCap + pos] = k64;
                }
            }
        }
    }
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) gvr_scan_collect_kernel(
    const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
    const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    GvrHeader* __restrict__ hdr, uint64_t* __restrict__ cand_k64) {
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[kStepPos] / R) : max_blocks;
    for (int off = 0; off < nq; off += MQ) {
        const int m = (nq - off < MQ) ? (nq - off) : MQ;
        gvr_scan_collect_body<FP16, FP8, PAGED, DEFER_UNCOMM>(
            pooled, page_table, dead, q_idx + (size_t) off * IDX_HEADS * IDX_DIM,
            steps + (size_t) off * kStepCount, off, m, max_blocks, b_comm, 0, hdr, cand_k64);
        if (off + MQ < nq) __syncthreads();
    }
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM, bool USE_PREFIX_START>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) gvr_scan_collect_meta_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    GvrHeader* __restrict__ hdr, uint64_t* __restrict__ cand_k64) {
    const int r = (int) blockIdx.y;
    if (r >= meta->n_runs) return;
    const int first = meta->run_first[r];
    const int ntok = meta->run_ntok[r];
    if (ntok <= 0) return;
    const SlotQsaPtrs& sq = slot_qsa[meta->row_slot[first]];
    const int32_t* pt = (PAGED && sq.idx_pooled_paged) ? sq.attn_pools.page_table : nullptr;
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[(size_t) first * kStepCount + kStepPos] / R) : max_blocks;
    const int64_t b_start = USE_PREFIX_START ? (int64_t) meta->row_shared_blocks[first] : 0;
    for (int off = 0; off < ntok; off += MQ) {
        const int m = (ntok - off < MQ) ? (ntok - off) : MQ;
        gvr_scan_collect_body<FP16, FP8, PAGED, DEFER_UNCOMM>(
            sq.idx_pooled, pt, sq.idx_dead, q_idx + (size_t) (first + off) * IDX_HEADS * IDX_DIM,
            steps + (size_t) (first + off) * kStepCount, first + off, m, max_blocks, b_comm, b_start, hdr, cand_k64);
        if (off + MQ < ntok) __syncthreads();
    }
}

template <bool IS_META>
__global__ void __launch_bounds__(512, 2) gvr_refine_kernel(
    const BatchStepMeta* __restrict__ meta, const int32_t* __restrict__ steps, int64_t cap,
    GvrHeader* __restrict__ hdr, const uint64_t* __restrict__ cand_k64,
    int32_t* __restrict__ ids, int32_t* __restrict__ prev_blocks, int prev_stride) {
    const int qi = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    if (IS_META && qi >= meta->active_S) return;
    if (qi >= kGvrMaxQ) return;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    int32_t* out = ids + (size_t) qi * cap;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 512) out[j] = (int32_t) j;
        return;
    }

    const int cnt = hdr->cand_count[qi];
    if (hdr->fallback[qi] != 0 || cnt <= 0 || cnt > kGvrCandCap) {
        if (t == 0) {
            hdr->fallback[qi] = 1;
            hdr->fallback[kGvrMaxQ] = 1;
        }
        return;
    }

    __shared__ uint64_t s_k64[kGvrCandCap];
    __shared__ uint32_t s_win[1024];
    __shared__ int hist[256];
    __shared__ int s_wsum[32];
    __shared__ int s_meta[4];

    const int wtail = (int) (n_kv - n_bid * R);
    const uint64_t* csrc = cand_k64 + (size_t) qi * kGvrCandCap;
    int my_w = 0;
    for (int i = t; i < cnt; i += 512) {
        const uint64_t k = csrc[i];
        s_k64[i] = k;
        const uint32_t b = ~(uint32_t) (k & 0xffffffffu);
        my_w += ((int64_t) b == n_bid) ? wtail : R;
    }
    // Block sum of my_w to verify >= width cells survived
    const int lane = t & 31;
    const int warp = t >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) my_w += __shfl_xor_sync(0xffffffffu, my_w, off);
    if (lane == 0) s_wsum[warp] = my_w;
    __syncthreads();
    if (t < 32) {
        int bw = (t < 16) ? s_wsum[t] : 0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) bw += __shfl_xor_sync(0xffffffffu, bw, off);
        if (t == 0) static_cast<volatile int*>(s_meta)[2] = bw;
    }
    __syncthreads();
    if (static_cast<const volatile int*>(s_meta)[2] < (int) width) {
        if (t == 0) {
            hdr->fallback[qi] = 1;
            hdr->fallback[kGvrMaxQ] = 1;
        }
        return;
    }

    uint64_t thr64 = 0ull;
    int above = 0;
    gvr_radix_select64(s_k64, cnt, n_bid, wtail, (int) width, hist, s_meta, t, 512, thr64, above);
    const int eq_take = (int) width - above;

    if (t == 0) s_meta[3] = 0;
    __syncthreads();
    for (int i = t; i < cnt; i += 512) {
        const uint64_t k = s_k64[i];
        if (k >= thr64) {
            const uint32_t b = ~(uint32_t) (k & 0xffffffffu);
            const int w = ((int64_t) b == n_bid) ? wtail : R;
            const int ew = (k > thr64) ? w : (eq_take < w ? eq_take : w);
            if (ew > 0) {
                const int idx = atomicAdd(&s_meta[3], 1);
                if (idx < 1024) s_win[idx] = (b << 3) | (uint32_t) ew;
            }
        }
    }
    __syncthreads();
    const int m_win = s_meta[3] < 1024 ? s_meta[3] : 1024;
    for (int i = t; i < 1024; i += 512) {
        if (i >= m_win) s_win[i] = 0xFFFFFFFFu;
    }
    __syncthreads();

    gvr_bitonic_sort_u32(s_win, 1024, t, 512);

    // Parallel exclusive prefix sum of emit weights across 2 elements per thread (1024 total)
    const int i0 = 2 * t;
    const int i1 = i0 + 1;
    const uint32_t e0 = s_win[i0];
    const uint32_t e1 = s_win[i1];
    const int w0 = (i0 < m_win) ? (int) (e0 & 7u) : 0;
    const int w1 = (i1 < m_win) ? (int) (e1 & 7u) : 0;
    const int pair_sum = w0 + w1;
    int scan = pair_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += prev;
    }
    if (lane == 31) s_wsum[warp] = scan;
    __syncthreads();
    if (t < 32) {
        const int orig = (t < 16) ? s_wsum[t] : 0;
        int ws = orig;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, ws, off);
            if (t >= off) ws += prev;
        }
        if (t < 16) s_wsum[t] = ws - orig;
    }
    __syncthreads();
    const int base_off = s_wsum[warp] + (scan - pair_sum);
    if (i0 < m_win) {
        const int32_t b0 = (int32_t) (e0 >> 3);
        for (int c = 0; c < w0; ++c) out[base_off + c] = b0 * R + c;
    }
    if (i1 < m_win) {
        const int32_t b1 = (int32_t) (e1 >> 3);
        for (int c = 0; c < w1; ++c) out[base_off + w0 + c] = b1 * R + c;
    }

    const bool save_prev = (prev_blocks != nullptr) &&
        (IS_META ? (meta->row_is_run_head[qi] != 0) : (prev_stride > 0 || qi == 0));
    if (save_prev) {
        int32_t* pdst = IS_META ? (prev_blocks + (size_t) meta->row_slot[qi] * kGvrGuessK)
                                : (prev_blocks + (size_t) qi * prev_stride);
        for (int j = t; j < kGvrGuessK; j += 512) {
            pdst[j] = (j < m_win) ? (int32_t) (s_win[j] >> 3) : -1;
        }
    }
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM, bool IS_META>
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2) gvr_fallback_scores_kernel(
    const BatchStepMeta* __restrict__ meta, const SlotQsaPtrs* __restrict__ slot_qsa,
    const float* __restrict__ pooled_arg, const int32_t* __restrict__ pt_arg, const float* __restrict__ dead_arg,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    const GvrHeader* __restrict__ hdr, float* __restrict__ scores_out) {
    if (hdr->fallback[kGvrMaxQ] == 0) return;
    const int qi = (int) blockIdx.y;
    if (IS_META && qi >= meta->active_S) return;
    if (qi >= kGvrMaxQ || hdr->fallback[qi] == 0) return;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const float* pooled = pooled_arg;
    const int32_t* pt = pt_arg;
    const float* dead = dead_arg;
    if constexpr (IS_META) {
        const SlotQsaPtrs& sq = slot_qsa[meta->row_slot[qi]];
        pooled = sq.idx_pooled;
        pt = sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr;
        dead = sq.idx_dead;
    }
    const int64_t b_comm = DEFER_UNCOMM
        ? (IS_META ? ((int64_t) steps[(size_t) meta->row_run_head[qi] * kStepCount + kStepPos] / R)
                   : ((int64_t) steps[kStepPos] / R))
        : n_bid;
    __shared__ __align__(16) float s_q[IDX_HEADS * IDX_DIM];
    const float* qsrc = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM;
    for (int i = threadIdx.x; i < IDX_HEADS * IDX_DIM; i += blockDim.x) s_q[i] = qsrc[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    float* out = scores_out + (size_t) qi * max_blocks;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
         b <= n_bid && b < max_blocks; b += wstride) {
        const bool uncomm = DEFER_UNCOMM && (b >= b_comm);
        const float4 k4 = (b == n_bid || uncomm)
            ? kd
            : (PAGED ? load_pooled_f4_paged<FP16, FP8>(pooled, pt, b, lane)
                     : load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane));
        float score = qsa_warp_score_qptr(k4, s_q + lane * 4);
        if (lane == 0) {
            if ((b == n_bid && n_kv % R != 0) || (uncomm && b < n_bid)) score += 1e9f;
            out[b] = score;
        }
    }
}

template <bool IS_META>
__global__ void __launch_bounds__(TOPK_T, 2) gvr_fallback_topk_kernel(
    const BatchStepMeta* __restrict__ meta, const float* __restrict__ scores,
    const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
    const GvrHeader* __restrict__ hdr, int32_t* __restrict__ ids,
    int32_t* __restrict__ prev_blocks, int prev_stride) {
    if (hdr->fallback[kGvrMaxQ] == 0) return;
    const int qi = (int) blockIdx.x;
    if (IS_META && qi >= meta->active_S) return;
    if (qi >= kGvrMaxQ || hdr->fallback[qi] == 0) return;

    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (size_t) qi * cap;
    const int t = (int) threadIdx.x;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + (size_t) qi * max_blocks;
    const int64_t nb = (n_bid + 1) < max_blocks ? (n_bid + 1) : max_blocks;
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per;
    const int64_t b1 = (b0 + per < nb) ? (b0 + per) : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    int64_t my_eq = eq_budget - s_b[t];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
        s_b[0] = a;
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
    __syncthreads();

    // Refresh prev_blocks from emitted sorted ids so subsequent decode steps succeed in fast GVR!
    const bool save_prev = (prev_blocks != nullptr) &&
        (IS_META ? (meta->row_is_run_head[qi] != 0) : (prev_stride > 0 || qi == 0));
    if (save_prev) {
        int32_t* pdst = IS_META ? (prev_blocks + (size_t) meta->row_slot[qi] * kGvrGuessK)
                                : (prev_blocks + (size_t) qi * prev_stride);
        if (t == 0) {
            int n_out = 0;
            int32_t last_b = -1;
            const int lim = (int) (s_b[0] < width ? s_b[0] : width);
            for (int j = 0; j < lim && n_out < kGvrGuessK; ++j) {
                const int32_t b = out[j] / R;
                if (b != last_b) {
                    pdst[n_out++] = b;
                    last_b = b;
                }
            }
            for (int j = n_out; j < kGvrGuessK; ++j) pdst[j] = -1;
        }
    }
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM>
void launch_gvr_standalone(const float* pooled, const int32_t* pt, const float* dead, const float* q_idx,
                           const int32_t* steps, int nq, int64_t max_blocks, int64_t cap, int32_t* ids,
                           GvrHeader* hdr, uint64_t* cand_k64, float* scores_fallback,
                           int32_t* prev_blocks, int prev_stride, cudaStream_t st) {
    gvr_guess_kernel<FP16, FP8, PAGED, DEFER_UNCOMM, false><<<(unsigned) nq, 256, 0, st>>>(
        nullptr, nullptr, pooled, pt, dead, q_idx, steps, max_blocks, prev_blocks, prev_stride, hdr);
    gvr_scan_collect_kernel<FP16, FP8, PAGED, DEFER_UNCOMM><<<256u, SCORE_WARPS * 32, 0, st>>>(
        pooled, pt, dead, q_idx, steps, nq, max_blocks, hdr, cand_k64);
    gvr_refine_kernel<false><<<(unsigned) nq, 512, 0, st>>>(
        nullptr, steps, cap, hdr, cand_k64, ids, prev_blocks, prev_stride);
    gvr_fallback_scores_kernel<FP16, FP8, PAGED, DEFER_UNCOMM, false><<<dim3(256u, (unsigned) nq), SCORE_WARPS * 32, 0, st>>>(
        nullptr, nullptr, pooled, pt, dead, q_idx, steps, max_blocks, hdr, scores_fallback);
    gvr_fallback_topk_kernel<false><<<(unsigned) nq, TOPK_T, 0, st>>>(
        nullptr, scores_fallback, steps, max_blocks, cap, hdr, ids, prev_blocks, prev_stride);
}

template <bool FP16, bool FP8, bool PAGED, bool DEFER_UNCOMM, bool USE_PREFIX>
void launch_gvr_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                     const int32_t* steps, int cap_S, int cap_runs, int64_t max_blocks, int64_t cap,
                     int32_t* ids, GvrHeader* hdr, uint64_t* cand_k64, float* scores_fallback,
                     int32_t* prev_blocks_table, cudaStream_t st) {
    gvr_guess_kernel<FP16, FP8, PAGED, DEFER_UNCOMM, true><<<(unsigned) cap_S, 256, 0, st>>>(
        meta, slot_qsa, nullptr, nullptr, nullptr, q_idx, steps, max_blocks, prev_blocks_table, kGvrGuessK, hdr);
    if constexpr (PAGED && USE_PREFIX) {
        gvr_scan_shared_prefix_meta_kernel<FP16, FP8><<<dim3(256u, (unsigned) cap_runs), SCORE_WARPS * 32, 0, st>>>(
            meta, slot_qsa, q_idx, steps, max_blocks, hdr, cand_k64);
    }
    gvr_scan_collect_meta_kernel<FP16, FP8, PAGED, DEFER_UNCOMM, PAGED && USE_PREFIX><<<dim3(256u, (unsigned) cap_runs), SCORE_WARPS * 32, 0, st>>>(
        meta, slot_qsa, q_idx, steps, max_blocks, hdr, cand_k64);
    gvr_refine_kernel<true><<<(unsigned) cap_S, 512, 0, st>>>(
        meta, steps, cap, hdr, cand_k64, ids, prev_blocks_table, kGvrGuessK);
    gvr_fallback_scores_kernel<FP16, FP8, PAGED, DEFER_UNCOMM, true><<<dim3(256u, (unsigned) cap_S), SCORE_WARPS * 32, 0, st>>>(
        meta, slot_qsa, nullptr, nullptr, nullptr, q_idx, steps, max_blocks, hdr, scores_fallback);
    gvr_fallback_topk_kernel<true><<<(unsigned) cap_S, TOPK_T, 0, st>>>(
        meta, scores_fallback, steps, max_blocks, cap, hdr, ids, prev_blocks_table, kGvrGuessK);
}

}  // namespace

void qsa_gvr_select(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                    int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, GvrHeader* hdr,
                    uint64_t* cand_k64, float* scores_fallback, int32_t* prev_blocks, int prev_stride,
                    void* stream, bool pooled_fp16, const int32_t* page_table, bool pooled_fp8, bool defer_uncomm) {
    if (nq <= 0) return;
    if (nq > kGvrMaxQ || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        !hdr || !cand_k64 || !scores_fallback || !ids) {
        std::fprintf(stderr, "qsa_gvr_select: unsupported geometry or null scratch\n");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const bool paged = (page_table != nullptr);
    if (paged) {
        if (pooled_fp8 && defer_uncomm)
            launch_gvr_standalone<false, true, true, true>(pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
        else if (pooled_fp8)
            launch_gvr_standalone<false, true, true, false>(pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
        else if (pooled_fp16)
            launch_gvr_standalone<true, false, true, false>(pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
        else
            launch_gvr_standalone<false, false, true, false>(pooled, page_table, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
    } else {
        if (pooled_fp8 && defer_uncomm)
            launch_gvr_standalone<false, true, false, true>(pooled, nullptr, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
        else if (pooled_fp8)
            launch_gvr_standalone<false, true, false, false>(pooled, nullptr, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
        else if (pooled_fp16)
            launch_gvr_standalone<true, false, false, false>(pooled, nullptr, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
        else
            launch_gvr_standalone<false, false, false, false>(pooled, nullptr, dead, q_idx, steps, (int) nq, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks, prev_stride, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_gvr_select: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_gvr_select_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                         const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, GvrHeader* hdr, uint64_t* cand_k64,
                         float* scores_fallback, int32_t* prev_blocks_table, void* stream,
                         bool pooled_fp16, bool pooled_paged, bool pooled_fp8, bool defer_uncomm,
                         bool shared_prefix_dedup) {
    if (cap_S <= 0 || cap_runs <= 0 || !meta || !slot_qsa) return;
    if (cap_S > kGvrMaxQ || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        !hdr || !cand_k64 || !scores_fallback || !ids) {
        std::fprintf(stderr, "qsa_gvr_select_meta: unsupported geometry or null scratch\n");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (pooled_paged) {
        if (shared_prefix_dedup) {
            if (pooled_fp8 && defer_uncomm)
                launch_gvr_meta<false, true, true, true, true>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
            else if (pooled_fp8)
                launch_gvr_meta<false, true, true, false, true>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
            else if (pooled_fp16)
                launch_gvr_meta<true, false, true, false, true>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
            else
                launch_gvr_meta<false, false, true, false, true>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
        } else {
            if (pooled_fp8 && defer_uncomm)
                launch_gvr_meta<false, true, true, true, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
            else if (pooled_fp8)
                launch_gvr_meta<false, true, true, false, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
            else if (pooled_fp16)
                launch_gvr_meta<true, false, true, false, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
            else
                launch_gvr_meta<false, false, true, false, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
        }
    } else {
        if (pooled_fp8 && defer_uncomm)
            launch_gvr_meta<false, true, false, true, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
        else if (pooled_fp8)
            launch_gvr_meta<false, true, false, false, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
        else if (pooled_fp16)
            launch_gvr_meta<true, false, false, false, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
        else
            launch_gvr_meta<false, false, false, false, false>(meta, slot_qsa, q_idx, steps, (int) cap_S, cap_runs, max_blocks, cap, ids, hdr, cand_k64, scores_fallback, prev_blocks_table, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_gvr_select_meta: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
#endif
#ifdef STRATA_Q4_OPT
// Direct launcher for unit/parity tests comparing tp_score1_kernel vs tp_score1_4cta_kernel on identical buffers.
bool qsa_tp_score1_direct_test(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, int64_t reach, float* scores, int* tiles,
                               bool pooled_fp16, bool pooled_fp8, bool use_4cta, void* stream) {
    if (nq <= 0 || reach <= 0) return true;
#if !defined(__HIPCC__)
    tp_f16_tag_clear_current(scores);
#endif
    const unsigned qtiles = (unsigned) ((nq + TC_QT - 1) / TC_QT);
    const int64_t per = (int64_t) TC_NB * TP1_ITER;
    const dim3 grid(qtiles, (unsigned) ((reach + per - 1) / per));
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (use_4cta) {
        if ((reinterpret_cast<uintptr_t>(pooled) & 15u) != 0 || (reinterpret_cast<uintptr_t>(q_idx) & 15u) != 0)
            return false;
        {
            strata::core::ScopedCaptureRelaxed capture_guard;
            cudaFuncSetAttribute(tp_score1_4cta_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(tp_score1_4cta_kernel<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(tp_score1_4cta_kernel<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
        }
        if (pooled_fp8)
            tp_score1_4cta_kernel<false, true><<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
        else if (pooled_fp16)
            tp_score1_4cta_kernel<true, false><<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
        else
            tp_score1_4cta_kernel<false, false><<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    } else {
        if (pooled_fp8)
            tp_score1_kernel<false, true><<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
        else if (pooled_fp16)
            tp_score1_kernel<true, false><<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
        else
            tp_score1_kernel<false, false><<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif

#if !defined(__HIPCC__)
void qsa_select_prewarm_device_props(int dev) {
    const cudaDeviceProp* p = nullptr;
    (void) per_dev_cuda_props_sel(dev, p);
}
#endif

}  // namespace strata::kernels
