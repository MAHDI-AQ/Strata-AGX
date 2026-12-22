// src/agx/cuda/qsa_select_agx.cu - Strata-AGX QSA Indexer Selection sidecar (-rdc=false).
//
// Ports opt-in AGX QSA selection paths from main (977aa8f6c):
//   - TOPK_REG_NOSPILL (spill-free QSA block top-K; lossy STRATA_QSA_TAU_PRUNE DROPPED)
//   - FRONTIER_ZERO helper (`qsa_frontier_zero_enabled`)
//   - TP_SCORE1_I8 (3-pass split2 IMMA + exact [L_T, U_T] enclosure, ffd9bcf8a) + FP16 2-pass top-K
//   - GVR (`STRATA_QSA_TOPK_GVR`: `qsa_gvr_select`, `qsa_gvr_select_meta`)
//   - QSA_IDX_FP8 / QSA_IDX_FP16 / QSA_SHARED_PREFIX_DEDUP / QSA_SCORES_META_RUN_SHARE
//   - Paged TC gather (`qsa_paged_tc_on`, `qsa_gather_paged_pooled_bytes`, `qsa_gather_paged_pooled`)
//   - Meta entrypoints (`qsa_block_scores_rows_paged_agx`, `qsa_block_scores_meta`,
//                       `qsa_block_topk_meta`, `qsa_block_topk_long_meta`, `qsa_select_long_meta_on`)
//   - `qsa_tp_score1_direct_test`, `qsa_select_prewarm_device_props`
//
// Cleanly coexists with upstream v0.2.37 E12_DECODE: every `strata::agx::qsa_select_try_*`
// hook returns false immediately when all AGX select flags are off.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_qsa_agx.hpp"
#include "strata/agx/qsa_idx_fp8_reg.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace strata::kernels {
namespace {

constexpr int MQ = 8;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_AGX_SEL_SM80 1
#else
#define STRATA_AGX_SEL_SM80 0
#endif

__device__ __forceinline__ void mma_s8_k32(int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
#if STRATA_AGX_SEL_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

static inline bool scores_early_exit() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_EARLY_EXIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// Note: drop lossy STRATA_QSA_TAU_PRUNE completely.
inline bool agx_any_select_score_flag_on() {
    return strata::agx::decode_env::qsa_idx_fp8() ||
           strata::agx::decode_env::qsa_idx_fp16() ||
           strata::agx::decode_env::qsa_shared_prefix_dedup() ||
           strata::agx::decode_env::frontier_zero();
}

inline bool agx_any_select_topk_flag_on() {
    return strata::agx::decode_env::qsa_topk_reg_nospill() ||
           strata::agx::decode_env::qsa_tp_score1_i8();
}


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
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;

#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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

#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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

constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_AGX_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_AGX_SEL_SM80 1
#else
#define STRATA_AGX_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if STRATA_AGX_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_AGX_SEL_SM80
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
#if !STRATA_AGX_SEL_SM80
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
#if !STRATA_AGX_SEL_SM80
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
#if !STRATA_AGX_SEL_SM80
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

#endif  // !__HIPCC__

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


#if defined(STRATA_AGX_EXT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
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
        
            block_topk_nospill_kernel<false, 13, 512><<<static_cast<unsigned>(nq), 512, 0, st>>>(
                scores, steps, max_blocks, cap, ids, 0.0f, meta);
        
    } else {
        
            block_topk_nospill_kernel<false, 12, 256><<<static_cast<unsigned>(nq), 256, 0, st>>>(
                scores, steps, max_blocks, cap, ids, 0.0f, meta);
        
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

#ifdef STRATA_AGX_EXT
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

template <bool FP16 = false, bool FP8 = false, bool DEFER_UNCOMM = false>
__device__ __forceinline__ void block_scores_multi_body(const float* __restrict__ pooled,
                                                        const float* __restrict__ dead,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
                                                        float* __restrict__ out, bool early_exit,
                                                        const QsaScoreRows& srow,
                                                        int64_t b_comm_override = -1,
                                                        uint32_t run_head_packed = 0) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    __shared__ int64_t s_bcomm[MQ];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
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
    const int64_t shared_bcomm = s_bcomm[0];
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const bool own = srow.n > 0;
        const float4 kp = (own || b >= top || (DEFER_UNCOMM && b >= shared_bcomm))
                              ? float4{}
                              : load_pooled_f4<FP16, FP8>(pooled, (size_t) b * (IDX_DIM / 4) + lane);
        const float4 kd = own ? float4{} : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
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
        }
    }
}

#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
    const int64_t b_comm = DEFER_UNCOMM ? ((int64_t) steps[(size_t) first * kStepCount + kStepPos] / R) : -1;
#endif
    for (int off = 0; off < ntok; off += MQ) {
        const int m = ntok - off < MQ ? (ntok - off) : MQ;
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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

#ifdef STRATA_AGX_EXT
template <int NQ, bool FP16 = false, bool FP8 = false>
#else
template <int NQ, bool FP16 = false>
#endif
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_kernel(const float* __restrict__ pooled,
                                                                             const float* __restrict__ dead,
                                                                             const float* __restrict__ q_idx,
                                                                             const int32_t* __restrict__ steps, int nq,
                                                                             int64_t max_blocks, float* __restrict__ out) {
#ifdef STRATA_AGX_EXT
    block_scores_rows_body<NQ, FP16, FP8>(pooled, dead, q_idx, steps, nq, max_blocks, out);
#else
    block_scores_rows_body<NQ, FP16>(pooled, dead, q_idx, steps, nq, max_blocks, out);
#endif
}

// STRATA_QSA_SCORES_META_RUN_SHARE=1: intra-run idx_pooled sharing inside qsa_block_scores_meta.
// Each run r reads sq.idx_pooled once in registers across up to MAX_NQ queries using the QSAROWS reduce-scatter
// arithmetic (9 shuffles vs 20 + 0 query LDS vs 4x LDS.128 per block/query, bitwise-identical score bits).
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
bool try_tp_f16_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                     int64_t cap, const QsaShapes& s, int32_t* ids, cudaStream_t st) {
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) return false;
    const int* tp_tiles = nullptr;
    if (!tp_f16_tag_get_current(scores, max_blocks, tp_tiles)) return false;
    block_topk_f16_kernel<<<(unsigned) nq, kF16TopkT, 0, st>>>(scores, steps, max_blocks, cap, ids, tp_tiles);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_topk_agx (tp_f16): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


__device__ unsigned long long g_tp_stats[two_pass::kStatCount];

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

#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
template <bool FP16 = false, bool FP8 = false>
#else
template <bool FP16 = false>
#endif
__global__ void __launch_bounds__(256) tp_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                      float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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

#ifdef STRATA_AGX_EXT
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
#if STRATA_AGX_SEL_SM80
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
#if !STRATA_AGX_SEL_SM80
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

#ifdef STRATA_AGX_EXT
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
#if !STRATA_AGX_SEL_SM80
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT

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
#if !STRATA_AGX_SEL_SM80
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
               true &&
               true &&
#ifdef STRATA_AGX_EXT
               true &&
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

void qsa_block_scores_rows_paged_agx(const QsaScoreRowsPaged& rows, const float* q_idx, const int32_t* steps, int64_t nq,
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

bool agx_tp_on() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_TWO_PASS"));
    if (!status.requested()) return false;
    // the card current at this call (a layer split can mix cards): sm_75 or STRATA_QSA_WARP=1|select keep the other
    // scorer there, so the switch says once that it is not used; checked here too, so a short prompt says it as well
    if (!tp_device_ok()) (void) status.on("this CUDA card or with STRATA_QSA_WARP");
    return true;
}
bool agx_tp_check_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_TWO_PASS_CHECK");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
int64_t agx_tp_min_blocks() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_SELECT_TWO_PASS_MIN");
        const long long x = e ? std::atoll(e) : (long long) two_pass::kMinBlocksDefault;
        return (int64_t) (x < 0 ? 0 : x);
    }();
    return v;
}
#ifdef STRATA_AGX_EXT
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

uint64_t agx_tp_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }

#ifdef STRATA_AGX_EXT
bool qsa_two_pass_keys_agx(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool pooled_fp16, bool pooled_fp8) {
#else
bool qsa_two_pass_keys_agx(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool pooled_fp16) {
#endif
    if (!agx_tp_on() || !tp_device_ok() || n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    if (n_blocks <= 0) return true;
    float2* kn = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + L.kn);
#ifdef STRATA_AGX_EXT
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

#ifdef STRATA_AGX_EXT
bool qsa_block_scores_two_pass_agx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool pooled_fp16, bool pooled_fp8) {
#else
bool qsa_block_scores_two_pass_agx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool pooled_fp16) {
#endif
    if (nq <= 0) return true;
    if (!agx_tp_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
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
#ifdef STRATA_AGX_EXT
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


void qsa_block_scores_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                           const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, const QsaShapes& s,
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
    if (run_share > 0 && !(pooled_fp8 && defer_uncomm)) {
#else
    if (run_share > 0) {
#endif
        const bool nq2 = (cap_S <= 2 || run_share == 2);
#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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
    const float tau_prune = 0.0f;
#if defined(STRATA_AGX_EXT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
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
    const float tau_prune = 0.0f;
#if defined(STRATA_AGX_EXT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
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

#ifdef STRATA_AGX_EXT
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
#ifdef STRATA_AGX_EXT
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



bool qsa_frontier_zero_enabled() {
    return strata::agx::decode_env::frontier_zero();
}

void qsa_block_scores_agx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                          int64_t active_blocks, bool pooled_fp16, const int32_t* page_table,
                          bool pooled_fp8, bool defer_uncomm) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_agx: unsupported geometry\n");
        std::exit(1);
    }
    tp_f16_tag_clear_current(scores);
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    const unsigned bx = (unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS);
    const dim3 grid(bx, (unsigned) nq);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (page_table != nullptr) {
        if (pooled_fp8 && defer_uncomm)
            block_scores_paged_kernel<false, true, true><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        else if (pooled_fp8)
            block_scores_paged_kernel<false, true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        else if (pooled_fp16)
            block_scores_paged_kernel<true, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, page_table, dead, q_idx, steps, max_blocks, scores);
        else
            block_scores_paged_kernel<false, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, page_table, dead, q_idx, steps, max_blocks, scores);
    } else {
        if (pooled_fp8 && defer_uncomm)
            block_scores_kernel<false, true, true><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, scores);
        else if (pooled_fp8)
            block_scores_kernel<false, true, false><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, scores);
        else if (pooled_fp16)
            block_scores_kernel<true, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, scores);
        else
            block_scores_kernel<false, false, false><<<grid, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, scores);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_scores_agx: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_block_topk_agx(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk_agx: unsupported geometry or cap\n");
        std::exit(1);
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (try_tp_f16_topk(scores, steps, nq, max_blocks, cap, s, ids, st)) {
        return;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (qsa_topk_reg_nospill_on()) {
        launch_block_topk_nospill(scores, steps, nq, max_blocks, cap, ids, 0.0f, nullptr, st, reach);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_block_topk_agx (nospill): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    const int64_t fit = (int64_t) TK_T * TK_PER;
    if (reach > fit)
        block_topk_wide_kernel<false><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, 0.0f, nullptr);
    else
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, 0.0f, nullptr);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_topk_agx: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels

namespace strata::agx {

namespace {

using strata::kernels::IDX_DIM;
using strata::kernels::IDX_HEADS;
using strata::kernels::MQ;
using strata::kernels::R;
using strata::kernels::SCORE_WARPS;
using strata::kernels::kStepCount;
using strata::kernels::kStepNBid;
using strata::kernels::kStepNKv;

struct B2Fp8RowPts {
    const int32_t* pt[MQ] = {};
};

struct B2Fp8SlotKeys {
    const float* pooled[MQ] = {};
    const float* dead[MQ] = {};
    const int32_t* pt[MQ] = {};
};

__device__ __forceinline__ float4 b2_load_fp8_f4(const float* __restrict__ pooled, int32_t pb, int lane) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(pooled) + (size_t) pb * IDX_DIM + lane * 4);
    return strata::kernels::e4m3x4_to_f4_dev(u);
}

__global__ void __launch_bounds__(256) b2_idx_gather_paged_fp8_kernel(
    float* __restrict__ dst_linear, const float* __restrict__ pooled_arena,
    const int32_t* __restrict__ page_table, int64_t n_completed, const float* __restrict__ dead) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int64_t wstride = (int64_t) gridDim.x * 8;
    const int64_t total_rows = dead != nullptr ? (n_completed + 1) : n_completed;
    for (int64_t b = (int64_t) blockIdx.x * 8 + warp; b < total_rows; b += wstride) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b == n_completed) {
            v = *reinterpret_cast<const float4*>(dead + lane * 4);
        } else {
            const int32_t pb = page_table[b];
            if (pb >= 0) v = b2_load_fp8_f4(pooled_arena, pb, lane);
        }
        *reinterpret_cast<float4*>(dst_linear + (size_t) b * IDX_DIM + lane * 4) = v;
    }
}

__device__ __forceinline__ void b2_block_scores_multi_paged_fp8_body(
    const float* __restrict__ pooled, const float* __restrict__ dead, const int32_t* __restrict__ page_table,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out, bool early_exit, const kernels::QsaScoreRows& srow, const B2Fp8RowPts& row_pts) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if ((int) threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = (int) threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += (int) blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const bool own = srow.n > 0;
        float4 kp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!own && b < top) {
            const int32_t pb = page_table != nullptr ? page_table[b] : (int32_t) b;
            if (pb >= 0) kp = b2_load_fp8_f4(pooled, pb, lane);
        }
        const float4 kd = own ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                              : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            float4 k4;
            if (!own) {
                k4 = (b == n_bid) ? kd : kp;
            } else if (b == n_bid) {
                k4 = *reinterpret_cast<const float4*>(srow.dead[qi] + lane * 4);
            } else {
                const int32_t pb = row_pts.pt[qi] != nullptr ? row_pts.pt[qi][b] : (int32_t) b;
                k4 = pb >= 0 ? b2_load_fp8_f4(srow.pooled[qi], pb, lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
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
        }
    }
}

template <int NQ>
__device__ __forceinline__ void b2_block_scores_rows_paged_fp8_body(
    const float* __restrict__ pooled, const float* __restrict__ dead, const int32_t* __restrict__ page_table,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if ((int) threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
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
        float4 kp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b < top) {
            const int32_t pb = page_table != nullptr ? page_table[b] : (int32_t) b;
            if (pb >= 0) kp = b2_load_fp8_f4(pooled, pb, lane);
        }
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
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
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

__global__ void __launch_bounds__(SCORE_WARPS * 32) b2_block_scores_multi_paged_fp8_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const int32_t* __restrict__ page_table,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out, bool early_exit, kernels::QsaScoreRows srow = {}, B2Fp8RowPts row_pts = {}) {
    b2_block_scores_multi_paged_fp8_body(pooled, dead, page_table, q_idx, steps, nq, max_blocks, out, early_exit, srow, row_pts);
}

template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) b2_block_scores_rows_paged_fp8_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const int32_t* __restrict__ page_table,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out) {
    b2_block_scores_rows_paged_fp8_body<NQ>(pooled, dead, page_table, q_idx, steps, nq, max_blocks, out);
}

template <int MAX_NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) b2_block_scores_slot_groups_rows_paged_fp8_kernel(
    kernels::QsaScoreGroups groups, kernels::QsaScorePageTables pts, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out) {
    const unsigned g = blockIdx.y;
    const int first = groups.first[g];
    b2_block_scores_rows_paged_fp8_body<MAX_NQ>(groups.pooled[g], groups.dead[g], pts.pt[g],
                                                q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                                steps + (size_t) first * kStepCount, groups.ntok[g], max_blocks,
                                                out + (size_t) first * max_blocks);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) b2_block_scores_slot_groups_multi_paged_fp8_kernel(
    kernels::QsaScoreGroups groups, kernels::QsaScorePageTables pts, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const unsigned g = blockIdx.y;
    const int first = groups.first[g];
    b2_block_scores_multi_paged_fp8_body(groups.pooled[g], groups.dead[g], pts.pt[g],
                                         q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                         steps + (size_t) first * kStepCount, groups.ntok[g], max_blocks,
                                         out + (size_t) first * max_blocks, early_exit, kernels::QsaScoreRows{}, B2Fp8RowPts{});
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) b2_block_scores_slots_paged_fp8_kernel(
    B2Fp8SlotKeys keys, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const unsigned z = blockIdx.y;
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
    const int32_t* pt = keys.pt[0];
#pragma unroll
    for (unsigned i = 1; i < MQ; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; pt = keys.pt[i]; }
    b2_block_scores_multi_paged_fp8_body(pooled, dead, pt,
                                         q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                                         steps + (size_t) z * kStepCount, 1, max_blocks,
                                         out + (size_t) z * max_blocks, early_exit, kernels::QsaScoreRows{}, B2Fp8RowPts{});
}

// ---- Q32 Tensor Core Paged FP8 Scorers (ported from 4be7c9604 for co-paged FP8 E4M3 idx_pooled) ----
// Prefill (nq >= 16) previously fell through to b2_block_scores_multi_paged_fp8_kernel (MQ=8 SIMT warp
// decoder, 512 serial launches/layer), exploding O(ctx) linearly. These read co-paged FP8 E4M3 directly
// through page_table[b] with 0 extra VRAM and 0 FP8->FP32 materialization (STACK:0 LOCAL:0).
constexpr int Q32_QT = 32;
constexpr int Q32_NB = 32;
constexpr int Q32_ITER = 8;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t q32_pack_e4m3x4(float f0, float f1, float f2, float f3) {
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

__device__ __forceinline__ void q32_mma_e4m3_k32(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t q32_pack_s8x4(float f0, float f1, float f2, float f3) {
    auto c8 = [](float f) -> uint32_t {
        if (!isfinite(f)) return 0u;
        const int v = __float2int_rn(f);
        return static_cast<uint32_t>(v < -127 ? -127 : (v > 127 ? 127 : v)) & 0xffu;
    };
    const uint32_t b0 = c8(f0), b1 = c8(f1);
    const uint32_t b2 = c8(f2), b3 = c8(f3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void q32_mma_s8_k32(int32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

struct SmemTcQ32Fp8Paged {
    union {
        uint32_t sK[Q32_NB][IDX_DIM / 4];          //  4,096 B (packed e4m3x4 / s8x4, XOR-swizzled by (r & 7) << 2)
        float red[IDX_HEADS][Q32_QT][Q32_NB + 8];  // 20,480 B (epilogue: stride 40, 0-way STS.64)
    } u;
    float sKScale[Q32_NB];                         //    128 B (per-block INT8 dequant scale = amax / 127.0f)
};

__global__ void __launch_bounds__(128, 3)
block_scores_tc_q32_fp8_paged_kernel(const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
                                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                     int64_t nq, int64_t max_blocks, int64_t reach, float* __restrict__ out) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
    (void) pooled; (void) page_table; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcQ32Fp8Paged S;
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
        const bool ok_a = (amax_a > 1e-35f) && isfinite(amax_a);
        const bool ok_b = (amax_b > 1e-35f) && isfinite(amax_b);
        const float inv_a = ok_a ? (448.0f / amax_a) : 0.0f;
        const float inv_b = ok_b ? (448.0f / amax_b) : 0.0f;
        q_scale[m][0] = ok_a ? (amax_a * (1.0f / 448.0f)) : 0.0f;
        q_scale[m][1] = ok_b ? (amax_b * (1.0f / 448.0f)) : 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 va0 = ra ? qa4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb0 = rb ? qb4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 va1 = ra ? qa4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb1 = rb ? qb4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            aq[m][s][0] = q32_pack_e4m3x4(va0.x * inv_a, va0.y * inv_a, va0.z * inv_a, va0.w * inv_a);
            aq[m][s][1] = q32_pack_e4m3x4(vb0.x * inv_b, vb0.y * inv_b, vb0.z * inv_b, vb0.w * inv_b);
            aq[m][s][2] = q32_pack_e4m3x4(va1.x * inv_a, va1.y * inv_a, va1.z * inv_a, va1.w * inv_a);
            aq[m][s][3] = q32_pack_e4m3x4(vb1.x * inv_b, vb1.y * inv_b, vb1.z * inv_b, vb1.w * inv_b);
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
            const int64_t b_row = b0 + kr;
            const int32_t pb = (b_row < b_lim) ? page_table[b_row] : -1;
            const bool valid_k = (pb >= 0);
            const uint32_t* kbase32 = valid_k
                ? reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(pooled) + (size_t) pb * IDX_DIM)
                : nullptr;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                S.u.sK[kr][(8 * s + kq) ^ kswz]     = valid_k ? kbase32[8 * s + kq]     : 0u;
                S.u.sK[kr][(8 * s + 4 + kq) ^ kswz] = valid_k ? kbase32[8 * s + 4 + kq] : 0u;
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
                q32_mma_e4m3_k32(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                q32_mma_e4m3_k32(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&S.u.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f) * qs0a, fmaxf(acc0[n][1], 0.0f) * qs0a);
            *reinterpret_cast<float2*>(&S.u.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f) * qs0b, fmaxf(acc0[n][3], 0.0f) * qs0b);
            *reinterpret_cast<float2*>(&S.u.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f) * qs1a, fmaxf(acc1[n][1], 0.0f) * qs1a);
            *reinterpret_cast<float2*>(&S.u.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f) * qs1b, fmaxf(acc1[n][3], 0.0f) * qs1b);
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

__global__ void __launch_bounds__(128, 3)
block_scores_tc_q32_i8_paged_kernel(const float* __restrict__ pooled, const int32_t* __restrict__ page_table,
                                    const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                    int64_t nq, int64_t max_blocks, int64_t reach, float* __restrict__ out) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) pooled; (void) page_table; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcQ32Fp8Paged S;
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
        const bool ok_a = (amax_a > 1e-35f) && isfinite(amax_a);
        const bool ok_b = (amax_b > 1e-35f) && isfinite(amax_b);
        const float inv_a = ok_a ? (127.0f / amax_a) : 0.0f;
        const float inv_b = ok_b ? (127.0f / amax_b) : 0.0f;
        q_scale[m][0] = ok_a ? (amax_a * (1.0f / 127.0f)) : 0.0f;
        q_scale[m][1] = ok_b ? (amax_b * (1.0f / 127.0f)) : 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 va0 = ra ? qa4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb0 = rb ? qb4[8 * s + tig]     : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 va1 = ra ? qa4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 vb1 = rb ? qb4[8 * s + 4 + tig] : make_float4(0.f, 0.f, 0.f, 0.f);
            aq[m][s][0] = q32_pack_s8x4(va0.x * inv_a, va0.y * inv_a, va0.z * inv_a, va0.w * inv_a);
            aq[m][s][1] = q32_pack_s8x4(vb0.x * inv_b, vb0.y * inv_b, vb0.z * inv_b, vb0.w * inv_b);
            aq[m][s][2] = q32_pack_s8x4(va1.x * inv_a, va1.y * inv_a, va1.z * inv_a, va1.w * inv_a);
            aq[m][s][3] = q32_pack_s8x4(vb1.x * inv_b, vb1.y * inv_b, vb1.z * inv_b, vb1.w * inv_b);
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
            const int64_t b_row = b0 + kr;
            const int32_t pb = (b_row < b_lim) ? page_table[b_row] : -1;
            const bool valid_k = (pb >= 0);
            const uint32_t* kbase32 = valid_k
                ? reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(pooled) + (size_t) pb * IDX_DIM)
                : nullptr;
            float4 kv0[4], kv1[4];
            float amax_k = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                kv0[s] = valid_k ? strata::kernels::e4m3x4_to_f4_dev(kbase32[8 * s + kq])     : make_float4(0.f, 0.f, 0.f, 0.f);
                kv1[s] = valid_k ? strata::kernels::e4m3x4_to_f4_dev(kbase32[8 * s + 4 + kq]) : make_float4(0.f, 0.f, 0.f, 0.f);
                amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv0[s].x), fabsf(kv0[s].y)), fmaxf(fabsf(kv0[s].z), fabsf(kv0[s].w))));
                amax_k = fmaxf(amax_k, fmaxf(fmaxf(fabsf(kv1[s].x), fabsf(kv1[s].y)), fmaxf(fabsf(kv1[s].z), fabsf(kv1[s].w))));
            }
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 1));
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, 2));
            const bool ok_k = (amax_k > 1e-35f) && isfinite(amax_k);
            const float inv_k = ok_k ? (127.0f / amax_k) : 0.0f;
            if (kq == 0) S.sKScale[kr] = ok_k ? (amax_k * (1.0f / 127.0f)) : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                S.u.sK[kr][(8 * s + kq) ^ kswz]     = q32_pack_s8x4(kv0[s].x * inv_k, kv0[s].y * inv_k, kv0[s].z * inv_k, kv0[s].w * inv_k);
                S.u.sK[kr][(8 * s + 4 + kq) ^ kswz] = q32_pack_s8x4(kv1[s].x * inv_k, kv1[s].y * inv_k, kv1[s].z * inv_k, kv1[s].w * inv_k);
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
                q32_mma_s8_k32(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                q32_mma_s8_k32(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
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

bool try_launch_q32_paged_fp8(const float* pooled, const float* dead, const int32_t* page_table,
                              const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                              int64_t reach, float* scores, cudaStream_t st) {
    if (nq < 16 || nq > 65535LL * Q32_QT || reach <= 0 || max_blocks <= 0 || page_table == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(q_idx) & 15u) != 0 || (reinterpret_cast<uintptr_t>(pooled) & 3u) != 0) return false;
    const int64_t per_q32 = (int64_t) Q32_NB * Q32_ITER;
    const int64_t btiles_q32 = (reach + per_q32 - 1) / per_q32;
    if (btiles_q32 <= 0 || btiles_q32 > 65535) return false;
    static const int q4_on = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        return (v != nullptr && v[0] == '0') ? 0 : 1;
    }();
    if (!q4_on) return false;
    static const int i8_env = [] {
        const char* v = std::getenv("STRATA_QWEN4_QSA_IDX_I8");
        if (v == nullptr || v[0] == '\0') return -1;
        return (v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    static const int q32_env = [] {
        const char* v = std::getenv("STRATA_QWEN4_QSA_IDX_Q32");
        if (v == nullptr || v[0] == '\0') return -1;
        return (v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (i8_env == 0 && q32_env == 0) return false;
    int dev = 0;
    static std::atomic<int> dev_cc[64];
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int cc = dev_cc[dev].load(std::memory_order_acquire);
    if (cc == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc = maj * 10 + min;
        dev_cc[dev].store(cc, std::memory_order_release);
    }
    if (cc < 80) return false;
    const bool want_fp8 = (cc >= 89) && (q32_env == 1 || (q32_env < 0 && i8_env != 1));
    const bool want_i8 = !want_fp8 && (i8_env == 1 || (i8_env < 0 && q32_env != 1));
    const dim3 grid((unsigned) ((nq + Q32_QT - 1) / Q32_QT), (unsigned) btiles_q32);
    if (want_fp8) {
        static std::atomic<int> fp8_ok[64];
        int ok = fp8_ok[dev].load(std::memory_order_acquire);
        if (ok == 0) {
            cudaFuncAttributes fa{};
            const bool bin_ok = cudaFuncGetAttributes(&fa, block_scores_tc_q32_fp8_paged_kernel) == cudaSuccess && fa.binaryVersion >= 89;
            cudaGetLastError();
            if (bin_ok) {
                cudaFuncSetAttribute(block_scores_tc_q32_fp8_paged_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            ok = bin_ok ? 1 : -1;
            fp8_ok[dev].store(ok, std::memory_order_release);
        }
        if (ok > 0) {
            block_scores_tc_q32_fp8_paged_kernel<<<grid, 128, 0, st>>>(pooled, page_table, q_idx, steps, nq, max_blocks, reach, scores);
            if (dead != nullptr) {
                strata::kernels::block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_paged_fp8 (q32_fp8): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    if (want_i8 || (i8_env != 0 && cc >= 80)) {
        static std::atomic<int> i8_ok[64];
        int ok = i8_ok[dev].load(std::memory_order_acquire);
        if (ok == 0) {
            cudaFuncAttributes fa{};
            const bool bin_ok = cudaFuncGetAttributes(&fa, block_scores_tc_q32_i8_paged_kernel) == cudaSuccess && fa.binaryVersion >= 80;
            cudaGetLastError();
            if (bin_ok) {
                cudaFuncSetAttribute(block_scores_tc_q32_i8_paged_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
            }
            ok = bin_ok ? 1 : -1;
            i8_ok[dev].store(ok, std::memory_order_release);
        }
        if (ok > 0) {
            block_scores_tc_q32_i8_paged_kernel<<<grid, 128, 0, st>>>(pooled, page_table, q_idx, steps, nq, max_blocks, reach, scores);
            if (dead != nullptr) {
                strata::kernels::block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_paged_fp8 (q32_i8): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }
    return false;
}

}  // namespace

bool qsa_select_try_idx_gather_paged_fp8(float* dst_linear, const float* pooled_arena, const int32_t* page_table,
                                         int64_t n_completed, const float* dead, void* stream) {
    if (!qsa_idx_fp8_is_pooled(pooled_arena)) return false;
    const int64_t total_rows = dead != nullptr ? (n_completed + 1) : n_completed;
    const unsigned gx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (total_rows + 7) / 8));
    b2_idx_gather_paged_fp8_kernel<<<gx, 256, 0, (cudaStream_t) stream>>>(dst_linear, pooled_arena, page_table,
                                                                          n_completed, dead);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_idx_gather_paged_fp8: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_try_block_scores_paged_fp8(const float* pooled, const float* dead, const int32_t* page_table,
                                           const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                           const kernels::QsaShapes&, float* scores, void* stream,
                                           int64_t active_blocks, bool rows_env, bool early_exit) {
    if (!qsa_idx_fp8_is_pooled(pooled)) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (try_launch_q32_paged_fp8(pooled, dead, page_table, q_idx, steps, nq, max_blocks, reach, scores, st)) {
        return true;
    }
    const unsigned bx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (reach + SCORE_WARPS - 1) / SCORE_WARPS));
    if (rows_env && nq <= 4 && active_blocks <= 0) {
        const int n = (int) nq;
        if (n == 1) b2_block_scores_rows_paged_fp8_kernel<1><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
        else if (n == 2) b2_block_scores_rows_paged_fp8_kernel<2><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
        else if (n == 3) b2_block_scores_rows_paged_fp8_kernel<3><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
        else b2_block_scores_rows_paged_fp8_kernel<4><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
    } else {
        for (int64_t q0 = 0; q0 < nq; q0 += MQ) {
            const int chunk = (int) std::min<int64_t>(MQ, nq - q0);
            b2_block_scores_multi_paged_fp8_kernel<<<bx, SCORE_WARPS * 32, 0, st>>>(
                pooled, dead, page_table, q_idx + (size_t) q0 * IDX_HEADS * IDX_DIM,
                steps + (size_t) q0 * kStepCount, chunk, max_blocks, scores + (size_t) q0 * max_blocks, early_exit);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_paged_fp8: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_try_block_scores_slot_groups_paged_fp8(const kernels::QsaScoreGroups& groups,
                                                       const kernels::QsaScorePageTables& pts,
                                                       const float* q_idx, const int32_t* steps, int64_t max_blocks,
                                                       const kernels::QsaShapes&, float* scores, void* stream,
                                                       bool rows_env, bool early_exit) {
    bool any_fp8 = false, any_fp32 = false;
    int max_ntok = 0;
    for (int g = 0; g < groups.ng; ++g) {
        if (groups.ntok[g] < 1 || groups.ntok[g] > MQ || !groups.pooled[g] || !groups.dead[g]) return false;
        if (groups.ntok[g] > max_ntok) max_ntok = groups.ntok[g];
        if (qsa_idx_fp8_is_pooled(groups.pooled[g])) any_fp8 = true;
        else any_fp32 = true;
    }
    if (!any_fp8) return false;
    if (any_fp32) {
        std::fprintf(stderr, "qsa_block_scores_slot_groups_paged: mixed FP8/FP32 idx_pooled in one launch\n");
        std::exit(1);
    }
    const unsigned bx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS));
    const dim3 grid(bx, (unsigned) groups.ng);
    const cudaStream_t st = (cudaStream_t) stream;
    if (rows_env && max_ntok <= 4) {
        if (max_ntok == 1) b2_block_scores_slot_groups_rows_paged_fp8_kernel<1><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 2) b2_block_scores_slot_groups_rows_paged_fp8_kernel<2><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 3) b2_block_scores_slot_groups_rows_paged_fp8_kernel<3><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
        else b2_block_scores_slot_groups_rows_paged_fp8_kernel<4><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
    } else {
        b2_block_scores_slot_groups_multi_paged_fp8_kernel<<<grid, SCORE_WARPS * 32, 0, st>>>(
            groups, pts, q_idx, steps, max_blocks, scores, early_exit);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slot_groups_paged_fp8: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_try_block_scores_slots_paged_fp8(const float* const* pooled, const float* const* dead,
                                                 const int32_t* const* page_tables, const float* q_idx,
                                                 const int32_t* steps, int64_t nq, int64_t max_blocks,
                                                 const kernels::QsaShapes&, float* scores, void* stream,
                                                 bool early_exit) {
    bool any_fp8 = false, any_fp32 = false;
    B2Fp8SlotKeys keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
        keys.pt[z] = page_tables != nullptr ? page_tables[z] : nullptr;
        if (qsa_idx_fp8_is_pooled(pooled[z])) any_fp8 = true;
        else any_fp32 = true;
    }
    if (!any_fp8) return false;
    if (any_fp32) {
        std::fprintf(stderr, "qsa_block_scores_slots_paged: mixed FP8/FP32 idx_pooled in one launch\n");
        std::exit(1);
    }
    b2_block_scores_slots_paged_fp8_kernel<<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
        keys, q_idx, steps, max_blocks, scores, early_exit);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slots_paged_fp8: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_try_block_scores_rows_paged_fp8(const kernels::QsaScoreRows& rows, const int32_t* const* page_tables,
                                                const float* q_idx, const int32_t* steps, int64_t nq,
                                                int64_t max_blocks, const kernels::QsaShapes&, float* scores,
                                                void* stream, bool early_exit) {
    bool any_fp8 = false, any_fp32 = false;
    B2Fp8RowPts rpts{};
    for (int i = 0; i < (int) nq; ++i) {
        rpts.pt[i] = page_tables != nullptr ? page_tables[i] : nullptr;
        if (qsa_idx_fp8_is_pooled(rows.pooled[i])) any_fp8 = true;
        else any_fp32 = true;
    }
    if (!any_fp8) return false;
    if (any_fp32) {
        std::fprintf(stderr, "qsa_block_scores_rows_paged: mixed FP8/FP32 idx_pooled in one launch\n");
        std::exit(1);
    }
    b2_block_scores_multi_paged_fp8_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
        nullptr, nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early_exit, rows, rpts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows_paged_fp8: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_select_try_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                 int64_t nq, int64_t max_blocks, const kernels::QsaShapes& s, float* scores,
                                 void* stream, int64_t active_blocks) {
    if (!kernels::agx_any_select_score_flag_on()) return false;
    const bool fp8 = decode_env::qsa_idx_fp8() && qsa_idx_fp8_is_pooled(pooled);
    const bool fp16 = !fp8 && decode_env::qsa_idx_fp16();
    if (!fp8 && !fp16) return false;
    kernels::qsa_block_scores_agx(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream,
                                  active_blocks, fp16, nullptr, fp8, false);
    return true;
}

bool qsa_select_try_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                               const kernels::QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    if (!kernels::agx_any_select_topk_flag_on()) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    if (decode_env::qsa_tp_score1_i8() && kernels::try_tp_f16_topk(scores, steps, nq, max_blocks, cap, s, ids, st)) {
        return true;
    }
    if (decode_env::qsa_topk_reg_nospill()) {
        kernels::qsa_block_topk_agx(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
        return true;
    }
    return false;
}

bool qsa_select_try_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks,
                                  void* scratch, uint64_t scratch_bytes, void* stream) {
    if (!decode_env::qsa_tp_score1_i8()) return false;
    const bool fp8 = decode_env::qsa_idx_fp8() && qsa_idx_fp8_is_pooled(pooled);
    const bool fp16 = !fp8 && decode_env::qsa_idx_fp16();
    return kernels::qsa_two_pass_keys_agx(pooled, n_blocks, nq_cap, max_blocks, scratch, scratch_bytes, stream, fp16, fp8);
}

bool qsa_select_try_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx,
                                          const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks,
                                          const kernels::QsaShapes& s, float* scores, void* scratch,
                                          uint64_t scratch_bytes, void* stream, int64_t active_blocks) {
    if (!decode_env::qsa_tp_score1_i8()) return false;
    const bool fp8 = decode_env::qsa_idx_fp8() && qsa_idx_fp8_is_pooled(pooled);
    const bool fp16 = !fp8 && decode_env::qsa_idx_fp16();
    return kernels::qsa_block_scores_two_pass_agx(pooled, dead, q_idx, steps, nq, nq_cap, max_blocks, s, scores,
                                                  scratch, scratch_bytes, stream, active_blocks, fp16, fp8);
}

}  // namespace strata::agx

#endif  // STRATA_AGX_EXT
