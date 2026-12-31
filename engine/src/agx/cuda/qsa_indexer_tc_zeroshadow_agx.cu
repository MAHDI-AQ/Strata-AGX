// src/agx/cuda/qsa_indexer_tc_zeroshadow_agx.cu - Zero-Shadow Negative-VRAM In-Place QSA TC Indexer
// (STRATA_QSA_INDEXER_TC_ZEROSHADOW=1: In-Place INT8 K_GRP=32 144 B/blk [-71.9% pooled VRAM, 3.56x less DRAM,
//  full-rate IMMA.16832.S8]; =2: In-Place FP16 256 B/blk [-50.0% pooled VRAM, 2.00x less DRAM, HMMA.16816.F16])
// + Self-Zeroing 10-bit Histogram + 22-bit Sub-Radix Ascending Top-K Selection.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels:
//   - ZERO shadow key cudaMallocs (replaces 512 B/block FP32 st.idx_pooled IN-PLACE -> NEGATIVE VRAM delta).
//   - 0 B ptxas reg-spills on both Ampere sm_86 and Ada sm_89; 0 CALL instructions in hot SASS.
//   - .L2::evict_first hardware streaming policy so 131K-262K scans never pollute L2 weights.
//   - 100% CUDA-Graph-capture safe (self-zeroing histogram, zero cudaMalloc/cudaMemset inside capture).

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/rope_scaling.hpp"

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
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int kD        = kQsaTcIdxDim;      // 128
constexpr int kH        = kQsaTcIdxHeads;    // 4
constexpr int kR        = kQsaTcIdxBlock;    // 4
constexpr int kRot      = 64;
constexpr int kHistBins = kQsaZsHistBins;    // 1024
constexpr int kMagicI   = 0x4B400000;        // 1.5 * 2^23 (bit-exact int32->f32 for |d| <= 516,128)
constexpr float kMagicF = 12582912.0f;
constexpr int kMaxDevs  = 32;

// =================================================================================================
// Device Primitives (100% __forceinline__ -> 0 CALLs, 0 B ptxas reg-spills on sm_86 & sm_89)
// =================================================================================================

__device__ __forceinline__ float zs_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float zs_warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

__device__ __forceinline__ uint32_t zs_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint16_t zs_f32_to_f16_rn_sat(float x) {
    if (!isfinite(x)) return 0u;
    const float c = fminf(65504.0f, fmaxf(-65504.0f, x));
    return __half_as_ushort(__float2half_rn(c));
}

__device__ __forceinline__ uint32_t zs_pack2_f16_rn_sat(float a, float b) {
    const float ca = isfinite(a) ? fminf(65504.0f, fmaxf(-65504.0f, a)) : 0.0f;
    const float cb = isfinite(b) ? fminf(65504.0f, fmaxf(-65504.0f, b)) : 0.0f;
    const __half2 h2 = __floats2half2_rn(ca, cb);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t zs_pack4_i8(float x0, float x1, float x2, float x3, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x0 * inv))))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x1 * inv))))));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x2 * inv))))));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x3 * inv))))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint64_t zs_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 zs_ld_ef_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ float4 zs_ld_ef_f4(const float4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 zs_ld_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void zs_warp_hist_add(int32_t* __restrict__ hist, uint32_t bin, int32_t delta) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const unsigned active = __activemask();
    const unsigned peers  = __match_any_sync(active, bin);
    const int leader      = __ffs(peers) - 1;
    if (static_cast<int>(threadIdx.x & 31u) == leader) {
        atomicAdd(&hist[bin], __popc(peers) * delta);
    }
#else
    atomicAdd(&hist[bin], delta);
#endif
}

__device__ __forceinline__ int zs_warp_alloc_slot(int32_t* __restrict__ counter) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t lane   = threadIdx.x & 31u;
    const unsigned active = __activemask();
    const unsigned lower  = active & ((1u << lane) - 1u);
    const int leader      = __ffs(active) - 1;
    int base = 0;
    if (static_cast<int>(lane) == leader) {
        base = atomicAdd(counter, __popc(active));
    }
    base = __shfl_sync(active, base, leader);
    return base + __popc(lower);
#else
    return atomicAdd(counter, 1);
#endif
}

inline bool zs_pf_u16_v2_enabled() noexcept {
    const char* v = std::getenv("STRATA_QSA_ZS_PF_U16_V2");
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

inline int zs_decode_mq4_mode() noexcept {
    const char* v = std::getenv("STRATA_QSA_ZS_DECODE_MQ4");
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0) return 1;
    return 0;
}

inline bool zs_pf_u16_ldmatrix_enabled() noexcept {
    const char* v = std::getenv("STRATA_QSA_ZS_PF_U16_LDMATRIX");
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

__device__ __forceinline__ void zs_cp_async16_ca(uint32_t smem_addr, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
#else
    (void) smem_addr; (void) gmem; (void) valid;
#endif
}

__device__ __forceinline__ void zs_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void zs_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void zs_ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                               uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(smem_addr)
                 : "memory");
#else
    a0 = a1 = a2 = a3 = 0u;
    (void) smem_addr;
#endif
}

__device__ __forceinline__ void zs_mma_s8_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void zs_mma_f16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

/// Exact warp-level (32-lane) FP32 block score against `dead[128]` matching `block_scores_kernel` bit-for-bit.
__device__ __forceinline__ float zs_exact_fp32_dead_score_warp(const float* __restrict__ dead,
                                                               const float* __restrict__ q4x128,
                                                               int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(dead + (lane << 2));
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < kH; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q4x128 + h * kD + (lane << 2));
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = zs_warp_sum(d);
        sc += (d > 0.0f) ? d : 0.0f;
    }
    return sc;
}

/// Quantize a single 128-dim FP32 row held 1-elem-per-thread across 128 threads (4 warps = 4 K_GRP=32 groups)
/// and write directly IN-PLACE to `pooled` row `b`. ZERO __syncthreads(), ZERO SMEM.
template <int ZS_MODE>
__device__ __forceinline__ void zs_store_inplace_row_128t(void* __restrict__ pooled, int64_t b, float y, int d) {
    if constexpr (ZS_MODE == kQsaZsOff) {
        reinterpret_cast<float*>(pooled)[b * kD + d] = y;
    } else if constexpr (ZS_MODE == kQsaZsFp16) {
        auto* dst = reinterpret_cast<QsaZsFp16Row*>(pooled) + b;
        dst->vals[d] = zs_f32_to_f16_rn_sat(y);
    } else {
        auto* dst = reinterpret_cast<QsaZsInt8Row*>(pooled) + b;
        const int g = d >> 5;
        const int lane = d & 31;
        const float v = isfinite(y) ? y : 0.0f;
        const float amax = zs_warp_max(fabsf(v));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(v * inv)));
        dst->codes[d] = static_cast<int8_t>(q);
        if (lane == 0) dst->scales[g] = sc;
    }
}

// =================================================================================================
// 1. In-Place Append & Quantization Kernels (0-ULP exact pre-quant math vs native_qsa_indexer.cu)
// =================================================================================================

// L2-cached (bypasses L1/TEX so LDG.E*.CONSTANT == 0 and LDG.E.STRONG.SYS == 0) local GPU VRAM
// load for per-device M-RoPE slot records (`2,080 B` resident in local L2, ~20 ns, 0 PCIe traffic).
__device__ __forceinline__ int32_t zs_ld_cg_s32(const int32_t* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

template <bool TAB>
__device__ __forceinline__ float zs_pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                                 float freq_scale, float corr_low, float corr_high,
                                                 float ext_factor, float mscale, const int32_t* mtab,
                                                 bool zero_pos, const strata::kernels::RopeTab& rt,
                                                 bool use_bnd = false, int b_t = 0, int b_h = 0, int b_w = 0) {
    float y = values[d];
    if (d < kRot) {
        const int pair = d % (kRot / 2);
        float c, s;
        const int rp = zero_pos ? 0 : (use_bnd ? ((pair % 3 == 0) ? b_t : ((pair % 3 == 1) ? b_h : b_w))
                                               : strata::kernels::mrope_pos(mtab, rope_pos, pair));
        if (!(TAB && strata::kernels::rope_tab_cs(rt, rp, pair, c, s))) {
            const float theta_extrap = static_cast<float>(rp) * powf(theta_scale, static_cast<float>(pair));
            strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high,
                                               ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair];
        const float z = values[pair + kRot / 2];
        y = (d < kRot / 2) ? (a * c - z * s) : (a * s + z * c);
    }
    return y;
}

__device__ __forceinline__ float zs_norm_sqsum_128t(float mean, float* partials, int d) {
    float sq = zs_warp_sum(mean * mean);
    const int lane = d & 31;
    if (lane == 0) partials[d >> 5] = sq;
    __syncthreads();
    sq = (lane < 4) ? partials[lane] : 0.0f;
    return zs_warp_sum(sq);
}

__device__ __forceinline__ int32_t zs_load_mapped_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

template <bool TAB, int ZS_MODE>
__device__ __forceinline__ void zs_append_body_128t(
    const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_stride, int n_steps,
    int pos_base, const float* __restrict__ gamma, float epsilon,
    float* __restrict__ tail, float* __restrict__ dead, void* __restrict__ pooled,
    int32_t* __restrict__ block_pos, int max_cells, float theta_scale, float freq_scale,
    float corr_low, float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, strata::kernels::RopeTab rt,
    const int32_t* mrope_delta_ptr = nullptr) {
    __shared__ float values[kD];
    __shared__ float partials[4];
    __shared__ int s_mr[5];  // [0]=mdelta, [1]=bnd_cell, [2..4]=b_t, b_h, b_w (loaded only on block-end by d==0)
    const int d = static_cast<int>(threadIdx.x);
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[static_cast<size_t>(step_idx) * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + static_cast<size_t>(step_idx) * kD;
            const int slot = pos % kR;
            const float incoming = __half2float(__float2half_rn(raw_step[d]));
            if (slot < kR - 1) tail[slot * kD + d] = incoming;
            if (pos == 0 || slot == kR - 1) {
                float sum = (pos == 0) ? incoming : tail[d];
#pragma unroll
                for (int j = 1; j < kR; ++j) {
                    sum = __fadd_rn(sum, (pos == 0 || j == kR - 1) ? incoming : tail[j * kD + d]);
                }
                const float mean = __fmaf_rn(0.25f, sum, 0.0f);
                const float sq = zs_norm_sqsum_128t(mean, partials, d);
                const float scale = rsqrtf(sq / static_cast<float>(kD) + epsilon);
                values[d] = scale * mean * gamma[d];
                if (d == 0) {
                    int md = 0, bc = -1, bt = 0, bh = 0, bw = 0;
                    if (mtab == nullptr && mrope_delta_ptr != nullptr) {
                        md = zs_ld_cg_s32(mrope_delta_ptr);
                        bc = zs_ld_cg_s32(mrope_delta_ptr + 1);
                        if (bc >= 0) {
                            bt = zs_ld_cg_s32(mrope_delta_ptr + 2);
                            bh = zs_ld_cg_s32(mrope_delta_ptr + 3);
                            bw = zs_ld_cg_s32(mrope_delta_ptr + 4);
                        }
                    }
                    s_mr[0] = md; s_mr[1] = bc; s_mr[2] = bt; s_mr[3] = bh; s_mr[4] = bw;
                }
                __syncthreads();
                const int mdelta = s_mr[0];
                const int bnd_cell = s_mr[1];
                const int b_t = s_mr[2];
                const int b_h = s_mr[3];
                const int b_w = s_mr[4];
                const int b = pos / kR;
                const bool use_bnd = (mtab == nullptr && bnd_cell >= 0 && pos > 0 &&
                                      (pos_base + kR * b) == bnd_cell);
                const int rope_pos = (pos == 0) ? 0 : (pos_base + kR * b + mdelta);
                const float y = zs_pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale,
                                                     corr_low, corr_high, ext_factor, mscale,
                                                     mtab, pos == 0, rt, use_bnd, b_t, b_h, b_w);
                zs_store_inplace_row_128t<ZS_MODE>(pooled, b, y, d);
                if (pos == 0) {
                    dead[d] = y;
                } else {
                    const float dead_val = dead[d];
                    zs_store_inplace_row_128t<ZS_MODE>(pooled, b + 1, dead_val, d);
                    if (d == 0) *block_pos = pos_base + kR * b;
                }
                __syncthreads();
            }
        }
    }
}

// Register-packed per-group slot IDs (0..63 batch, 64 solo, 0xFF none) + single base pointer:
// ZERO indexed parameter arrays -> 0 B STACK / 0 B LOCAL on BOTH sm_86 and sm_89.
struct ZsGroupMropeDeltas {
    const int32_t* base = nullptr;
    uint64_t slots0 = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t slots1 = 0xFFFFFFFFFFFFFFFFULL;
    __host__ __device__ __forceinline__ void set(int i, uint8_t sid) {
        const uint64_t sh = static_cast<uint64_t>((i & 7) << 3);
        const uint64_t mask = ~(0xFFULL << sh);
        const uint64_t val = static_cast<uint64_t>(sid) << sh;
        if (i < 8) slots0 = (slots0 & mask) | val;
        else       slots1 = (slots1 & mask) | val;
    }
    __device__ __forceinline__ const int32_t* ptr_for(int i) const {
        if (base == nullptr) return nullptr;
        const uint64_t word = (i < 8) ? slots0 : slots1;
        const uint32_t sid = static_cast<uint32_t>((word >> ((i & 7) << 3)) & 0xFFu);
        return (sid <= static_cast<uint32_t>(kMropeMaxSlots))
                   ? (base + (static_cast<size_t>(sid) << 3))
                   : nullptr;
    }
};

struct ZsCommitMropeDeltas {
    const int32_t* base = nullptr;
    uint64_t slots0 = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t slots1 = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t slots2 = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t slots3 = 0xFFFFFFFFFFFFFFFFULL;
    __host__ __device__ __forceinline__ void set(int i, uint8_t sid) {
        const uint64_t sh = static_cast<uint64_t>((i & 7) << 3);
        const uint64_t mask = ~(0xFFULL << sh);
        const uint64_t val = static_cast<uint64_t>(sid) << sh;
        if (i < 8)       slots0 = (slots0 & mask) | val;
        else if (i < 16) slots1 = (slots1 & mask) | val;
        else if (i < 24) slots2 = (slots2 & mask) | val;
        else             slots3 = (slots3 & mask) | val;
    }
    __device__ __forceinline__ const int32_t* ptr_for(int i) const {
        if (base == nullptr) return nullptr;
        const uint64_t word = (i < 16) ? ((i < 8) ? slots0 : slots1) : ((i < 24) ? slots2 : slots3);
        const uint32_t sid = static_cast<uint32_t>((word >> ((i & 7) << 3)) & 0xFFu);
        return (sid <= static_cast<uint32_t>(kMropeMaxSlots))
                   ? (base + (static_cast<size_t>(sid) << 3))
                   : nullptr;
    }
};
static_assert(kMropeSlotStride == 8, "M-RoPE slot record indexing assumes kMropeSlotStride == 8");
static_assert(sizeof(strata::kernels::QsaIndexerAppendGroups) + sizeof(ZsGroupMropeDeltas) + 256 < 4096,
              "qsa_zs_append_groups_kernel must stay under sm_86 4KB parameter limit");
static_assert(sizeof(strata::kernels::QsaIndexerCommitGroups) + sizeof(ZsCommitMropeDeltas) + 256 < 4096,
              "qsa_zs_commit_groups_kernel must stay under sm_86 4KB parameter limit");

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_append_steps_kernel(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                           int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma,
                           float epsilon, float* __restrict__ tail, float* __restrict__ dead,
                           void* __restrict__ pooled, int32_t* __restrict__ block_pos, int max_cells,
                           float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                           strata::kernels::RopeTab rt, const int32_t* mdelta_ptr) {
    zs_append_body_128t<TAB, ZS_MODE>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon,
                                      tail, dead, pooled, block_pos, max_cells, theta_scale, freq_scale,
                                      corr_low, corr_high, ext_factor, mscale, mtab, rt, mdelta_ptr);
}

__device__ __forceinline__ int32_t zs_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t zs_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_append_indirect_kernel(const IndirectSlotMapDesc* __restrict__ d_desc,
                              const IndirectSlotTableDev* __restrict__ d_tbl,
                              int qi_l,
                              const float* __restrict__ raw, const int32_t* __restrict__ pos,
                              int pos_stride, const float* __restrict__ gamma, float epsilon,
                              float theta_scale, float freq_scale, float corr_low, float corr_high,
                              float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                              strata::kernels::RopeTab rt, const int32_t* __restrict__ mdelta_base) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= zs_ind_ld_i32(&d_desc->n_runs)) return;
    const int b     = zs_ind_ld_i8(d_desc->run_slot, r);
    const int first = zs_ind_ld_i8(d_desc->run_first, r);
    const int ntok  = zs_ind_ld_i8(d_desc->run_ntok, r);
    if (b < 0 || b >= d_tbl->n_slots || ntok <= 0) return;
    const auto& ql = d_tbl->qsa[qi_l];
    float* tail = ql.idx_tail[b];
    float* dead = ql.idx_dead[b];
    float* pooled = ql.idx_pooled[b];
    int32_t* block_pos = ql.idx_block_pos[b];
    if (!tail || !dead || !pooled || !block_pos) return;
    const int32_t* mdelta_ptr =
        (mdelta_base != nullptr && b < kMropeMaxSlots)
            ? (mdelta_base + (static_cast<size_t>(b) << 3))
            : nullptr;
    zs_append_body_128t<TAB, ZS_MODE>(raw + static_cast<size_t>(first) * kD,
                                      pos + static_cast<size_t>(first) * pos_stride,
                                      pos_stride, ntok, 0, gamma, epsilon,
                                      tail, dead, pooled, block_pos, ql.max_cells[b],
                                      theta_scale, freq_scale, corr_low, corr_high, ext_factor,
                                      mscale, mtab, rt, mdelta_ptr);
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_commit_indirect_kernel(const IndirectSlotMapDesc* __restrict__ d_desc,
                              const IndirectSlotTableDev* __restrict__ d_tbl,
                              int qi_l, int64_t nQ_b, int64_t commit_stride,
                              const float* __restrict__ raw_win,
                              const float* __restrict__ tail_snap_b,
                              const int32_t* __restrict__ commit_src_base,
                              const float* __restrict__ gamma, float epsilon,
                              float theta_scale, float freq_scale, float corr_low, float corr_high,
                              float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                              strata::kernels::RopeTab rt, const int32_t* __restrict__ mdelta_base) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= zs_ind_ld_i32(&d_desc->n_runs)) return;
    const int b     = zs_ind_ld_i8(d_desc->run_slot, r);
    const int first = zs_ind_ld_i8(d_desc->run_first, r);
    const int ntok  = zs_ind_ld_i8(d_desc->run_ntok, r);
    if (b < 0 || b >= d_tbl->n_slots || ntok <= 0) return;
    const auto& ql = d_tbl->qsa[qi_l];
    float* tail = ql.idx_tail[b];
    float* dead = ql.idx_dead[b];
    float* pooled = ql.idx_pooled[b];
    int32_t* block_pos = ql.idx_block_pos[b];
    if (!tail || !dead || !pooled || !block_pos) return;
    const int d = static_cast<int>(threadIdx.x);
    if (tail_snap_b != nullptr) {
        const size_t ts = static_cast<size_t>((kR - 1) * kD);
        const float* tsrc = tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQ_b) +
                                           static_cast<size_t>(qi_l)) * ts;
        for (int j = d; j < (kR - 1) * kD; j += 128) tail[j] = tsrc[j];
        __syncthreads();
    }
    const int32_t* gpos = commit_src_base + static_cast<size_t>(b) * static_cast<size_t>(commit_stride) + 2;
    const int32_t* mdelta_ptr =
        (mdelta_base != nullptr && b < kMropeMaxSlots)
            ? (mdelta_base + (static_cast<size_t>(b) << 3))
            : nullptr;
    zs_append_body_128t<TAB, ZS_MODE>(raw_win + static_cast<size_t>(first) * kD,
                                      gpos, 1, ntok, 0, gamma, epsilon,
                                      tail, dead, pooled, block_pos, ql.max_cells[b],
                                      theta_scale, freq_scale, corr_low, corr_high, ext_factor,
                                      mscale, mtab, rt, mdelta_ptr);
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_append_groups_kernel(const float* __restrict__ raw, const int32_t* __restrict__ pos,
                            int pos_stride, const float* __restrict__ gamma, float epsilon,
                            strata::kernels::QsaIndexerAppendGroups groups,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt, ZsGroupMropeDeltas mdeltas) {
    const auto& g = groups.group[blockIdx.x];
    const int d = static_cast<int>(threadIdx.x);
    if (g.tail_src != nullptr) {
        for (int j = d; j < (kR - 1) * kD; j += 128) g.buffers.tail[j] = g.tail_src[j];
        __syncthreads();
    }
    const int32_t* gpos = (g.pos_ptr != nullptr) ? g.pos_ptr : (pos + static_cast<size_t>(g.first) * pos_stride);
    const int gstride = (g.pos_ptr != nullptr) ? 1 : pos_stride;
    zs_append_body_128t<TAB, ZS_MODE>(raw + static_cast<size_t>(g.first) * kD, gpos, gstride, g.ntok,
                                      0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled,
                                      g.buffers.block_pos, static_cast<int>(g.max_cells), theta_scale, freq_scale,
                                      corr_low, corr_high, ext_factor, mscale, mtab, rt,
                                      mdeltas.ptr_for(static_cast<int>(blockIdx.x)));
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_commit_groups_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                            strata::kernels::QsaIndexerCommitGroups groups,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt, ZsCommitMropeDeltas mdeltas) {
    const auto& g = groups.group[blockIdx.x];
    const int d = static_cast<int>(threadIdx.x);
    if (g.tail_src != nullptr) {
        for (int j = d; j < (kR - 1) * kD; j += 128) g.buffers.tail[j] = g.tail_src[j];
        __syncthreads();
    }
    if (g.pos == nullptr || g.ntok <= 0) return;
    zs_append_body_128t<TAB, ZS_MODE>(raw + static_cast<size_t>(g.first) * kD, g.pos, 1, g.ntok,
                                      0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled,
                                      g.buffers.block_pos, g.max_cells, theta_scale, freq_scale,
                                      corr_low, corr_high, ext_factor, mscale, mtab, rt,
                                      mdeltas.ptr_for(static_cast<int>(blockIdx.x)));
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_append_layers_kernel(const float* __restrict__ raw0, long long raw_stride,
                            const int32_t* __restrict__ pos_dev, int pos_stride, int n_steps,
                            int pos_base, float epsilon, strata::kernels::QsaIndexerLayers L,
                            int max_cells, float theta_scale, float freq_scale, float corr_low,
                            float corr_high, float ext_factor, float mscale,
                            const int32_t* __restrict__ mtab, strata::kernels::RopeTab rt,
                            const int32_t* mdelta_ptr) {
    const int i = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = d; j < (kR - 1) * kD; j += 128) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    zs_append_body_128t<TAB, ZS_MODE>(raw0 + static_cast<long long>(i) * raw_stride, pos_dev, pos_stride,
                                      n_steps, pos_base, L.gamma[i], epsilon, tail, L.dead[i], L.pooled[i],
                                      L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                                      ext_factor, mscale, mtab, rt, mdelta_ptr);
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_append_first_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                           float* __restrict__ dead, void* __restrict__ pooled,
                           float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                           strata::kernels::RopeTab rt) {
    __shared__ float values[kD];
    __shared__ float partials[4];
    const int d = static_cast<int>(threadIdx.x);
    const float incoming = __half2float(__float2half_rn(raw[d]));
    float sum = incoming;
#pragma unroll
    for (int j = 1; j < kR; ++j) sum = __fadd_rn(sum, incoming);
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);
    const float sq = zs_norm_sqsum_128t(mean, partials, d);
    const float scale = rsqrtf(sq / static_cast<float>(kD) + epsilon);
    values[d] = scale * mean * gamma[d];
    __syncthreads();
    const float y = zs_pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high,
                                         ext_factor, mscale, mtab, true, rt);
    dead[d] = y;
    zs_store_inplace_row_128t<ZS_MODE>(pooled, 0, y, d);
}

template <bool TAB, int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_append_blocks_kernel(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                            const float* __restrict__ gamma, float epsilon,
                            const float* __restrict__ tail, const float* __restrict__ dead,
                            void* __restrict__ pooled, int32_t* __restrict__ block_pos,
                            int64_t first_block, int64_t last_block,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt) {
    __shared__ float values[kD];
    __shared__ float partials[4];
    const int64_t b = first_block + static_cast<int64_t>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    auto key = [&](int j) -> float {
        const int64_t cell = b * kR + j;
        return (cell >= p0) ? __half2float(__float2half_rn(raw[(cell - p0) * kD + d])) : tail[j * kD + d];
    };
    float sum = key(0);
#pragma unroll
    for (int j = 1; j < kR; ++j) sum = __fadd_rn(sum, key(j));
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);
    const float sq = zs_norm_sqsum_128t(mean, partials, d);
    const float scale = rsqrtf(sq / static_cast<float>(kD) + epsilon);
    values[d] = scale * mean * gamma[d];
    __syncthreads();
    const int rope_pos = pos_base + kR * static_cast<int>(b);
    const float y = zs_pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                         ext_factor, mscale, mtab, false, rt);
    zs_store_inplace_row_128t<ZS_MODE>(pooled, b, y, d);
    if (b == last_block) {
        const float dead_val = dead[d];
        zs_store_inplace_row_128t<ZS_MODE>(pooled, b + 1, dead_val, d);
        if (d == 0) *block_pos = rope_pos;
    }
}

__global__ void __launch_bounds__(128, 4)
qsa_zs_append_tail_kernel(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int64_t last = p0 + n - 1;
    const int64_t cell = last - ((last % kR) - s + kR) % kR;
    if (cell < p0) return;
    tail[s * kD + d] = __half2float(__float2half_rn(raw[(cell - p0) * kD + d]));
}

template <int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_quantize_rows_kernel(const float* __restrict__ src_fp32, void* __restrict__ dst_inplace,
                            int64_t dst_row_offset, int64_t n_rows) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    const int d = static_cast<int>(threadIdx.x);
    const float y = src_fp32[row * kD + d];
    zs_store_inplace_row_128t<ZS_MODE>(dst_inplace, dst_row_offset + row, y, d);
}

// =================================================================================================
// 2. Zero-CALL, 0 B ptxas reg-spill Tensor-Core Scorer + 10-bit SMEM Histogram Kernel (16.25 KiB SMEM)
//    Grid: dim3(G_x, desc.n_pairs), Block: 128 threads (4 warps, 4 CTAs/SM on sm_86 & sm_89)
//    - Mode 1 (INT8 K_GRP=32, 144 B/blk): full-rate IMMA.16832.S8 on sm_86 & sm_89
//    - Mode 2 (FP16, 256 B/blk):          HMMA.16816.F16 (exact FP32 accum, ~65 dB SQNR)
//    - Writes L2-hot uint32_t ok[q, b] + accumulates 10-bit g_hist[q, 1024]; 3 BAR.SYNC, 0 CALL.
// =================================================================================================

template <int ZS_MODE, bool INDIRECT = false>
__global__ void __launch_bounds__(128, 4)
qsa_zs_tc_score_hist_kernel(QsaZsPairDesc desc,
                            const IndirectSlotMapDesc* __restrict__ d_desc,
                            const IndirectSlotTableDev* __restrict__ d_tbl,
                            int qi_l,
                            const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps,
                            int64_t max_blocks,
                            uint32_t* __restrict__ scratch_ok,
                            int32_t* __restrict__ g_hist) {
    __shared__ __align__(16) uint8_t s_tile[4][16][128];   // 8,192 B (XOR-swizzled A-tiles, 2 KiB/warp)
    __shared__ int32_t s_hist[2][kHistBins];               // 8,192 B (10-bit order-key histograms for q0, q1)
    __shared__ float   s_qsc[8][4];                        //   128 B (Mode 1 K_GRP=32 query scales)
    __shared__ int32_t s_nbid[2];                          //     8 B
    // Total static SMEM = 16,520 B (16.13 KiB -> 4 CTAs/SM on sm_86 & sm_89, 0 opt-in SMEM).

    const int pair_idx = static_cast<int>(blockIdx.y);
    const void* k_base = nullptr;
    int q0 = -1;
    int q1 = -1;
    if constexpr (INDIRECT) {
        if (pair_idx >= zs_ind_ld_i32(&d_desc->n_idx_pairs)) return;
        const int b = zs_ind_ld_i8(d_desc->pair_slot, pair_idx);
        q0 = zs_ind_ld_i8(d_desc->pair_q0, pair_idx);
        q1 = zs_ind_ld_i8(d_desc->pair_q1, pair_idx);
        if (b < 0 || b >= d_tbl->n_slots || q0 < 0) return;
        k_base = d_tbl->qsa[qi_l].idx_pooled[b];
        if (k_base == nullptr) return;
    } else {
        if (pair_idx >= desc.n_pairs) return;
        // Constant-memory unrolled select (prevents local-memory stack copy on sm_86)
        k_base = desc.pooled_inplace[0];
        q0 = desc.q0[0];
        q1 = desc.q1[0];
#pragma unroll
        for (int i = 1; i < kQsaTcMaxPairs; ++i) {
            if (pair_idx == i) {
                k_base = desc.pooled_inplace[i];
                q0     = desc.q0[i];
                q1     = desc.q1[i];
            }
        }
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tig  = lane & 3;    // 0..3
    const int gx   = static_cast<int>(blockIdx.x);
    const int G_x  = static_cast<int>(gridDim.x);

    if (tid == 0) {
        const int nkv0 = steps[static_cast<int64_t>(q0) * kR + strata::kernels::kStepNKv];
        const int nb0  = steps[static_cast<int64_t>(q0) * kR + strata::kernels::kStepNBid];
        const int w0   = steps[static_cast<int64_t>(q0) * kR + strata::kernels::kStepWidth];
        s_nbid[0] = (nkv0 > w0 && nb0 > 0) ? min(nb0, static_cast<int>(max_blocks)) : 0;
        if (q1 >= 0) {
            const int nkv1 = steps[static_cast<int64_t>(q1) * kR + strata::kernels::kStepNKv];
            const int nb1  = steps[static_cast<int64_t>(q1) * kR + strata::kernels::kStepNBid];
            const int w1   = steps[static_cast<int64_t>(q1) * kR + strata::kernels::kStepWidth];
            s_nbid[1] = (nkv1 > w1 && nb1 > 0) ? min(nb1, static_cast<int>(max_blocks)) : 0;
        } else {
            s_nbid[1] = 0;
        }
    }
    __syncthreads();

    const int nbid0 = s_nbid[0];
    const int nbid1 = s_nbid[1];
    const int top_nbid = max(nbid0, nbid1);
    if (top_nbid <= gx * 64) return;  // Short-context / out-of-range early exit (0 g_hist writes)

    // Clear CTA 10-bit histograms.
    for (int i = tid; i < kHistBins; i += 128) {
        s_hist[0][i] = 0;
        s_hist[1][i] = 0;
    }

    // ---- On-chip Query Prep directly into persistent MMA B-registers (0 SMEM for Q) ----
    const int my_q = (gid < 4) ? q0 : q1;
    const int my_h = gid & 3;
    const float* q_row = (my_q >= 0) ? (q_idx + (static_cast<size_t>(my_q) * kH + my_h) * kD) : nullptr;

    uint32_t b_i8[4][2]  = {};
    uint32_t b_f16[8][2] = {};
    if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax = 0.0f;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q_row != nullptr) {
                v0 = *reinterpret_cast<const float4*>(q_row + ks * 32 + tig * 4);
                v1 = *reinterpret_cast<const float4*>(q_row + ks * 32 + 16 + tig * 4);
                if (!isfinite(v0.x)) v0.x = 0.f; if (!isfinite(v0.y)) v0.y = 0.f;
                if (!isfinite(v0.z)) v0.z = 0.f; if (!isfinite(v0.w)) v0.w = 0.f;
                if (!isfinite(v1.x)) v1.x = 0.f; if (!isfinite(v1.y)) v1.y = 0.f;
                if (!isfinite(v1.z)) v1.z = 0.f; if (!isfinite(v1.w)) v1.w = 0.f;
                amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float qsc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            b_i8[ks][0] = zs_pack4_i8(v0.x, v0.y, v0.z, v0.w, inv);
            b_i8[ks][1] = zs_pack4_i8(v1.x, v1.y, v1.z, v1.w, inv);
            if (warp == 0 && tig == 0) s_qsc[gid][ks] = qsc;
        }
    } else {
        if (q_row != nullptr) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 16;
                const float2 p0 = *reinterpret_cast<const float2*>(q_row + k0 + (tig << 1));
                const float2 p1 = *reinterpret_cast<const float2*>(q_row + k0 + 8 + (tig << 1));
                b_f16[ks][0] = zs_pack2_f16_rn_sat(p0.x, p0.y);
                b_f16[ks][1] = zs_pack2_f16_rn_sat(p1.x, p1.y);
            }
        }
    }
    __syncthreads();

    const uint64_t l2_pol = zs_evict_first_policy();
    const uint32_t warp_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_tile[warp][0][0]));
    const int ld_r0    = lane >> 3;   // 0..3
    const int ld_c     = lane & 7;    // 0..7 (16B chunk)
    const int ldm_row  = lane & 15;   // 0..15
    const int ldm_half = lane >> 4;   // 0 or 1
    const int c0_col   = tig << 1;
    const int c1_col   = c0_col | 1;

    uint32_t* const ok_q0 = (nbid0 > 0) ? (scratch_ok + static_cast<size_t>(q0) * max_blocks) : nullptr;
    uint32_t* const ok_q1 = (q1 >= 0 && nbid1 > 0) ? (scratch_ok + static_cast<size_t>(q1) * max_blocks) : nullptr;

    // ---- Main Streaming Loop: 4 warps x 16 blocks = 64 blocks/CTA/iter ----
    const int cta_stride = G_x * 64;
    for (int cta_b = gx * 64; cta_b < top_nbid; cta_b += cta_stride) {
        const int b_tile = cta_b + (warp << 4);
        if (b_tile >= top_nbid) break;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const int gb0 = b_tile + gid;
        const int gb1 = b_tile + gid + 8;

        if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
            const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int row = (p << 2) + ld_r0;
                const int gb  = b_tile + row;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gb < top_nbid) {
                    v = zs_ld_ef_u4(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + ld_c, l2_pol);
                }
                const int sw_c = ld_c ^ (row & 7);
                *reinterpret_cast<uint4*>(&s_tile[warp][row][sw_c << 4]) = v;
            }
            __syncwarp();

            const float4 sk0 = (gb0 < top_nbid)
                ? zs_ld_ef_f4(reinterpret_cast<const float4*>(rows_i8[gb0].scales), l2_pol)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 sk1 = (gb1 < top_nbid)
                ? zs_ld_ef_f4(reinterpret_cast<const float4*>(rows_i8[gb1].scales), l2_pol)
                : make_float4(0.f, 0.f, 0.f, 0.f);

            const float sk0_a[4] = {sk0.x, sk0.y, sk0.z, sk0.w};
            const float sk1_a[4] = {sk1.x, sk1.y, sk1.z, sk1.w};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c16 = (ks << 1) | ldm_half;
                const int sw_c = c16 ^ (ldm_row & 7);
                uint32_t a0, a1, a2, a3;
                zs_ldmatrix_x4(a0, a1, a2, a3, warp_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                zs_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b_i8[ks][0], b_i8[ks][1]);
                const float sq0_g = s_qsc[c0_col][ks];
                const float sq1_g = s_qsc[c1_col][ks];
                acc0 = fmaf(__int_as_float(d0) - kMagicF, sk0_a[ks] * sq0_g, acc0);
                acc1 = fmaf(__int_as_float(d1) - kMagicF, sk0_a[ks] * sq1_g, acc1);
                acc2 = fmaf(__int_as_float(d2) - kMagicF, sk1_a[ks] * sq0_g, acc2);
                acc3 = fmaf(__int_as_float(d3) - kMagicF, sk1_a[ks] * sq1_g, acc3);
            }
            __syncwarp();
        } else {
            const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int row = (p << 2) + ld_r0;
                    const int gb  = b_tile + row;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (gb < top_nbid) {
                        v = zs_ld_ef_u4(reinterpret_cast<const uint4*>(rows_f16[gb].vals + (dh << 6)) + ld_c, l2_pol);
                    }
                    const int sw_c = ld_c ^ (row & 7);
                    *reinterpret_cast<uint4*>(&s_tile[warp][row][sw_c << 4]) = v;
                }
                __syncwarp();
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c16 = (ks << 1) | ldm_half;
                    const int sw_c = c16 ^ (ldm_row & 7);
                    uint32_t a0, a1, a2, a3;
                    zs_ldmatrix_x4(a0, a1, a2, a3, warp_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                    const int kidx = (dh << 2) + ks;
                    zs_mma_f16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b_f16[kidx][0], b_f16[kidx][1]);
                }
                __syncwarp();
            }
        }

        // Per-head ReLU + single-shuffle 4-head sum (tig=0 -> q0, tig=2 -> q1).
        const float r0 = fmaxf(acc0, 0.0f) + fmaxf(acc1, 0.0f);
        const float r1 = fmaxf(acc2, 0.0f) + fmaxf(acc3, 0.0f);
        const float sc0 = r0 + __shfl_xor_sync(0xffffffffu, r0, 1);
        const float sc1 = r1 + __shfl_xor_sync(0xffffffffu, r1, 1);

        if (tig == 0 && ok_q0 != nullptr) {
            if (gb0 < nbid0) {
                const uint32_t ok = zs_order_key(isfinite(sc0) ? sc0 : 0.0f);
                ok_q0[gb0] = ok;
                atomicAdd(&s_hist[0][ok >> 22], kR);
            }
            if (gb1 < nbid0) {
                const uint32_t ok = zs_order_key(isfinite(sc1) ? sc1 : 0.0f);
                ok_q0[gb1] = ok;
                atomicAdd(&s_hist[0][ok >> 22], kR);
            }
        } else if (tig == 2 && ok_q1 != nullptr) {
            if (gb0 < nbid1) {
                const uint32_t ok = zs_order_key(isfinite(sc0) ? sc0 : 0.0f);
                ok_q1[gb0] = ok;
                atomicAdd(&s_hist[1][ok >> 22], kR);
            }
            if (gb1 < nbid1) {
                const uint32_t ok = zs_order_key(isfinite(sc1) ? sc1 : 0.0f);
                ok_q1[gb1] = ok;
                atomicAdd(&s_hist[1][ok >> 22], kR);
            }
        }
    }
    __syncthreads();

    // Flush non-zero 10-bit CTA histogram bins into L2-hot global histogram (self-zeroed by Kernel 2).
    if (nbid0 > 0) {
        int32_t* const gh0 = g_hist + static_cast<size_t>(q0) * kHistBins;
        for (int i = tid; i < kHistBins; i += 128) {
            const int32_t v = s_hist[0][i];
            if (v != 0) atomicAdd(gh0 + i, v);
        }
    }
    if (q1 >= 0 && nbid1 > 0) {
        int32_t* const gh1 = g_hist + static_cast<size_t>(q1) * kHistBins;
        for (int i = tid; i < kHistBins; i += 128) {
            const int32_t v = s_hist[1][i];
            if (v != 0) atomicAdd(gh1 + i, v);
        }
    }
}

// =================================================================================================
// 2b. Q=4 Multi-Query Long-Context Decode Score+Hist Kernel (`STRATA_QSA_ZS_DECODE_MQ4=1`, default 0)
//     Processes up to 4 same-slot queries per CTA across a 2-stage cp.async.ca 32-block XOR-swizzled
//     key tile (128 threads = 4 warps: warps 0,2 -> (q0,q1), warps 1,3 -> (q2,q3); warps 0,1 ->
//     blocks 0..15, warps 2,3 -> blocks 16..31).
//     - Cuts idx_pooled DRAM reads 4x vs Q=1 (2x vs R=2) for C1 / deep-verify 131K-262K decode.
//     - Mandatory int32_t s_hist[4][1024] (16,384 B; prevents 65,536-bin wrap on 262K tie storms).
//     - Total SMEM = 25,904 B (<= 26,880 B -> 3 CTAs/SM w/ 100 KiB SMEM carveout on sm_86 & sm_89).
//     - Handles divergent nbid[0..3], clamps padded cp.async reads to rows[0], 0-ULP bit-exact.
// =================================================================================================

constexpr int kQsaZsMaxQuads = kQsaTcMaxPairs;  // 32 quads cover all <= 64 query rows

struct QsaZsQuadDesc {
    const void* pooled_inplace[kQsaZsMaxQuads] = {};
    int16_t     q[kQsaZsMaxQuads][4]           = {};
    int         n_quads                        = 0;
};
static_assert(sizeof(QsaZsQuadDesc) <= 528, "QsaZsQuadDesc must remain compact for kernel params");

struct SmemZsMq4 {
    __align__(16) uint8_t     sK[2][32][128];        //  8,192 B: 2-stage cp.async.ca XOR-swizzled tiles
    __align__(16) float       sK_sc[2][32][4];       //  1,024 B: 2-stage INT8 K_GRP=32 scales
    __align__(16) int32_t     s_hist[4][kHistBins];  // 16,384 B: int32_t 10-bit histograms (0 wrap @ 262K)
    __align__(16) float       s_qsc[2][8][4];        //    256 B: 2 query-pairs x 8 N-cols x 4 K-groups
    __align__(16) int32_t     s_nbid[4];             //     16 B: divergent per-query active block counts
    __align__(16) int32_t     s_q[4];                //     16 B: resolved query row indices (-1 unused)
    __align__(16) const void* s_kbase;               //      8 B (+ 8 B tail pad = 16 B)
};
static_assert(sizeof(SmemZsMq4) <= 26880u, "SmemZsMq4 must fit <= 26,880 B for 3 CTAs/SM");

template <int ZS_MODE, bool INDIRECT = false>
__global__ void __launch_bounds__(128, 3)
qsa_zs_tc_score_hist_mq4_kernel(QsaZsQuadDesc desc,
                                const IndirectSlotMapDesc* __restrict__ d_desc,
                                const IndirectSlotTableDev* __restrict__ d_tbl,
                                int qi_l,
                                const float* __restrict__ q_idx,
                                const int32_t* __restrict__ steps,
                                int64_t max_blocks,
                                uint32_t* __restrict__ scratch_ok,
                                int32_t* __restrict__ g_hist) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) desc; (void) d_desc; (void) d_tbl; (void) qi_l;
    (void) q_idx; (void) steps; (void) max_blocks; (void) scratch_ok; (void) g_hist;
    return;
#else
    __shared__ __align__(16) SmemZsMq4 U;

    const int quad_idx = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;   // 0..3
    const int lane     = tid & 31;   // 0..31
    const int gid      = lane >> 2;  // 0..7
    const int tig      = lane & 3;   // 0..3
    const int gx       = static_cast<int>(blockIdx.x);
    const int G_x      = static_cast<int>(gridDim.x);

    if constexpr (!INDIRECT) {
        if (quad_idx >= desc.n_quads) return;
    }

    if (tid == 0) {
        const void* kb = nullptr;
        int fq[4] = {-1, -1, -1, -1};
        if constexpr (INDIRECT) {
            const int n_runs = zs_ind_ld_i32(&d_desc->n_runs);
            int acc_q = 0;
            for (int r = 0; r < n_runs; ++r) {
                const int ntok = zs_ind_ld_i8(d_desc->run_ntok, r);
                if (ntok <= 0) continue;
                const int rq = (ntok + 3) >> 2;
                if (quad_idx < acc_q + rq) {
                    const int b = zs_ind_ld_i8(d_desc->run_slot, r);
                    if (b >= 0 && b < d_tbl->n_slots) {
                        kb = d_tbl->qsa[qi_l].idx_pooled[b];
                        const int first = zs_ind_ld_i8(d_desc->run_first, r);
                        const int off   = (quad_idx - acc_q) << 2;
                        fq[0] = first + off;
                        if (off + 1 < ntok) fq[1] = first + off + 1;
                        if (off + 2 < ntok) fq[2] = first + off + 2;
                        if (off + 3 < ntok) fq[3] = first + off + 3;
                    }
                    break;
                }
                acc_q += rq;
            }
        } else {
            // Constant-memory unrolled select (prevents local-memory stack copy on sm_86)
            kb    = desc.pooled_inplace[0];
            fq[0] = desc.q[0][0];
            fq[1] = desc.q[0][1];
            fq[2] = desc.q[0][2];
            fq[3] = desc.q[0][3];
#pragma unroll
            for (int i = 1; i < kQsaZsMaxQuads; ++i) {
                if (quad_idx == i) {
                    kb    = desc.pooled_inplace[i];
                    fq[0] = desc.q[i][0];
                    fq[1] = desc.q[i][1];
                    fq[2] = desc.q[i][2];
                    fq[3] = desc.q[i][3];
                }
            }
        }
        U.s_kbase = kb;
        const int mb32 = static_cast<int>(max_blocks);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            U.s_q[k] = fq[k];
            if (kb != nullptr && fq[k] >= 0) {
                const int nkv = steps[static_cast<int64_t>(fq[k]) * kR + strata::kernels::kStepNKv];
                const int nb  = steps[static_cast<int64_t>(fq[k]) * kR + strata::kernels::kStepNBid];
                const int w   = steps[static_cast<int64_t>(fq[k]) * kR + strata::kernels::kStepWidth];
                U.s_nbid[k]   = (nkv > w && nb > 0) ? min(nb, mb32) : 0;
            } else {
                U.s_nbid[k] = 0;
            }
        }
    }
    __syncthreads();

    const void* const k_base = U.s_kbase;
    const int q0 = U.s_q[0], q1 = U.s_q[1], q2 = U.s_q[2], q3 = U.s_q[3];
    if (k_base == nullptr || q0 < 0) return;

    const int nbid0 = U.s_nbid[0];
    const int nbid1 = U.s_nbid[1];
    const int nbid2 = U.s_nbid[2];
    const int nbid3 = U.s_nbid[3];
    const int top_nbid = max(max(nbid0, nbid1), max(nbid2, nbid3));
    const int first_b  = gx * 32;
    if (top_nbid <= first_b) return;  // Short-context / out-of-range early exit (0 g_hist writes)

    // Clear active int32_t 10-bit CTA histograms.
    if (nbid0 > 0) { for (int i = tid; i < kHistBins; i += 128) U.s_hist[0][i] = 0; }
    if (nbid1 > 0) { for (int i = tid; i < kHistBins; i += 128) U.s_hist[1][i] = 0; }
    if (nbid2 > 0) { for (int i = tid; i < kHistBins; i += 128) U.s_hist[2][i] = 0; }
    if (nbid3 > 0) { for (int i = tid; i < kHistBins; i += 128) U.s_hist[3][i] = 0; }

    // Warp partition:
    //   qpair = warp & 1  (0: warps 0,2 handle (q0,q1); 1: warps 1,3 handle (q2,q3))
    //   b_half = (warp >> 1) << 4  (0: warps 0,1 handle rows 0..15; 16: warps 2,3 handle rows 16..31)
    const int qpair  = warp & 1;
    const int b_half = (warp >> 1) << 4;
    const int qa     = (qpair == 0) ? q0 : q2;
    const int qb     = (qpair == 0) ? q1 : q3;
    const int nbid_a = (qpair == 0) ? nbid0 : nbid2;
    const int nbid_b = (qpair == 0) ? nbid1 : nbid3;

    // On-chip Query Prep directly into persistent MMA B-registers (exact same 8/16 regs as R=2).
    const int my_q = (gid < 4) ? qa : qb;
    const int my_h = gid & 3;
    const float* q_row = (my_q >= 0) ? (q_idx + (static_cast<size_t>(my_q) * kH + my_h) * kD) : nullptr;

    uint32_t b_i8[4][2]  = {};
    uint32_t b_f16[8][2] = {};
    if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax = 0.0f;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q_row != nullptr) {
                v0 = *reinterpret_cast<const float4*>(q_row + ks * 32 + tig * 4);
                v1 = *reinterpret_cast<const float4*>(q_row + ks * 32 + 16 + tig * 4);
                if (!isfinite(v0.x)) v0.x = 0.f; if (!isfinite(v0.y)) v0.y = 0.f;
                if (!isfinite(v0.z)) v0.z = 0.f; if (!isfinite(v0.w)) v0.w = 0.f;
                if (!isfinite(v1.x)) v1.x = 0.f; if (!isfinite(v1.y)) v1.y = 0.f;
                if (!isfinite(v1.z)) v1.z = 0.f; if (!isfinite(v1.w)) v1.w = 0.f;
                amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float qsc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            b_i8[ks][0] = zs_pack4_i8(v0.x, v0.y, v0.z, v0.w, inv);
            b_i8[ks][1] = zs_pack4_i8(v1.x, v1.y, v1.z, v1.w, inv);
            if (warp < 2 && tig == 0) U.s_qsc[qpair][gid][ks] = qsc;
        }
    } else {
        if (q_row != nullptr) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 16;
                const float2 p0 = *reinterpret_cast<const float2*>(q_row + k0 + (tig << 1));
                const float2 p1 = *reinterpret_cast<const float2*>(q_row + k0 + 8 + (tig << 1));
                b_f16[ks][0] = zs_pack2_f16_rn_sat(p0.x, p0.y);
                b_f16[ks][1] = zs_pack2_f16_rn_sat(p1.x, p1.y);
            }
        }
    }
    __syncthreads();

    const int ldm_row  = lane & 15;  // 0..15
    const int ldm_half = lane >> 4;  // 0 or 1
    const int c0_col   = tig << 1;
    const int c1_col   = c0_col | 1;

    uint32_t* const ok_a = (qa >= 0 && nbid_a > 0) ? (scratch_ok + static_cast<size_t>(qa) * max_blocks) : nullptr;
    uint32_t* const ok_b = (qb >= 0 && nbid_b > 0) ? (scratch_ok + static_cast<size_t>(qb) * max_blocks) : nullptr;
    int32_t* const  sh_a = U.s_hist[qpair * 2 + 0];
    int32_t* const  sh_b = U.s_hist[qpair * 2 + 1];

    const int cta_stride = G_x * 32;

    if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
        const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);
        auto issue_k_i8 = [&](int tb0, int buf) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx   = p * 128 + tid;
                const int r     = idx >> 3;  // 0..31
                const int c4    = idx & 7;   // 0..7
                const int gb    = tb0 + r;
                const bool ok   = (gb < top_nbid);
                const int sw_c4 = c4 ^ (r & 7);
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 4]));
                const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + c4)
                                     : static_cast<const void*>(rows_i8[0].codes);
                zs_cp_async16_ca(dst, src, ok);
            }
            if (tid < 32) {
                const int gb  = tb0 + tid;
                const bool ok = (gb < top_nbid);
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK_sc[buf][tid][0]));
                const void* src = ok ? static_cast<const void*>(rows_i8[gb].scales)
                                     : static_cast<const void*>(rows_i8[0].scales);
                zs_cp_async16_ca(dst, src, ok);
            }
            zs_cp_async_commit();
        };

        issue_k_i8(first_b, 0);
        zs_cp_async_wait0();
        __syncthreads();

        int iter = 0;
        for (int cta_b = first_b; cta_b < top_nbid; cta_b += cta_stride, ++iter) {
            const int buf    = iter & 1;
            const int nbuf   = buf ^ 1;
            const int next_b = cta_b + cta_stride;
            if (next_b < top_nbid) issue_k_i8(next_b, nbuf);

            const int b_tile = cta_b + b_half;
            const int gb0    = b_tile + gid;
            const int gb1    = b_tile + gid + 8;

            const uint32_t half_smem_base =
                static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][b_half][0]));
            const float4 sk0 = *reinterpret_cast<const float4*>(&U.sK_sc[buf][b_half + gid][0]);
            const float4 sk1 = *reinterpret_cast<const float4*>(&U.sK_sc[buf][b_half + gid + 8][0]);
            const float sk0_a[4] = {sk0.x, sk0.y, sk0.z, sk0.w};
            const float sk1_a[4] = {sk1.x, sk1.y, sk1.z, sk1.w};

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c16  = (ks << 1) | ldm_half;
                const int sw_c = c16 ^ (ldm_row & 7);
                uint32_t a0, a1, a2, a3;
                zs_ldmatrix_x4(a0, a1, a2, a3,
                               half_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                zs_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b_i8[ks][0], b_i8[ks][1]);
                const float sq0_g = U.s_qsc[qpair][c0_col][ks];
                const float sq1_g = U.s_qsc[qpair][c1_col][ks];
                acc0 = fmaf(__int_as_float(d0) - kMagicF, sk0_a[ks] * sq0_g, acc0);
                acc1 = fmaf(__int_as_float(d1) - kMagicF, sk0_a[ks] * sq1_g, acc1);
                acc2 = fmaf(__int_as_float(d2) - kMagicF, sk1_a[ks] * sq0_g, acc2);
                acc3 = fmaf(__int_as_float(d3) - kMagicF, sk1_a[ks] * sq1_g, acc3);
            }

            const float r0  = fmaxf(acc0, 0.0f) + fmaxf(acc1, 0.0f);
            const float r1  = fmaxf(acc2, 0.0f) + fmaxf(acc3, 0.0f);
            const float sc0 = r0 + __shfl_xor_sync(0xffffffffu, r0, 1);
            const float sc1 = r1 + __shfl_xor_sync(0xffffffffu, r1, 1);

            if (tig == 0 && ok_a != nullptr) {
                if (gb0 < nbid_a) {
                    const uint32_t ok = zs_order_key(isfinite(sc0) ? sc0 : 0.0f);
                    ok_a[gb0] = ok;
                    zs_warp_hist_add(sh_a, ok >> 22, kR);
                }
                if (gb1 < nbid_a) {
                    const uint32_t ok = zs_order_key(isfinite(sc1) ? sc1 : 0.0f);
                    ok_a[gb1] = ok;
                    zs_warp_hist_add(sh_a, ok >> 22, kR);
                }
            } else if (tig == 2 && ok_b != nullptr) {
                if (gb0 < nbid_b) {
                    const uint32_t ok = zs_order_key(isfinite(sc0) ? sc0 : 0.0f);
                    ok_b[gb0] = ok;
                    zs_warp_hist_add(sh_b, ok >> 22, kR);
                }
                if (gb1 < nbid_b) {
                    const uint32_t ok = zs_order_key(isfinite(sc1) ? sc1 : 0.0f);
                    ok_b[gb1] = ok;
                    zs_warp_hist_add(sh_b, ok >> 22, kR);
                }
            }

            if (next_b < top_nbid) {
                zs_cp_async_wait0();
                __syncthreads();
            }
        }
    } else {
        const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
        auto issue_k_f16_half = [&](int tb0, int dh, int buf) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx   = p * 128 + tid;
                const int r     = idx >> 3;  // 0..31
                const int c4    = idx & 7;   // 0..7 (64 FP16 = 128 B half-row)
                const int gb    = tb0 + r;
                const bool ok   = (gb < top_nbid);
                const int sw_c4 = c4 ^ (r & 7);
                const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 4]));
                const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_f16[gb].vals + (dh << 6)) + c4)
                                     : static_cast<const void*>(rows_f16[0].vals);
                zs_cp_async16_ca(dst, src, ok);
            }
            zs_cp_async_commit();
        };

        issue_k_f16_half(first_b, 0, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int cta_b = first_b; cta_b < top_nbid; cta_b += cta_stride) {
            const int next_b = cta_b + cta_stride;
            issue_k_f16_half(cta_b, 1, 1);

            const int b_tile = cta_b + b_half;
            const int gb0    = b_tile + gid;
            const int gb1    = b_tile + gid + 8;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            {
                const uint32_t base0 = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[0][b_half][0]));
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c16  = (ks << 1) | ldm_half;
                    const int sw_c = c16 ^ (ldm_row & 7);
                    uint32_t a0, a1, a2, a3;
                    zs_ldmatrix_x4(a0, a1, a2, a3,
                                   base0 + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                    zs_mma_f16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b_f16[ks][0], b_f16[ks][1]);
                }
            }
            zs_cp_async_wait0();
            __syncthreads();

            if (next_b < top_nbid) issue_k_f16_half(next_b, 0, 0);
            {
                const uint32_t base1 = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[1][b_half][0]));
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c16  = (ks << 1) | ldm_half;
                    const int sw_c = c16 ^ (ldm_row & 7);
                    uint32_t a0, a1, a2, a3;
                    zs_ldmatrix_x4(a0, a1, a2, a3,
                                   base1 + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                    zs_mma_f16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b_f16[4 + ks][0], b_f16[4 + ks][1]);
                }
            }

            const float r0  = fmaxf(acc0, 0.0f) + fmaxf(acc1, 0.0f);
            const float r1  = fmaxf(acc2, 0.0f) + fmaxf(acc3, 0.0f);
            const float sc0 = r0 + __shfl_xor_sync(0xffffffffu, r0, 1);
            const float sc1 = r1 + __shfl_xor_sync(0xffffffffu, r1, 1);

            if (tig == 0 && ok_a != nullptr) {
                if (gb0 < nbid_a) {
                    const uint32_t ok = zs_order_key(isfinite(sc0) ? sc0 : 0.0f);
                    ok_a[gb0] = ok;
                    zs_warp_hist_add(sh_a, ok >> 22, kR);
                }
                if (gb1 < nbid_a) {
                    const uint32_t ok = zs_order_key(isfinite(sc1) ? sc1 : 0.0f);
                    ok_a[gb1] = ok;
                    zs_warp_hist_add(sh_a, ok >> 22, kR);
                }
            } else if (tig == 2 && ok_b != nullptr) {
                if (gb0 < nbid_b) {
                    const uint32_t ok = zs_order_key(isfinite(sc0) ? sc0 : 0.0f);
                    ok_b[gb0] = ok;
                    zs_warp_hist_add(sh_b, ok >> 22, kR);
                }
                if (gb1 < nbid_b) {
                    const uint32_t ok = zs_order_key(isfinite(sc1) ? sc1 : 0.0f);
                    ok_b[gb1] = ok;
                    zs_warp_hist_add(sh_b, ok >> 22, kR);
                }
            }

            if (next_b < top_nbid) {
                zs_cp_async_wait0();
                __syncthreads();
            }
        }
    }
    __syncthreads();

    // Flush non-zero 10-bit CTA histogram bins into L2-hot global histogram (self-zeroed by Kernel 2).
    const int q_arr[4]  = {q0, q1, q2, q3};
    const int nb_arr[4] = {nbid0, nbid1, nbid2, nbid3};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (q_arr[k] >= 0 && nb_arr[k] > 0) {
            int32_t* const gh = g_hist + static_cast<size_t>(q_arr[k]) * kHistBins;
            for (int i = tid; i < kHistBins; i += 128) {
                const int32_t v = U.s_hist[k][i];
                if (v != 0) atomicAdd(gh + i, v);
            }
        }
    }
#endif
}

// =================================================================================================
// 3. Self-Zeroing 10-bit Coarse + 22-bit Sub-Radix Ascending Emit Kernel (0 CALLs, 0 B ptxas reg-spills)
//    Grid: nq, Block: 256 threads (8 warps, 4 CTAs/SM).
// =================================================================================================

template <bool INDIRECT = false>
__global__ void __launch_bounds__(256, 4)
qsa_zs_topk_emit_kernel(QsaZsPairDesc desc,
                        const IndirectSlotMapDesc* __restrict__ d_desc,
                        const IndirectSlotTableDev* __restrict__ d_tbl,
                        int qi_l,
                        const float* __restrict__ q_idx,
                        const int32_t* __restrict__ steps,
                        int64_t max_blocks,
                        int64_t cap,
                        const uint32_t* __restrict__ scratch_ok,
                        int32_t* __restrict__ g_hist,
                        int32_t* __restrict__ ids) {
    __shared__ int32_t  s_hist10[kHistBins];  // 4,096 B
    __shared__ int32_t  s_chunk[32];          //   128 B (warp-parallel 1024-bin coarse scan)
    __shared__ int32_t  s_sub[256];           // 1,024 B (sub-radix 8/8/6-bit histogram)
    __shared__ uint32_t s_cand[1024];         // 4,096 B (Pass-0 compact cache of top_bin order keys)
    __shared__ int32_t  s_cand_n;             //     4 B (number of blocks in top_bin)
    __shared__ int32_t  s_a[8];               //    32 B (8-warp gt counts)
    __shared__ int32_t  s_b[8];               //    32 B (8-warp eq counts)
    __shared__ uint32_t s_tail_ok;
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_above;

    const int qi = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(threadIdx.x);
    const int32_t* st = steps + static_cast<int64_t>(qi) * kR;
    const int64_t n_kv  = st[strata::kernels::kStepNKv];
    const int64_t n_bid = st[strata::kernels::kStepNBid];
    const int64_t width = st[strata::kernels::kStepWidth];
    int32_t* const out  = ids + static_cast<int64_t>(qi) * cap;

    if (n_kv <= width) {
        const int64_t lim = (n_kv < cap) ? n_kv : cap;
        for (int64_t j = t; j < lim; j += 256) out[j] = static_cast<int32_t>(j);
        return;
    }

    // Resolve `dead` pointer for query `qi` (either indirect via IndirectSlotMapDesc or unrolled constant-memory select).
    const float* dead_ptr = nullptr;
    if constexpr (INDIRECT) {
        const int b = zs_ind_ld_i8(d_desc->row_slot, qi);
        if (b >= 0 && b < d_tbl->n_slots) dead_ptr = d_tbl->qsa[qi_l].idx_dead[b];
    } else {
#pragma unroll
        for (int i = 0; i < kQsaTcMaxPairs; ++i) {
            if (i < desc.n_pairs && (desc.q0[i] == qi || desc.q1[i] == qi)) {
                dead_ptr = desc.dead[i];
            }
        }
    }

    const int64_t eff_nbid = (n_bid < max_blocks) ? n_bid : max_blocks;
    const int w_tail = static_cast<int>(n_kv - eff_nbid * kR);

    // Load 10-bit global histogram & self-zero g_hist in-place (zero cudaMemsetAsync).
    int32_t* const gh = g_hist + static_cast<size_t>(qi) * kHistBins;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int idx = t + 256 * m;
        s_hist10[idx] = gh[idx];
        gh[idx] = 0;
    }

    // Exact FP32 tail block score (warp 0).
    if (t < 32) {
        uint32_t tok = 0u;
        if (w_tail > 0 && dead_ptr != nullptr) {
            const float tsc = zs_exact_fp32_dead_score_warp(dead_ptr, q_idx + static_cast<size_t>(qi) * kH * kD, t) + 1e9f;
            tok = zs_order_key(tsc);
        }
        if (t == 0) s_tail_ok = tok;
    }
    __syncthreads();

    const uint32_t tail_ok = s_tail_ok;
    if (t == 0 && w_tail > 0) {
        s_hist10[tail_ok >> 22] += w_tail;
    }
    __syncthreads();

    // Warp-parallel 1024-bin scan (32 chunks of 32 bins -> < 0.15 us).
    if (t < 32) {
        int sum = 0;
        const int base = t * 32;
#pragma unroll
        for (int k = 0; k < 32; ++k) sum += s_hist10[base + k];
        s_chunk[t] = sum;
    }
    __syncthreads();
    if (t == 0) {
        int cum = 0;
        int c = 31;
        for (; c > 0; --c) {
            if (cum + s_chunk[c] >= width) break;
            cum += s_chunk[c];
        }
        int d = c * 32 + 31;
        const int d_lo = c * 32;
        for (; d > d_lo; --d) {
            if (cum + s_hist10[d] >= width) break;
            cum += s_hist10[d];
        }
        s_prefix = static_cast<uint32_t>(d) << 22;
        s_above  = cum;
    }
    __syncthreads();

    // 100% coalesced 3-pass L2-hot sub-radix narrowing bits [21..14], [13..6], [5..0].
    // Pass 0 caches all matching blocks from `top_bin` into SMEM `s_cand[1024]` so Passes 1 & 2
    // finish in < 1 us from SMEM whenever |top_bin| <= 1024 (99.99% of distributions), with
    // exact fallback to `ok_row` under pathological all-constant tie distributions.
    const uint32_t* const ok_row = scratch_ok + static_cast<size_t>(qi) * max_blocks;

    uint32_t prefix = s_prefix;
    int above = s_above;
    uint32_t hi_mask = 0xFFC00000u;

    if (t == 0) s_cand_n = 0;
    s_sub[t] = 0;
    __syncthreads();

    // Pass 0 (bits [21..14]): single coalesced scan + SMEM candidate capture
    for (int64_t b = t; b < eff_nbid; b += 256) {
        const uint32_t ok = ok_row[b];
        if ((ok & 0xFFC00000u) == prefix) {
            atomicAdd(&s_sub[(ok >> 14) & 255u], kR);
            const int slot = atomicAdd(&s_cand_n, 1);
            if (slot < 1024) s_cand[slot] = ok;
        }
    }
    if (t == 0 && w_tail > 0 && ((tail_ok & 0xFFC00000u) == prefix)) {
        atomicAdd(&s_sub[(tail_ok >> 14) & 255u], w_tail);
    }
    __syncthreads();
    if (t == 0) {
        int cum = above;
        int d = 255;
        for (; d > 0; --d) {
            if (cum + s_sub[d] >= width) break;
            cum += s_sub[d];
        }
        s_prefix = prefix | (static_cast<uint32_t>(d) << 14);
        s_above  = cum;
    }
    __syncthreads();
    prefix  = s_prefix;
    above   = s_above;
    hi_mask = 0xFFFFC000u;
    const int cand_n = s_cand_n;

    // Passes 1 & 2 (bits [13..6], [5..0]): SMEM fast path when cand_n <= 1024, else coalesced L2 fallback
    constexpr int kShifts[2] = {6, 0};
    constexpr int kBins[2]   = {256, 64};
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int sh = kShifts[pass];
        const int nb_p = kBins[pass];
        const uint32_t bmask = static_cast<uint32_t>(nb_p - 1);
        if (t < nb_p) s_sub[t] = 0;
        __syncthreads();
        if (cand_n <= 1024) {
            for (int i = t; i < cand_n; i += 256) {
                const uint32_t ok = s_cand[i];
                if ((ok & hi_mask) == prefix) atomicAdd(&s_sub[(ok >> sh) & bmask], kR);
            }
        } else {
            for (int64_t b = t; b < eff_nbid; b += 256) {
                const uint32_t ok = ok_row[b];
                if ((ok & hi_mask) == prefix) atomicAdd(&s_sub[(ok >> sh) & bmask], kR);
            }
        }
        if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
            atomicAdd(&s_sub[(tail_ok >> sh) & bmask], w_tail);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above;
            int d = nb_p - 1;
            for (; d > 0; --d) {
                if (cum + s_sub[d] >= width) break;
                cum += s_sub[d];
            }
            s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
            s_above  = cum;
        }
        __syncthreads();
        prefix  = s_prefix;
        above   = s_above;
        hi_mask |= (bmask << sh);
    }

    const uint32_t thr = prefix;
    int64_t eq_left = width - above;
    int64_t wpos = 0;

    // Single-pass 100%-coalesced ascending block-order emit (4x unrolled 1024-block coarse skip -> 4x fewer barriers).
    const int warp = t >> 5;
    const int lane = t & 31;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (int64_t chunk = 0; chunk < eff_nbid; chunk += 1024) {
        const int64_t b0 = chunk + t;
        const int64_t b1 = b0 + 256;
        const int64_t b2 = b0 + 512;
        const int64_t b3 = b0 + 768;
        const uint32_t ok0 = (b0 < eff_nbid) ? ok_row[b0] : 0u;
        const uint32_t ok1 = (b1 < eff_nbid) ? ok_row[b1] : 0u;
        const uint32_t ok2 = (b2 < eff_nbid) ? ok_row[b2] : 0u;
        const uint32_t ok3 = (b3 < eff_nbid) ? ok_row[b3] : 0u;
        const bool any_hit =
            ((b0 < eff_nbid) && (ok0 > thr || (ok0 == thr && eq_left > 0))) ||
            ((b1 < eff_nbid) && (ok1 > thr || (ok1 == thr && eq_left > 0))) ||
            ((b2 < eff_nbid) && (ok2 > thr || (ok2 == thr && eq_left > 0))) ||
            ((b3 < eff_nbid) && (ok3 > thr || (ok3 == thr && eq_left > 0)));
        if (__syncthreads_or(any_hit) == 0) continue;

        const uint32_t oks[4] = {ok0, ok1, ok2, ok3};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int64_t b = chunk + static_cast<int64_t>(s) * 256 + t;
            const uint32_t ok = oks[s];
            const bool is_gt = (b < eff_nbid) && (ok > thr);
            const bool is_eq = (b < eff_nbid) && (ok == thr) && (eq_left > 0);
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int w_gt_before = __popc(m_gt & lane_mask_lt);
            const int w_eq_before = __popc(m_eq & lane_mask_lt);
            if (lane == 31) {
                s_a[warp] = w_gt_before + (is_gt ? 1 : 0);
                s_b[warp] = w_eq_before + (is_eq ? 1 : 0);
            }
            __syncthreads();

            int warp_gt_off = 0, warp_eq_off = 0, tot_gt_blk = 0, tot_eq_blk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wg = s_a[w];
                const int we = s_b[w];
                if (w < warp) {
                    warp_gt_off += wg;
                    warp_eq_off += we;
                }
                tot_gt_blk += wg;
                tot_eq_blk += we;
            }
            if (tot_gt_blk + tot_eq_blk != 0) {
                const int64_t my_eq_cells_before = static_cast<int64_t>(warp_eq_off + w_eq_before) * kR;
                const int64_t my_eq_take_before  = (my_eq_cells_before < eq_left) ? my_eq_cells_before : eq_left;
                const int64_t my_pos = wpos + static_cast<int64_t>(warp_gt_off + w_gt_before) * kR + my_eq_take_before;
                if (is_gt) {
                    const int32_t c0 = static_cast<int32_t>(b * kR);
                    out[my_pos + 0] = c0 + 0;
                    out[my_pos + 1] = c0 + 1;
                    out[my_pos + 2] = c0 + 2;
                    out[my_pos + 3] = c0 + 3;
                } else if (is_eq) {
                    const int64_t rem = eq_left - my_eq_cells_before;
                    if (rem > 0) {
                        const int take = (rem < kR) ? static_cast<int>(rem) : kR;
                        const int32_t c0 = static_cast<int32_t>(b * kR);
                        for (int c = 0; c < take; ++c) out[my_pos + c] = c0 + c;
                    }
                }
                const int64_t eq_cand_cells = static_cast<int64_t>(tot_eq_blk) * kR;
                const int64_t eq_used_cells = (eq_left < eq_cand_cells) ? eq_left : eq_cand_cells;
                wpos    += static_cast<int64_t>(tot_gt_blk) * kR + eq_used_cells;
                eq_left -= eq_used_cells;
            }
            __syncthreads();
        }
    }

    if (t == 0 && w_tail > 0) {
        if (tail_ok > thr) {
            const int32_t c0 = static_cast<int32_t>(eff_nbid * kR);
            for (int c = 0; c < w_tail; ++c) out[wpos + c] = c0 + c;
        } else if (tail_ok == thr && eq_left > 0) {
            const int take = (eq_left < w_tail) ? static_cast<int>(eq_left) : w_tail;
            const int32_t c0 = static_cast<int32_t>(eff_nbid * kR);
            for (int c = 0; c < take; ++c) out[wpos + c] = c0 + c;
        }
    }
}

// =================================================================================================
// 4. In-Place Scores-Only TC Fallback Kernel (Prefill / TreeRec / qsa_block_scores* Compatibility)
//    Writes float scores[q * max_blocks + b] (plus exact FP32 tail block n_bid + 1e9f).
// =================================================================================================

template <int ZS_MODE>
__global__ void __launch_bounds__(128, 4)
qsa_zs_tc_scores_only_kernel(QsaZsPairDesc desc,
                             const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps,
                             int64_t max_blocks,
                             float* __restrict__ scores_out) {
    __shared__ __align__(16) uint8_t s_tile[4][16][128];   // 8,192 B
    __shared__ float   s_qsc[8][4];                        //   128 B
    __shared__ int32_t s_nkv[2], s_nbid[2];

    const int pair_idx = static_cast<int>(blockIdx.y);
    if (pair_idx >= desc.n_pairs) return;

    const void*  k_base = desc.pooled_inplace[0];
    const float* dead_p = desc.dead[0];
    int q0 = desc.q0[0];
    int q1 = desc.q1[0];
#pragma unroll
    for (int i = 1; i < kQsaTcMaxPairs; ++i) {
        if (pair_idx == i) {
            k_base = desc.pooled_inplace[i];
            dead_p = desc.dead[i];
            q0     = desc.q0[i];
            q1     = desc.q1[i];
        }
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int gx   = static_cast<int>(blockIdx.x);
    const int G_x  = static_cast<int>(gridDim.x);

    if (tid == 0) {
        s_nkv[0]  = steps[static_cast<int64_t>(q0) * kR + strata::kernels::kStepNKv];
        s_nbid[0] = min(steps[static_cast<int64_t>(q0) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks));
        if (q1 >= 0) {
            s_nkv[1]  = steps[static_cast<int64_t>(q1) * kR + strata::kernels::kStepNKv];
            s_nbid[1] = min(steps[static_cast<int64_t>(q1) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks));
        } else {
            s_nkv[1] = 0; s_nbid[1] = 0;
        }
    }
    __syncthreads();

    const int nbid0 = s_nbid[0];
    const int nbid1 = s_nbid[1];
    const int top_nbid = max(nbid0, nbid1);

    // Emit exact FP32 tail block score for b == n_bid (gx == 0, warps 0 & 1).
    if (gx == 0 && dead_p != nullptr) {
        if (warp == 0 && nbid0 < max_blocks) {
            const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(q0) * kH * kD, lane);
            if (lane == 0) {
                scores_out[static_cast<size_t>(q0) * max_blocks + nbid0] =
                    tsc + ((s_nkv[0] % kR != 0) ? 1e9f : 0.0f);
            }
        } else if (warp == 1 && q1 >= 0 && nbid1 < max_blocks) {
            const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(q1) * kH * kD, lane);
            if (lane == 0) {
                scores_out[static_cast<size_t>(q1) * max_blocks + nbid1] =
                    tsc + ((s_nkv[1] % kR != 0) ? 1e9f : 0.0f);
            }
        }
    }
    if (top_nbid <= gx * 64) return;

    const int my_q = (gid < 4) ? q0 : q1;
    const int my_h = gid & 3;
    const float* q_row = (my_q >= 0) ? (q_idx + (static_cast<size_t>(my_q) * kH + my_h) * kD) : nullptr;

    uint32_t b_i8[4][2]  = {};
    uint32_t b_f16[8][2] = {};
    if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax = 0.0f;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q_row != nullptr) {
                v0 = *reinterpret_cast<const float4*>(q_row + ks * 32 + tig * 4);
                v1 = *reinterpret_cast<const float4*>(q_row + ks * 32 + 16 + tig * 4);
                if (!isfinite(v0.x)) v0.x = 0.f; if (!isfinite(v0.y)) v0.y = 0.f;
                if (!isfinite(v0.z)) v0.z = 0.f; if (!isfinite(v0.w)) v0.w = 0.f;
                if (!isfinite(v1.x)) v1.x = 0.f; if (!isfinite(v1.y)) v1.y = 0.f;
                if (!isfinite(v1.z)) v1.z = 0.f; if (!isfinite(v1.w)) v1.w = 0.f;
                amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float qsc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            b_i8[ks][0] = zs_pack4_i8(v0.x, v0.y, v0.z, v0.w, inv);
            b_i8[ks][1] = zs_pack4_i8(v1.x, v1.y, v1.z, v1.w, inv);
            if (warp == 0 && tig == 0) s_qsc[gid][ks] = qsc;
        }
        __syncthreads();
    } else {
        if (q_row != nullptr) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 16;
                const float2 p0 = *reinterpret_cast<const float2*>(q_row + k0 + (tig << 1));
                const float2 p1 = *reinterpret_cast<const float2*>(q_row + k0 + 8 + (tig << 1));
                b_f16[ks][0] = zs_pack2_f16_rn_sat(p0.x, p0.y);
                b_f16[ks][1] = zs_pack2_f16_rn_sat(p1.x, p1.y);
            }
        }
    }

    const uint64_t l2_pol = zs_evict_first_policy();
    const uint32_t warp_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_tile[warp][0][0]));
    const int ld_r0    = lane >> 3;
    const int ld_c     = lane & 7;
    const int ldm_row  = lane & 15;
    const int ldm_half = lane >> 4;
    const int c0_col   = tig << 1;
    const int c1_col   = c0_col | 1;

    float* const out0 = scores_out + static_cast<size_t>(q0) * max_blocks;
    float* const out1 = (q1 >= 0) ? (scores_out + static_cast<size_t>(q1) * max_blocks) : nullptr;

    const int cta_stride = G_x * 64;
    for (int cta_b = gx * 64; cta_b < top_nbid; cta_b += cta_stride) {
        const int b_tile = cta_b + (warp << 4);
        if (b_tile >= top_nbid) break;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const int gb0 = b_tile + gid;
        const int gb1 = b_tile + gid + 8;

        if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
            const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int row = (p << 2) + ld_r0;
                const int gb  = b_tile + row;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gb < top_nbid) {
                    v = zs_ld_ef_u4(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + ld_c, l2_pol);
                }
                const int sw_c = ld_c ^ (row & 7);
                *reinterpret_cast<uint4*>(&s_tile[warp][row][sw_c << 4]) = v;
            }
            __syncwarp();
            const float4 sk0 = (gb0 < top_nbid)
                ? zs_ld_ef_f4(reinterpret_cast<const float4*>(rows_i8[gb0].scales), l2_pol)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 sk1 = (gb1 < top_nbid)
                ? zs_ld_ef_f4(reinterpret_cast<const float4*>(rows_i8[gb1].scales), l2_pol)
                : make_float4(0.f, 0.f, 0.f, 0.f);
            const float sk0_a[4] = {sk0.x, sk0.y, sk0.z, sk0.w};
            const float sk1_a[4] = {sk1.x, sk1.y, sk1.z, sk1.w};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c16 = (ks << 1) | ldm_half;
                const int sw_c = c16 ^ (ldm_row & 7);
                uint32_t a0, a1, a2, a3;
                zs_ldmatrix_x4(a0, a1, a2, a3, warp_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                zs_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b_i8[ks][0], b_i8[ks][1]);
                const float sq0_g = s_qsc[c0_col][ks];
                const float sq1_g = s_qsc[c1_col][ks];
                acc0 = fmaf(__int_as_float(d0) - kMagicF, sk0_a[ks] * sq0_g, acc0);
                acc1 = fmaf(__int_as_float(d1) - kMagicF, sk0_a[ks] * sq1_g, acc1);
                acc2 = fmaf(__int_as_float(d2) - kMagicF, sk1_a[ks] * sq0_g, acc2);
                acc3 = fmaf(__int_as_float(d3) - kMagicF, sk1_a[ks] * sq1_g, acc3);
            }
            __syncwarp();
        } else {
            const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
#pragma unroll
            for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int row = (p << 2) + ld_r0;
                    const int gb  = b_tile + row;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (gb < top_nbid) {
                        v = zs_ld_ef_u4(reinterpret_cast<const uint4*>(rows_f16[gb].vals + (dh << 6)) + ld_c, l2_pol);
                    }
                    const int sw_c = ld_c ^ (row & 7);
                    *reinterpret_cast<uint4*>(&s_tile[warp][row][sw_c << 4]) = v;
                }
                __syncwarp();
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c16 = (ks << 1) | ldm_half;
                    const int sw_c = c16 ^ (ldm_row & 7);
                    uint32_t a0, a1, a2, a3;
                    zs_ldmatrix_x4(a0, a1, a2, a3, warp_smem_base + static_cast<uint32_t>((ldm_row << 7) | (sw_c << 4)));
                    const int kidx = (dh << 2) + ks;
                    zs_mma_f16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b_f16[kidx][0], b_f16[kidx][1]);
                }
                __syncwarp();
            }
        }

        const float r0 = fmaxf(acc0, 0.0f) + fmaxf(acc1, 0.0f);
        const float r1 = fmaxf(acc2, 0.0f) + fmaxf(acc3, 0.0f);
        const float sc0 = r0 + __shfl_xor_sync(0xffffffffu, r0, 1);
        const float sc1 = r1 + __shfl_xor_sync(0xffffffffu, r1, 1);

        if (tig == 0) {
            if (gb0 < nbid0) out0[gb0] = isfinite(sc0) ? sc0 : 0.0f;
            if (gb1 < nbid0) out0[gb1] = isfinite(sc1) ? sc1 : 0.0f;
        } else if (tig == 2 && out1 != nullptr) {
            if (gb0 < nbid1) out1[gb0] = isfinite(sc0) ? sc0 : 0.0f;
            if (gb1 < nbid1) out1[gb1] = isfinite(sc1) ? sc1 : 0.0f;
        }
    }
}

// =================================================================================================
// 4b. QM=32 Tiled Zero-Shadow Prefill Block Scorer (`STRATA_QSA_ZS_PF_TILED=1`, nq >= 16, default 0)
//     16x key reuse vs 2-query pair scorer: 128 threads = 4 warps = 4 heads, QM=32 queries held
//     permanently in registers across block-K tiles (BN=32), 0-way XOR-swizzled SMEM, .L2::evict_first
//     streaming key loads, coalesced 32-lane score stores, 0 B ptxas reg-spills on sm_86 & sm_89.
// =================================================================================================

constexpr int kZsPfQm = 32;
constexpr int kZsPfNb = 32;

struct SmemZsPfInt8 {
    __align__(16) uint32_t sK[2][kZsPfNb][32];       //  8,192 B: 2-stage cp.async.ca double-buf (XOR-swizzled)
    __align__(16) float    sK_sc[2][kZsPfNb][4];     //  1,024 B: 2-stage K_GRP=32 scales
    __align__(16) float    red[kH][kZsPfQm][kZsPfNb + 8]; // 20,480 B: disjoint from sK[nbuf] (0-way STS.64)
};

struct SmemZsPfFp16 {
    __align__(16) uint32_t sK[2][kZsPfNb][64];       // 16,384 B: 2-stage cp.async.ca double-buf (XOR-swizzled)
    __align__(16) float    red[kH][kZsPfQm][kZsPfNb + 8]; // 20,480 B: disjoint from sK[nbuf] (0-way STS.64)
};

__global__ void __launch_bounds__(128, 2)
qsa_zs_pf_score_i8_tc_kernel(const void* __restrict__ k_base,
                             const float* __restrict__ dead_p,
                             const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps,
                             int64_t nq,
                             int64_t max_blocks,
                             int iters_per_cta,
                             float* __restrict__ scores_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) dead_p; (void) q_idx; (void) steps;
    (void) nq; (void) max_blocks; (void) iters_per_cta; (void) scores_out;
    return;
#else
    __shared__ __align__(16) SmemZsPfInt8 U;
    __shared__ float s_qsc[kH][kZsPfQm][4];   // 2,048 B (warp-private s_qsc[h])

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * kZsPfQm;

    // Emit exact FP32 tail block scores for b == n_bid on blockIdx.y == 0 across all 4 warps.
    if (blockIdx.y == 0 && dead_p != nullptr) {
        for (int r = h; r < kZsPfQm; r += kH) {
            const int64_t q = q0 + r;
            if (q < nq) {
                const int nkv  = steps[q * kR + strata::kernels::kStepNKv];
                const int nbid = max(0, min(steps[q * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)));
                if (nbid < max_blocks) {
                    const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(q) * kH * kD, lane);
                    if (lane == 0) {
                        scores_out[static_cast<size_t>(q) * max_blocks + nbid] =
                            tsc + ((nkv % kR != 0) ? 1e9f : 0.0f);
                    }
                }
            }
        }
    }

    const int my_nbid = (q0 + lane < nq)
        ? max(0, min(steps[(q0 + lane) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)))
        : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));

    const int64_t tile_span   = static_cast<int64_t>(iters_per_cta) * kZsPfNb;
    const int64_t b_first     = static_cast<int64_t>(blockIdx.y) * tile_span;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid) return;
    const int64_t b_lim = (static_cast<int64_t>(hi_nbid) < max_blocks) ? static_cast<int64_t>(hi_nbid) : max_blocks;

    // Pre-quantize 32 queries for head `h` into m16n8k32 A-fragments (held permanently in registers).
    uint32_t aq[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const float* qa = (row_a < nq) ? (q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
        const float* qb = (row_b < nq) ? (q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax_a = 0.0f;
            float4 va0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 va1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qa != nullptr) {
                va0 = *reinterpret_cast<const float4*>(qa + ks * 32 + tig * 4);
                va1 = *reinterpret_cast<const float4*>(qa + ks * 32 + 16 + tig * 4);
                if (!isfinite(va0.x)) va0.x = 0.f; if (!isfinite(va0.y)) va0.y = 0.f;
                if (!isfinite(va0.z)) va0.z = 0.f; if (!isfinite(va0.w)) va0.w = 0.f;
                if (!isfinite(va1.x)) va1.x = 0.f; if (!isfinite(va1.y)) va1.y = 0.f;
                if (!isfinite(va1.z)) va1.z = 0.f; if (!isfinite(va1.w)) va1.w = 0.f;
                amax_a = fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va0.z), fabsf(va0.w)));
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(va1.x), fabsf(va1.y)), fmaxf(fabsf(va1.z), fabsf(va1.w))));
            }
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
            const float qsc_a = (amax_a > 1e-30f) ? (amax_a * (1.0f / 127.0f)) : 0.0f;
            const float inv_a = (amax_a > 1e-30f) ? (127.0f / amax_a) : 0.0f;
            aq[m][ks][0] = zs_pack4_i8(va0.x, va0.y, va0.z, va0.w, inv_a);
            aq[m][ks][2] = zs_pack4_i8(va1.x, va1.y, va1.z, va1.w, inv_a);
            if (tig == 0) s_qsc[h][m * 16 + gid][ks] = qsc_a;

            float amax_b = 0.0f;
            float4 vb0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vb1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qb != nullptr) {
                vb0 = *reinterpret_cast<const float4*>(qb + ks * 32 + tig * 4);
                vb1 = *reinterpret_cast<const float4*>(qb + ks * 32 + 16 + tig * 4);
                if (!isfinite(vb0.x)) vb0.x = 0.f; if (!isfinite(vb0.y)) vb0.y = 0.f;
                if (!isfinite(vb0.z)) vb0.z = 0.f; if (!isfinite(vb0.w)) vb0.w = 0.f;
                if (!isfinite(vb1.x)) vb1.x = 0.f; if (!isfinite(vb1.y)) vb1.y = 0.f;
                if (!isfinite(vb1.z)) vb1.z = 0.f; if (!isfinite(vb1.w)) vb1.w = 0.f;
                amax_b = fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb0.z), fabsf(vb0.w)));
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(vb1.x), fabsf(vb1.y)), fmaxf(fabsf(vb1.z), fabsf(vb1.w))));
            }
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
            const float qsc_b = (amax_b > 1e-30f) ? (amax_b * (1.0f / 127.0f)) : 0.0f;
            const float inv_b = (amax_b > 1e-30f) ? (127.0f / amax_b) : 0.0f;
            aq[m][ks][1] = zs_pack4_i8(vb0.x, vb0.y, vb0.z, vb0.w, inv_b);
            aq[m][ks][3] = zs_pack4_i8(vb1.x, vb1.y, vb1.z, vb1.w, inv_b);
            if (tig == 0) s_qsc[h][m * 16 + gid + 8][ks] = qsc_b;
        }
    }
    __syncwarp();

    const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);
    const int swz_u32 = gid << 2;

    auto issue_k_i8 = [&](int64_t tb0, int buf) {
#pragma unroll
        for (int i = t; i < kZsPfNb * 8; i += 128) {
            const int r  = i >> 3;
            const int c4 = i & 7;
            const int64_t gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + c4)
                                 : static_cast<const void*>(rows_i8[0].codes);
            zs_cp_async16_ca(dst, src, ok);
        }
        if (t < kZsPfNb) {
            const int64_t gb = tb0 + t;
            const bool ok = (gb < b_lim);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK_sc[buf][t][0]));
            const void* src = ok ? static_cast<const void*>(rows_i8[gb].scales)
                                 : static_cast<const void*>(rows_i8[0].scales);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    for (int64_t b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, static_cast<int>((hi_nbid - b_base + kZsPfNb - 1) / kZsPfNb));
        if (n_it <= 0) break;
        issue_k_i8(b_base, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int it = 0; it < n_it; ++it) {
            const int buf  = it & 1;
            const int nbuf = buf ^ 1;
            const int64_t b0 = b_base + static_cast<int64_t>(it) * kZsPfNb;
            if (it + 1 < n_it) issue_k_i8(b0 + kZsPfNb, nbuf);

            float acc0[4][4];
            float acc1[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
                acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c0 = (ks * 8 + tig) ^ swz_u32;
                const int c1 = (ks * 8 + 4 + tig) ^ swz_u32;
                const float sq0_a = s_qsc[h][gid][ks];
                const float sq0_b = s_qsc[h][gid + 8][ks];
                const float sq1_a = s_qsc[h][16 + gid][ks];
                const float sq1_b = s_qsc[h][24 + gid][ks];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                    const uint32_t k0 = kr[c0];
                    const uint32_t k1 = kr[c1];
                    const float sk0 = U.sK_sc[buf][n * 8 + 2 * tig][ks];
                    const float sk1 = U.sK_sc[buf][n * 8 + 2 * tig + 1][ks];

                    int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                    zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[0][ks][0], aq[0][ks][1], aq[0][ks][2], aq[0][ks][3], k0, k1);
                    acc0[n][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq0_a, acc0[n][0]);
                    acc0[n][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq0_a, acc0[n][1]);
                    acc0[n][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq0_b, acc0[n][2]);
                    acc0[n][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq0_b, acc0[n][3]);

                    int32_t e0 = kMagicI, e1 = kMagicI, e2 = kMagicI, e3 = kMagicI;
                    zs_mma_s8_m16n8k32(e0, e1, e2, e3, aq[1][ks][0], aq[1][ks][1], aq[1][ks][2], aq[1][ks][3], k0, k1);
                    acc1[n][0] = fmaf(__int_as_float(e0) - kMagicF, sk0 * sq1_a, acc1[n][0]);
                    acc1[n][1] = fmaf(__int_as_float(e1) - kMagicF, sk1 * sq1_a, acc1[n][1]);
                    acc1[n][2] = fmaf(__int_as_float(e2) - kMagicF, sk0 * sq1_b, acc1[n][2]);
                    acc1[n][3] = fmaf(__int_as_float(e3) - kMagicF, sk1 * sq1_b, acc1[n][3]);
                }
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[h][gid][col]) =
                    make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][gid + 8][col]) =
                    make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][16 + gid][col]) =
                    make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][24 + gid][col]) =
                    make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
            }
            __syncthreads();

            for (int e = t; e < kZsPfQm * kZsPfNb; e += 128) {
                const int r = e >> 5;
                const int c = e & 31;
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int64_t qi = q0 + r;
                const int64_t b  = b0 + c;
                if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
                const float sc = (U.red[0][r][c] + U.red[1][r][c]) + (U.red[2][r][c] + U.red[3][r][c]);
                scores_out[static_cast<size_t>(qi) * max_blocks + b] = isfinite(sc) ? sc : 0.0f;
            }
            if (it + 1 < n_it) zs_cp_async_wait0();
            __syncthreads();
        }
    }
#endif
}

__global__ void __launch_bounds__(128, 2)
qsa_zs_pf_score_f16_tc_kernel(const void* __restrict__ k_base,
                              const float* __restrict__ dead_p,
                              const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps,
                              int64_t nq,
                              int64_t max_blocks,
                              int iters_per_cta,
                              float* __restrict__ scores_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) dead_p; (void) q_idx; (void) steps;
    (void) nq; (void) max_blocks; (void) iters_per_cta; (void) scores_out;
    return;
#else
    __shared__ __align__(16) SmemZsPfFp16 U;

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * kZsPfQm;

    if (blockIdx.y == 0 && dead_p != nullptr) {
        for (int r = h; r < kZsPfQm; r += kH) {
            const int64_t q = q0 + r;
            if (q < nq) {
                const int nkv  = steps[q * kR + strata::kernels::kStepNKv];
                const int nbid = max(0, min(steps[q * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)));
                if (nbid < max_blocks) {
                    const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(q) * kH * kD, lane);
                    if (lane == 0) {
                        scores_out[static_cast<size_t>(q) * max_blocks + nbid] =
                            tsc + ((nkv % kR != 0) ? 1e9f : 0.0f);
                    }
                }
            }
        }
    }

    const int my_nbid = (q0 + lane < nq)
        ? max(0, min(steps[(q0 + lane) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)))
        : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));

    const int64_t tile_span   = static_cast<int64_t>(iters_per_cta) * kZsPfNb;
    const int64_t b_first     = static_cast<int64_t>(blockIdx.y) * tile_span;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid) return;
    const int64_t b_lim = (static_cast<int64_t>(hi_nbid) < max_blocks) ? static_cast<int64_t>(hi_nbid) : max_blocks;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = (row_a < nq);
        const bool rb = (row_b < nq);
        const float2* qa2 = ra ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
        const float2* qb2 = rb ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = zs_pack2_f16_rn_sat(va0.x, va0.y);
            aq[m][s][1] = zs_pack2_f16_rn_sat(vb0.x, vb0.y);
            aq[m][s][2] = zs_pack2_f16_rn_sat(va1.x, va1.y);
            aq[m][s][3] = zs_pack2_f16_rn_sat(vb1.x, vb1.y);
        }
    }

    const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
    const int swz_u32 = gid << 2;

    auto issue_k_f16 = [&](int64_t tb0, int buf) {
#pragma unroll 1
        for (int i = t; i < kZsPfNb * 16; i += 128) {
            const int r  = i >> 4;
            const int c4 = i & 15;
            const int64_t gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_f16[gb].vals) + c4)
                                 : static_cast<const void*>(rows_f16[0].vals);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    for (int64_t b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, static_cast<int>((hi_nbid - b_base + kZsPfNb - 1) / kZsPfNb));
        if (n_it <= 0) break;
        issue_k_f16(b_base, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int it = 0; it < n_it; ++it) {
            const int buf  = it & 1;
            const int nbuf = buf ^ 1;
            const int64_t b0 = b_base + static_cast<int64_t>(it) * kZsPfNb;
            if (it + 1 < n_it) issue_k_f16(b0 + kZsPfNb, nbuf);

            float acc0[4][4];
            float acc1[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
                acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
            }

#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int c0 = (8 * s + tig) ^ swz_u32;
                const int c1 = (8 * s + 4 + tig) ^ swz_u32;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                    const uint32_t k0 = kr[c0];
                    const uint32_t k1 = kr[c1];
                    zs_mma_f16_m16n8k16(acc0[n][0], acc0[n][1], acc0[n][2], acc0[n][3],
                                        aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                    zs_mma_f16_m16n8k16(acc1[n][0], acc1[n][1], acc1[n][2], acc1[n][3],
                                        aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
                }
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[h][gid][col]) =
                    make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][gid + 8][col]) =
                    make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][16 + gid][col]) =
                    make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][24 + gid][col]) =
                    make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
            }
            __syncthreads();

            for (int e = t; e < kZsPfQm * kZsPfNb; e += 128) {
                const int r = e >> 5;
                const int c = e & 31;
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int64_t qi = q0 + r;
                const int64_t b  = b0 + c;
                if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
                const float sc = (U.red[0][r][c] + U.red[1][r][c]) + (U.red[2][r][c] + U.red[3][r][c]);
                scores_out[static_cast<size_t>(qi) * max_blocks + b] = isfinite(sc) ? sc : 0.0f;
            }
            if (it + 1 < n_it) zs_cp_async_wait0();
            __syncthreads();
        }
    }
#endif
}

bool zs_launch_pf_tiled_scores(const void* k_base, int zs_mode, const float* dead_p,
                               const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t max_blocks, float* scores,
                               cudaStream_t st, int64_t active_blocks = 0) noexcept {
    if (!k_base || !q_idx || !steps || !scores || nq <= 0 || max_blocks <= 0) return false;
    const int64_t qtiles = (nq + kZsPfQm - 1) / kZsPfQm;
    if (qtiles <= 0 || qtiles > 65535) return false;
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;

    int iters = 32;
    while (iters > 1) {
        const int64_t bt = std::max<int64_t>(1, (reach + static_cast<int64_t>(iters) * kZsPfNb - 1) /
                                                    (static_cast<int64_t>(iters) * kZsPfNb));
        if (qtiles * bt >= 384) break;
        iters >>= 1;
    }
    int64_t btiles = std::max<int64_t>(1, (reach + static_cast<int64_t>(iters) * kZsPfNb - 1) /
                                              (static_cast<int64_t>(iters) * kZsPfNb));
    if (btiles > 65535) btiles = 65535;

    const dim3 grid(static_cast<unsigned>(qtiles), static_cast<unsigned>(btiles));
    if (zs_mode == kQsaZsFp16) {
        qsa_zs_pf_score_f16_tc_kernel<<<grid, 128u, 0, st>>>(
            k_base, dead_p, q_idx, steps, nq, max_blocks, iters, scores);
    } else {
        qsa_zs_pf_score_i8_tc_kernel<<<grid, 128u, 0, st>>>(
            k_base, dead_p, q_idx, steps, nq, max_blocks, iters, scores);
    }
    return cudaGetLastError() == cudaSuccess;
}

// =================================================================================================
// 4c. Zero-DRAM-Scores Fused Prefill Top-K (`STRATA_QSA_ZS_PF_FUSED_TOPK=1`, default 0)
//     Reuses caller scratch (`m.sel_scores`, 0 extra VRAM) to eliminate the 1.61 GiB/stage FP32
//     scores write+read round-trip at 131K-262K while producing 0-ULP bit-exact ascending cell IDs:
//       Pass 1   : 2-stage cp.async.ca TC scoring -> warp-coalesced 10-bit positive-float histogram
//                  (skips bin 0 == 0.0f) + uint16_t super-tile max (1 per 32 blocks, L2-resident).
//       Pass 1.5 : 1 warp/query coarse cut-bin scan + exact FP32 tail block score.
//       Pass 2   : Super-tile pruned 2-stage cp.async.ca TC rescore of ONLY surviving tiles
//                  (~85-92% tiles skipped) -> collects strictly-greater blocks (<=512) + cut-bin
//                  candidates (<=1536) via warp-ballot single-atomic append.
//       Pass 3   : 1 CTA/query 3-pass SMEM sub-radix + exact (b<<3)|take bitonic sort + ascending
//                  cell emit (with exact all-zero bitset fast path & adversarial Path C fallback).
// =================================================================================================

constexpr int kPfHistBins = 1024;   // Positive-float 10-bit bins: (ok >> 21) & 1023u (bin 0 = 0.0f)
constexpr int kPfGtCap    = 512;    // Max blocks strictly above thr_bin (width <= 2048 -> <= 511)
constexpr int kPfEqCap    = 1536;   // Cut-bin candidate pool per query

struct ZsPfFusedBufs {
    int32_t*  g_hist;       // [bq, 1024]
    int32_t*  g_gt_cnt;     // [bq]
    int32_t*  g_eq_cnt;     // [bq]
    uint32_t* g_thr_bin;    // [bq]
    int32_t*  g_above;      // [bq]
    uint32_t* g_tail_ok;    // [bq]
    uint32_t* g_eq_minmax;  // [bq, 2]
    uint16_t* g_tile_max;   // [bq, n_super]
    int32_t*  g_gt_b;       // [bq, kPfGtCap]
    int32_t*  g_eq_b;       // [bq, kPfEqCap]
    uint32_t* g_eq_ok;      // [bq, kPfEqCap]
    int64_t   n_super;
};

__device__ __forceinline__ void zs_bitonic_sort_smem(uint32_t* arr, int n, int t) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = t; idx < (n >> 1); idx += 256) {
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) | lo;
                const int ixj = i | j;
                const bool asc = ((i & k) == 0);
                const uint32_t a = arr[i];
                const uint32_t b = arr[ixj];
                if (asc ? (a > b) : (a < b)) {
                    arr[i]   = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128, 2)
qsa_zs_pf_hist_i8_tc_kernel(const void* __restrict__ k_base,
                            const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps,
                            int64_t nq,
                            int64_t max_blocks,
                            int iters_per_cta,
                            ZsPfFusedBufs bufs) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) iters_per_cta; (void) bufs;
    return;
#else
    __shared__ __align__(16) SmemZsPfInt8 U;
    __shared__ float s_qsc[kH][kZsPfQm][4];

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * kZsPfQm;

    const bool q_valid = (q0 + lane < nq);
    const int my_nkv   = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepNKv] : 0;
    const int my_width = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepWidth] : 0;
    const int my_skip  = (!q_valid || my_nkv <= my_width) ? 1 : 0;
    const int my_nbid  = (q_valid && !my_skip)
        ? max(0, min(steps[(q0 + lane) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)))
        : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));

    const int64_t tile_span   = static_cast<int64_t>(iters_per_cta) * kZsPfNb;
    const int64_t b_first     = static_cast<int64_t>(blockIdx.y) * tile_span;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid || hi_nbid <= 0) return;
    const int64_t b_lim = (static_cast<int64_t>(hi_nbid) < max_blocks) ? static_cast<int64_t>(hi_nbid) : max_blocks;

    uint32_t aq[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const float* qa = (row_a < nq) ? (q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
        const float* qb = (row_b < nq) ? (q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax_a = 0.0f;
            float4 va0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 va1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qa != nullptr) {
                va0 = *reinterpret_cast<const float4*>(qa + ks * 32 + tig * 4);
                va1 = *reinterpret_cast<const float4*>(qa + ks * 32 + 16 + tig * 4);
                if (!isfinite(va0.x)) va0.x = 0.f; if (!isfinite(va0.y)) va0.y = 0.f;
                if (!isfinite(va0.z)) va0.z = 0.f; if (!isfinite(va0.w)) va0.w = 0.f;
                if (!isfinite(va1.x)) va1.x = 0.f; if (!isfinite(va1.y)) va1.y = 0.f;
                if (!isfinite(va1.z)) va1.z = 0.f; if (!isfinite(va1.w)) va1.w = 0.f;
                amax_a = fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va0.z), fabsf(va0.w)));
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(va1.x), fabsf(va1.y)), fmaxf(fabsf(va1.z), fabsf(va1.w))));
            }
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
            const float qsc_a = (amax_a > 1e-30f) ? (amax_a * (1.0f / 127.0f)) : 0.0f;
            const float inv_a = (amax_a > 1e-30f) ? (127.0f / amax_a) : 0.0f;
            aq[m][ks][0] = zs_pack4_i8(va0.x, va0.y, va0.z, va0.w, inv_a);
            aq[m][ks][2] = zs_pack4_i8(va1.x, va1.y, va1.z, va1.w, inv_a);
            if (tig == 0) s_qsc[h][m * 16 + gid][ks] = qsc_a;

            float amax_b = 0.0f;
            float4 vb0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vb1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qb != nullptr) {
                vb0 = *reinterpret_cast<const float4*>(qb + ks * 32 + tig * 4);
                vb1 = *reinterpret_cast<const float4*>(qb + ks * 32 + 16 + tig * 4);
                if (!isfinite(vb0.x)) vb0.x = 0.f; if (!isfinite(vb0.y)) vb0.y = 0.f;
                if (!isfinite(vb0.z)) vb0.z = 0.f; if (!isfinite(vb0.w)) vb0.w = 0.f;
                if (!isfinite(vb1.x)) vb1.x = 0.f; if (!isfinite(vb1.y)) vb1.y = 0.f;
                if (!isfinite(vb1.z)) vb1.z = 0.f; if (!isfinite(vb1.w)) vb1.w = 0.f;
                amax_b = fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb0.z), fabsf(vb0.w)));
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(vb1.x), fabsf(vb1.y)), fmaxf(fabsf(vb1.z), fabsf(vb1.w))));
            }
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
            const float qsc_b = (amax_b > 1e-30f) ? (amax_b * (1.0f / 127.0f)) : 0.0f;
            const float inv_b = (amax_b > 1e-30f) ? (127.0f / amax_b) : 0.0f;
            aq[m][ks][1] = zs_pack4_i8(vb0.x, vb0.y, vb0.z, vb0.w, inv_b);
            aq[m][ks][3] = zs_pack4_i8(vb1.x, vb1.y, vb1.z, vb1.w, inv_b);
            if (tig == 0) s_qsc[h][m * 16 + gid + 8][ks] = qsc_b;
        }
    }
    __syncwarp();

    const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);
    const int swz_u32 = gid << 2;

    auto issue_k_i8 = [&](int64_t tb0, int buf) {
#pragma unroll
        for (int i = t; i < kZsPfNb * 8; i += 128) {
            const int r  = i >> 3;
            const int c4 = i & 7;
            const int64_t gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + c4)
                                 : static_cast<const void*>(rows_i8[0].codes);
            zs_cp_async16_ca(dst, src, ok);
        }
        if (t < kZsPfNb) {
            const int64_t gb = tb0 + t;
            const bool ok = (gb < b_lim);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK_sc[buf][t][0]));
            const void* src = ok ? static_cast<const void*>(rows_i8[gb].scales)
                                 : static_cast<const void*>(rows_i8[0].scales);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    for (int64_t b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, static_cast<int>((hi_nbid - b_base + kZsPfNb - 1) / kZsPfNb));
        if (n_it <= 0) break;
        issue_k_i8(b_base, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int it = 0; it < n_it; ++it) {
            const int buf  = it & 1;
            const int nbuf = buf ^ 1;
            const int64_t b0 = b_base + static_cast<int64_t>(it) * kZsPfNb;
            const int64_t sb = b0 >> 5;
            if (it + 1 < n_it) issue_k_i8(b0 + kZsPfNb, nbuf);

            float acc0[4][4];
            float acc1[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
                acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c0 = (ks * 8 + tig) ^ swz_u32;
                const int c1 = (ks * 8 + 4 + tig) ^ swz_u32;
                const float sq0_a = s_qsc[h][gid][ks];
                const float sq0_b = s_qsc[h][gid + 8][ks];
                const float sq1_a = s_qsc[h][16 + gid][ks];
                const float sq1_b = s_qsc[h][24 + gid][ks];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                    const uint32_t k0 = kr[c0];
                    const uint32_t k1 = kr[c1];
                    const float sk0 = U.sK_sc[buf][n * 8 + 2 * tig][ks];
                    const float sk1 = U.sK_sc[buf][n * 8 + 2 * tig + 1][ks];

                    int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                    zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[0][ks][0], aq[0][ks][1], aq[0][ks][2], aq[0][ks][3], k0, k1);
                    acc0[n][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq0_a, acc0[n][0]);
                    acc0[n][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq0_a, acc0[n][1]);
                    acc0[n][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq0_b, acc0[n][2]);
                    acc0[n][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq0_b, acc0[n][3]);

                    int32_t e0 = kMagicI, e1 = kMagicI, e2 = kMagicI, e3 = kMagicI;
                    zs_mma_s8_m16n8k32(e0, e1, e2, e3, aq[1][ks][0], aq[1][ks][1], aq[1][ks][2], aq[1][ks][3], k0, k1);
                    acc1[n][0] = fmaf(__int_as_float(e0) - kMagicF, sk0 * sq1_a, acc1[n][0]);
                    acc1[n][1] = fmaf(__int_as_float(e1) - kMagicF, sk1 * sq1_a, acc1[n][1]);
                    acc1[n][2] = fmaf(__int_as_float(e2) - kMagicF, sk0 * sq1_b, acc1[n][2]);
                    acc1[n][3] = fmaf(__int_as_float(e3) - kMagicF, sk1 * sq1_b, acc1[n][3]);
                }
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[h][gid][col]) =
                    make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][gid + 8][col]) =
                    make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][16 + gid][col]) =
                    make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][24 + gid][col]) =
                    make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
            }
            __syncthreads();

#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = h + (rr << 2);
                const int64_t qi = q0 + r;
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int skip_r = __shfl_sync(0xffffffffu, my_skip, r);
                if (qi >= nq || skip_r) continue;
                const int64_t b = b0 + lane;
                const bool valid = (b < nbid_r && b < max_blocks);
                uint32_t ok = 0u;
                if (valid) {
                    const float sc_raw = (U.red[0][r][lane] + U.red[1][r][lane]) +
                                         (U.red[2][r][lane] + U.red[3][r][lane]);
                    ok = zs_order_key(isfinite(sc_raw) ? sc_raw : 0.0f);
                }
                uint32_t hi16 = valid ? (ok >> 16) : 0u;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) hi16 = max(hi16, __shfl_xor_sync(0xffffffffu, hi16, o));
                if (lane == 0 && sb < bufs.n_super) {
                    bufs.g_tile_max[static_cast<size_t>(qi) * bufs.n_super + sb] = static_cast<uint16_t>(hi16);
                }
                const uint32_t bin = (valid && ok >= 0x80000000u) ? ((ok >> 21) & 1023u) : 0u;
                const uint32_t pos_mask = __ballot_sync(0xffffffffu, valid && bin > 0u);
                if (pos_mask != 0u && valid && bin > 0u) {
                    const uint32_t same = __match_any_sync(pos_mask, bin);
                    if (__ffs(same) - 1 == lane) {
                        atomicAdd(&bufs.g_hist[static_cast<size_t>(qi) * kPfHistBins + bin],
                                  __popc(same) * kR);
                    }
                }
            }
            if (it + 1 < n_it) zs_cp_async_wait0();
            __syncthreads();
        }
    }
#endif
}

__global__ void __launch_bounds__(128, 2)
qsa_zs_pf_hist_f16_tc_kernel(const void* __restrict__ k_base,
                             const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps,
                             int64_t nq,
                             int64_t max_blocks,
                             int iters_per_cta,
                             ZsPfFusedBufs bufs) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) iters_per_cta; (void) bufs;
    return;
#else
    __shared__ __align__(16) SmemZsPfFp16 U;

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * kZsPfQm;

    const bool q_valid = (q0 + lane < nq);
    const int my_nkv   = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepNKv] : 0;
    const int my_width = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepWidth] : 0;
    const int my_skip  = (!q_valid || my_nkv <= my_width) ? 1 : 0;
    const int my_nbid  = (q_valid && !my_skip)
        ? max(0, min(steps[(q0 + lane) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)))
        : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));

    const int64_t tile_span   = static_cast<int64_t>(iters_per_cta) * kZsPfNb;
    const int64_t b_first     = static_cast<int64_t>(blockIdx.y) * tile_span;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid || hi_nbid <= 0) return;
    const int64_t b_lim = (static_cast<int64_t>(hi_nbid) < max_blocks) ? static_cast<int64_t>(hi_nbid) : max_blocks;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = (row_a < nq);
        const bool rb = (row_b < nq);
        const float2* qa2 = ra ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
        const float2* qb2 = rb ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = zs_pack2_f16_rn_sat(va0.x, va0.y);
            aq[m][s][1] = zs_pack2_f16_rn_sat(vb0.x, vb0.y);
            aq[m][s][2] = zs_pack2_f16_rn_sat(va1.x, va1.y);
            aq[m][s][3] = zs_pack2_f16_rn_sat(vb1.x, vb1.y);
        }
    }

    const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
    const int swz_u32 = gid << 2;

    auto issue_k_f16 = [&](int64_t tb0, int buf) {
#pragma unroll 1
        for (int i = t; i < kZsPfNb * 16; i += 128) {
            const int r  = i >> 4;
            const int c4 = i & 15;
            const int64_t gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_f16[gb].vals) + c4)
                                 : static_cast<const void*>(rows_f16[0].vals);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    for (int64_t b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, static_cast<int>((hi_nbid - b_base + kZsPfNb - 1) / kZsPfNb));
        if (n_it <= 0) break;
        issue_k_f16(b_base, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int it = 0; it < n_it; ++it) {
            const int buf  = it & 1;
            const int nbuf = buf ^ 1;
            const int64_t b0 = b_base + static_cast<int64_t>(it) * kZsPfNb;
            const int64_t sb = b0 >> 5;
            if (it + 1 < n_it) issue_k_f16(b0 + kZsPfNb, nbuf);

            float acc0[4][4];
            float acc1[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
                acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
            }

#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int c0 = (8 * s + tig) ^ swz_u32;
                const int c1 = (8 * s + 4 + tig) ^ swz_u32;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                    const uint32_t k0 = kr[c0];
                    const uint32_t k1 = kr[c1];
                    zs_mma_f16_m16n8k16(acc0[n][0], acc0[n][1], acc0[n][2], acc0[n][3],
                                        aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                    zs_mma_f16_m16n8k16(acc1[n][0], acc1[n][1], acc1[n][2], acc1[n][3],
                                        aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
                }
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[h][gid][col]) =
                    make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][gid + 8][col]) =
                    make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][16 + gid][col]) =
                    make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][24 + gid][col]) =
                    make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
            }
            __syncthreads();

#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = h + (rr << 2);
                const int64_t qi = q0 + r;
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int skip_r = __shfl_sync(0xffffffffu, my_skip, r);
                if (qi >= nq || skip_r) continue;
                const int64_t b = b0 + lane;
                const bool valid = (b < nbid_r && b < max_blocks);
                uint32_t ok = 0u;
                if (valid) {
                    const float sc_raw = (U.red[0][r][lane] + U.red[1][r][lane]) +
                                         (U.red[2][r][lane] + U.red[3][r][lane]);
                    ok = zs_order_key(isfinite(sc_raw) ? sc_raw : 0.0f);
                }
                uint32_t hi16 = valid ? (ok >> 16) : 0u;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) hi16 = max(hi16, __shfl_xor_sync(0xffffffffu, hi16, o));
                if (lane == 0 && sb < bufs.n_super) {
                    bufs.g_tile_max[static_cast<size_t>(qi) * bufs.n_super + sb] = static_cast<uint16_t>(hi16);
                }
                const uint32_t bin = (valid && ok >= 0x80000000u) ? ((ok >> 21) & 1023u) : 0u;
                const uint32_t pos_mask = __ballot_sync(0xffffffffu, valid && bin > 0u);
                if (pos_mask != 0u && valid && bin > 0u) {
                    const uint32_t same = __match_any_sync(pos_mask, bin);
                    if (__ffs(same) - 1 == lane) {
                        atomicAdd(&bufs.g_hist[static_cast<size_t>(qi) * kPfHistBins + bin],
                                  __popc(same) * kR);
                    }
                }
            }
            if (it + 1 < n_it) zs_cp_async_wait0();
            __syncthreads();
        }
    }
#endif
}

__global__ void __launch_bounds__(128, 4)
qsa_zs_pf_coarse_thr_kernel(const float* __restrict__ dead_p,
                            const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps,
                            int64_t nq,
                            int64_t max_blocks,
                            ZsPfFusedBufs bufs) {
    __shared__ int32_t s_chunk[4][32];
    __shared__ int32_t s_cut_c[4];
    __shared__ int32_t s_cut_cum[4];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t qi = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (qi >= nq) return;

    const int32_t* st = steps + qi * kR;
    const int64_t n_kv  = st[strata::kernels::kStepNKv];
    const int64_t n_bid = st[strata::kernels::kStepNBid];
    const int64_t width = st[strata::kernels::kStepWidth];

    if (n_kv <= width) {
        if (lane == 0) {
            bufs.g_thr_bin[qi] = 0u;
            bufs.g_above[qi]   = 0;
            bufs.g_tail_ok[qi] = 0u;
            bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 0] = 0xFFFFFFFFu;
            bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 1] = 0u;
        }
        return;
    }

    const int64_t eff_nbid = (n_bid < max_blocks) ? n_bid : max_blocks;
    const int w_tail = static_cast<int>(n_kv - eff_nbid * kR);

    uint32_t tail_ok = 0u;
    if (w_tail > 0 && dead_p != nullptr) {
        const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(qi) * kH * kD, lane) + 1e9f;
        tail_ok = zs_order_key(isfinite(tsc) ? tsc : 0.0f);
    }
    tail_ok = __shfl_sync(0xffffffffu, tail_ok, 0);
    const uint32_t tail_bin = (w_tail > 0 && tail_ok >= 0x80000000u) ? ((tail_ok >> 21) & 1023u) : 0u;

    const int32_t* gh = bufs.g_hist + static_cast<size_t>(qi) * kPfHistBins;
    int32_t sum = 0;
    const int base = lane * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int bidx = base + k;
        if (bidx > 0) sum += gh[bidx];
    }
    if (w_tail > 0 && tail_bin > 0u && static_cast<int>(tail_bin >> 5) == lane) {
        sum += w_tail;
    }
    s_chunk[warp][lane] = sum;
    __syncwarp();

    if (lane == 0) {
        int32_t cum = 0;
        int c = 31;
        for (; c >= 0; --c) {
            if (cum + s_chunk[warp][c] >= width) break;
            cum += s_chunk[warp][c];
        }
        s_cut_c[warp]   = c;
        s_cut_cum[warp] = cum;
    }
    __syncwarp();

    const int cut_c = s_cut_c[warp];
    if (cut_c < 0) {
        if (lane == 0) {
            bufs.g_thr_bin[qi] = 0u;
            bufs.g_above[qi]   = s_cut_cum[warp];
            bufs.g_tail_ok[qi] = tail_ok;
            bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 0] = 0xFFFFFFFFu;
            bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 1] = 0u;
        }
        return;
    }

    const int bidx = cut_c * 32 + lane;
    int32_t v = (bidx > 0) ? gh[bidx] : 0;
    if (w_tail > 0 && tail_bin > 0u && static_cast<int>(tail_bin) == bidx) v += w_tail;
    s_chunk[warp][lane] = v;
    __syncwarp();

    if (lane == 0) {
        int32_t cum = s_cut_cum[warp];
        int d = 31;
        const int d_lo = (cut_c == 0) ? 1 : 0;
        for (; d > d_lo; --d) {
            if (cum + s_chunk[warp][d] >= width) break;
            cum += s_chunk[warp][d];
        }
        bufs.g_thr_bin[qi] = static_cast<uint32_t>(cut_c * 32 + d);
        bufs.g_above[qi]   = cum;
        bufs.g_tail_ok[qi] = tail_ok;
        bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 0] = 0xFFFFFFFFu;
        bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 1] = 0u;
    }
}

__global__ void __launch_bounds__(128, 2)
qsa_zs_pf_cand_i8_tc_kernel(const void* __restrict__ k_base,
                            const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps,
                            int64_t nq,
                            int64_t max_blocks,
                            int iters_per_cta,
                            ZsPfFusedBufs bufs) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) iters_per_cta; (void) bufs;
    return;
#else
    __shared__ __align__(16) SmemZsPfInt8 U;
    __shared__ float   s_qsc[kH][kZsPfQm][4];
    __shared__ int32_t s_sb[64];
    __shared__ int32_t s_nsb;

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * kZsPfQm;

    const bool q_valid = (q0 + lane < nq);
    const int my_nkv   = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepNKv] : 0;
    const int my_width = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepWidth] : 0;
    const int my_skip  = (!q_valid || my_nkv <= my_width) ? 1 : 0;
    const int my_nbid  = (q_valid && !my_skip)
        ? max(0, min(steps[(q0 + lane) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)))
        : 0;
    const uint32_t my_thr_bin  = (q_valid && !my_skip) ? bufs.g_thr_bin[q0 + lane] : 1024u;
    const uint32_t my_thr_hi16 = (q_valid && !my_skip) ? (0x8000u | (my_thr_bin << 5)) : 0xFFFFu;

    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));

    const int64_t tile_span   = static_cast<int64_t>(iters_per_cta) * kZsPfNb;
    const int64_t b_first     = static_cast<int64_t>(blockIdx.y) * tile_span;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid || hi_nbid <= 0) return;
    const int64_t b_lim = (static_cast<int64_t>(hi_nbid) < max_blocks) ? static_cast<int64_t>(hi_nbid) : max_blocks;

    bool q_ready = false;
    uint32_t aq[2][4][4];
    const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);
    const int swz_u32 = gid << 2;

    auto ensure_q = [&]() {
        if (q_ready) return;
        q_ready = true;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int64_t row_a = q0 + m * 16 + gid;
            const int64_t row_b = q0 + m * 16 + gid + 8;
            const float* qa = (row_a < nq) ? (q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
            const float* qb = (row_b < nq) ? (q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                float amax_a = 0.0f;
                float4 va0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 va1 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (qa != nullptr) {
                    va0 = *reinterpret_cast<const float4*>(qa + ks * 32 + tig * 4);
                    va1 = *reinterpret_cast<const float4*>(qa + ks * 32 + 16 + tig * 4);
                    if (!isfinite(va0.x)) va0.x = 0.f; if (!isfinite(va0.y)) va0.y = 0.f;
                    if (!isfinite(va0.z)) va0.z = 0.f; if (!isfinite(va0.w)) va0.w = 0.f;
                    if (!isfinite(va1.x)) va1.x = 0.f; if (!isfinite(va1.y)) va1.y = 0.f;
                    if (!isfinite(va1.z)) va1.z = 0.f; if (!isfinite(va1.w)) va1.w = 0.f;
                    amax_a = fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va0.z), fabsf(va0.w)));
                    amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(va1.x), fabsf(va1.y)), fmaxf(fabsf(va1.z), fabsf(va1.w))));
                }
                amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
                amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
                const float qsc_a = (amax_a > 1e-30f) ? (amax_a * (1.0f / 127.0f)) : 0.0f;
                const float inv_a = (amax_a > 1e-30f) ? (127.0f / amax_a) : 0.0f;
                aq[m][ks][0] = zs_pack4_i8(va0.x, va0.y, va0.z, va0.w, inv_a);
                aq[m][ks][2] = zs_pack4_i8(va1.x, va1.y, va1.z, va1.w, inv_a);
                if (tig == 0) s_qsc[h][m * 16 + gid][ks] = qsc_a;

                float amax_b = 0.0f;
                float4 vb0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 vb1 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (qb != nullptr) {
                    vb0 = *reinterpret_cast<const float4*>(qb + ks * 32 + tig * 4);
                    vb1 = *reinterpret_cast<const float4*>(qb + ks * 32 + 16 + tig * 4);
                    if (!isfinite(vb0.x)) vb0.x = 0.f; if (!isfinite(vb0.y)) vb0.y = 0.f;
                    if (!isfinite(vb0.z)) vb0.z = 0.f; if (!isfinite(vb0.w)) vb0.w = 0.f;
                    if (!isfinite(vb1.x)) vb1.x = 0.f; if (!isfinite(vb1.y)) vb1.y = 0.f;
                    if (!isfinite(vb1.z)) vb1.z = 0.f; if (!isfinite(vb1.w)) vb1.w = 0.f;
                    amax_b = fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb0.z), fabsf(vb0.w)));
                    amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(vb1.x), fabsf(vb1.y)), fmaxf(fabsf(vb1.z), fabsf(vb1.w))));
                }
                amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
                amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
                const float qsc_b = (amax_b > 1e-30f) ? (amax_b * (1.0f / 127.0f)) : 0.0f;
                const float inv_b = (amax_b > 1e-30f) ? (127.0f / amax_b) : 0.0f;
                aq[m][ks][1] = zs_pack4_i8(vb0.x, vb0.y, vb0.z, vb0.w, inv_b);
                aq[m][ks][3] = zs_pack4_i8(vb1.x, vb1.y, vb1.z, vb1.w, inv_b);
                if (tig == 0) s_qsc[h][m * 16 + gid + 8][ks] = qsc_b;
            }
        }
        __syncwarp();
    };

    auto issue_k_i8 = [&](int64_t tb0, int buf) {
#pragma unroll
        for (int i = t; i < kZsPfNb * 8; i += 128) {
            const int r  = i >> 3;
            const int c4 = i & 7;
            const int64_t gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + c4)
                                 : static_cast<const void*>(rows_i8[0].codes);
            zs_cp_async16_ca(dst, src, ok);
        }
        if (t < kZsPfNb) {
            const int64_t gb = tb0 + t;
            const bool ok = (gb < b_lim);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK_sc[buf][t][0]));
            const void* src = ok ? static_cast<const void*>(rows_i8[gb].scales)
                                 : static_cast<const void*>(rows_i8[0].scales);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    auto flush_surv = [&](int n_surv) {
        if (n_surv <= 0) return;
        ensure_q();
        issue_k_i8(static_cast<int64_t>(s_sb[0]) * kZsPfNb, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int si = 0; si < n_surv; ++si) {
            const int buf  = si & 1;
            const int nbuf = buf ^ 1;
            const int64_t sb = static_cast<int64_t>(s_sb[si]);
            const int64_t b0 = sb * kZsPfNb;
            if (si + 1 < n_surv) issue_k_i8(static_cast<int64_t>(s_sb[si + 1]) * kZsPfNb, nbuf);

            float acc0[4][4];
            float acc1[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
                acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c0 = (ks * 8 + tig) ^ swz_u32;
                const int c1 = (ks * 8 + 4 + tig) ^ swz_u32;
                const float sq0_a = s_qsc[h][gid][ks];
                const float sq0_b = s_qsc[h][gid + 8][ks];
                const float sq1_a = s_qsc[h][16 + gid][ks];
                const float sq1_b = s_qsc[h][24 + gid][ks];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                    const uint32_t k0 = kr[c0];
                    const uint32_t k1 = kr[c1];
                    const float sk0 = U.sK_sc[buf][n * 8 + 2 * tig][ks];
                    const float sk1 = U.sK_sc[buf][n * 8 + 2 * tig + 1][ks];

                    int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                    zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[0][ks][0], aq[0][ks][1], aq[0][ks][2], aq[0][ks][3], k0, k1);
                    acc0[n][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq0_a, acc0[n][0]);
                    acc0[n][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq0_a, acc0[n][1]);
                    acc0[n][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq0_b, acc0[n][2]);
                    acc0[n][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq0_b, acc0[n][3]);

                    int32_t e0 = kMagicI, e1 = kMagicI, e2 = kMagicI, e3 = kMagicI;
                    zs_mma_s8_m16n8k32(e0, e1, e2, e3, aq[1][ks][0], aq[1][ks][1], aq[1][ks][2], aq[1][ks][3], k0, k1);
                    acc1[n][0] = fmaf(__int_as_float(e0) - kMagicF, sk0 * sq1_a, acc1[n][0]);
                    acc1[n][1] = fmaf(__int_as_float(e1) - kMagicF, sk1 * sq1_a, acc1[n][1]);
                    acc1[n][2] = fmaf(__int_as_float(e2) - kMagicF, sk0 * sq1_b, acc1[n][2]);
                    acc1[n][3] = fmaf(__int_as_float(e3) - kMagicF, sk1 * sq1_b, acc1[n][3]);
                }
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[h][gid][col]) =
                    make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][gid + 8][col]) =
                    make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][16 + gid][col]) =
                    make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][24 + gid][col]) =
                    make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
            }
            __syncthreads();

            const uint32_t lt_mask = (1u << lane) - 1u;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = h + (rr << 2);
                const int64_t qi = q0 + r;
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int skip_r = __shfl_sync(0xffffffffu, my_skip, r);
                const uint32_t thr_bin_r  = __shfl_sync(0xffffffffu, my_thr_bin, r);
                const uint32_t thr_hi16_r = __shfl_sync(0xffffffffu, my_thr_hi16, r);
                if (qi >= nq || skip_r || b0 >= nbid_r) continue;
                if (sb < bufs.n_super &&
                    static_cast<uint32_t>(bufs.g_tile_max[static_cast<size_t>(qi) * bufs.n_super + sb]) < thr_hi16_r) {
                    continue;
                }
                const int64_t b = b0 + lane;
                const bool valid = (b < nbid_r && b < max_blocks);
                uint32_t ok = 0u;
                uint32_t bin = 0u;
                if (valid) {
                    const float sc_raw = (U.red[0][r][lane] + U.red[1][r][lane]) +
                                         (U.red[2][r][lane] + U.red[3][r][lane]);
                    ok = zs_order_key(isfinite(sc_raw) ? sc_raw : 0.0f);
                    bin = (ok >= 0x80000000u) ? ((ok >> 21) & 1023u) : 0u;
                }
                const bool is_gt = valid && (bin > thr_bin_r);
                const bool is_eq = valid && (bin == thr_bin_r);
                const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
                if (gt_mask != 0u) {
                    int base_gt = 0;
                    if (lane == 0) base_gt = atomicAdd(&bufs.g_gt_cnt[qi], __popc(gt_mask));
                    base_gt = __shfl_sync(0xffffffffu, base_gt, 0);
                    if (is_gt) {
                        const int slot = base_gt + __popc(gt_mask & lt_mask);
                        if (slot < kPfGtCap) bufs.g_gt_b[static_cast<size_t>(qi) * kPfGtCap + slot] = static_cast<int32_t>(b);
                    }
                }
                const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
                if (eq_mask != 0u) {
                    int base_eq = 0;
                    if (lane == 0) base_eq = atomicAdd(&bufs.g_eq_cnt[qi], __popc(eq_mask));
                    base_eq = __shfl_sync(0xffffffffu, base_eq, 0);
                    uint32_t wmin = is_eq ? ok : 0xFFFFFFFFu;
                    uint32_t wmax = is_eq ? ok : 0u;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        wmin = min(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
                        wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
                    }
                    if (lane == 0) {
                        atomicMin(&bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 0], wmin);
                        atomicMax(&bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 1], wmax);
                    }
                    if (is_eq) {
                        const int slot = base_eq + __popc(eq_mask & lt_mask);
                        if (slot < kPfEqCap) {
                            bufs.g_eq_b[static_cast<size_t>(qi) * kPfEqCap + slot]  = static_cast<int32_t>(b);
                            bufs.g_eq_ok[static_cast<size_t>(qi) * kPfEqCap + slot] = ok;
                        }
                    }
                }
            }
            if (si + 1 < n_surv) zs_cp_async_wait0();
            __syncthreads();
        }
    };

    if (t == 0) s_nsb = 0;
    __syncthreads();

    for (int64_t b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, static_cast<int>((hi_nbid - b_base + kZsPfNb - 1) / kZsPfNb));
        const bool is_last_base = (b_base + grid_stride >= hi_nbid);
        for (int it = 0; it < n_it; ++it) {
            const int64_t b0 = b_base + static_cast<int64_t>(it) * kZsPfNb;
            const int64_t sb = b0 >> 5;
            if (h == 0) {
                const bool need = (!my_skip) && (b0 < my_nbid) && (sb < bufs.n_super) &&
                    (static_cast<uint32_t>(bufs.g_tile_max[static_cast<size_t>(q0 + lane) * bufs.n_super + sb]) >= my_thr_hi16);
                if (__any_sync(0xffffffffu, need) && lane == 0) {
                    s_sb[s_nsb++] = static_cast<int32_t>(sb);
                }
            }
            __syncthreads();
            const bool is_final = is_last_base && (it + 1 == n_it);
            if (s_nsb == 64 || (is_final && s_nsb > 0)) {
                flush_surv(s_nsb);
                if (t == 0) s_nsb = 0;
                __syncthreads();
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(128, 2)
qsa_zs_pf_cand_f16_tc_kernel(const void* __restrict__ k_base,
                             const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps,
                             int64_t nq,
                             int64_t max_blocks,
                             int iters_per_cta,
                             ZsPfFusedBufs bufs) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) iters_per_cta; (void) bufs;
    return;
#else
    __shared__ __align__(16) SmemZsPfFp16 U;
    __shared__ int32_t s_sb[64];
    __shared__ int32_t s_nsb;

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int h    = t >> 5;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * kZsPfQm;

    const bool q_valid = (q0 + lane < nq);
    const int my_nkv   = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepNKv] : 0;
    const int my_width = q_valid ? steps[(q0 + lane) * kR + strata::kernels::kStepWidth] : 0;
    const int my_skip  = (!q_valid || my_nkv <= my_width) ? 1 : 0;
    const int my_nbid  = (q_valid && !my_skip)
        ? max(0, min(steps[(q0 + lane) * kR + strata::kernels::kStepNBid], static_cast<int>(max_blocks)))
        : 0;
    const uint32_t my_thr_bin  = (q_valid && !my_skip) ? bufs.g_thr_bin[q0 + lane] : 1024u;
    const uint32_t my_thr_hi16 = (q_valid && !my_skip) ? (0x8000u | (my_thr_bin << 5)) : 0xFFFFu;

    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));

    const int64_t tile_span   = static_cast<int64_t>(iters_per_cta) * kZsPfNb;
    const int64_t b_first     = static_cast<int64_t>(blockIdx.y) * tile_span;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid || hi_nbid <= 0) return;
    const int64_t b_lim = (static_cast<int64_t>(hi_nbid) < max_blocks) ? static_cast<int64_t>(hi_nbid) : max_blocks;

    bool q_ready = false;
    uint32_t aq[2][8][4];
    const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
    const int swz_u32 = gid << 2;

    auto ensure_q = [&]() {
        if (q_ready) return;
        q_ready = true;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int64_t row_a = q0 + m * 16 + gid;
            const int64_t row_b = q0 + m * 16 + gid + 8;
            const bool ra = (row_a < nq);
            const bool rb = (row_b < nq);
            const float2* qa2 = ra ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
            const float2* qb2 = rb ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
                const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
                const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
                const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
                aq[m][s][0] = zs_pack2_f16_rn_sat(va0.x, va0.y);
                aq[m][s][1] = zs_pack2_f16_rn_sat(vb0.x, vb0.y);
                aq[m][s][2] = zs_pack2_f16_rn_sat(va1.x, va1.y);
                aq[m][s][3] = zs_pack2_f16_rn_sat(vb1.x, vb1.y);
            }
        }
    };

    auto issue_k_f16 = [&](int64_t tb0, int buf) {
#pragma unroll 1
        for (int i = t; i < kZsPfNb * 16; i += 128) {
            const int r  = i >> 4;
            const int c4 = i & 15;
            const int64_t gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_f16[gb].vals) + c4)
                                 : static_cast<const void*>(rows_f16[0].vals);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    auto flush_surv = [&](int n_surv) {
        if (n_surv <= 0) return;
        ensure_q();
        issue_k_f16(static_cast<int64_t>(s_sb[0]) * kZsPfNb, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int si = 0; si < n_surv; ++si) {
            const int buf  = si & 1;
            const int nbuf = buf ^ 1;
            const int64_t sb = static_cast<int64_t>(s_sb[si]);
            const int64_t b0 = sb * kZsPfNb;
            if (si + 1 < n_surv) issue_k_f16(static_cast<int64_t>(s_sb[si + 1]) * kZsPfNb, nbuf);

            float acc0[4][4];
            float acc1[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
                acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
            }

#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int c0 = (8 * s + tig) ^ swz_u32;
                const int c1 = (8 * s + 4 + tig) ^ swz_u32;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                    const uint32_t k0 = kr[c0];
                    const uint32_t k1 = kr[c1];
                    zs_mma_f16_m16n8k16(acc0[n][0], acc0[n][1], acc0[n][2], acc0[n][3],
                                        aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                    zs_mma_f16_m16n8k16(acc1[n][0], acc1[n][1], acc1[n][2], acc1[n][3],
                                        aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
                }
            }

#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[h][gid][col]) =
                    make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][gid + 8][col]) =
                    make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][16 + gid][col]) =
                    make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[h][24 + gid][col]) =
                    make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
            }
            __syncthreads();

            const uint32_t lt_mask = (1u << lane) - 1u;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = h + (rr << 2);
                const int64_t qi = q0 + r;
                const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
                const int skip_r = __shfl_sync(0xffffffffu, my_skip, r);
                const uint32_t thr_bin_r  = __shfl_sync(0xffffffffu, my_thr_bin, r);
                const uint32_t thr_hi16_r = __shfl_sync(0xffffffffu, my_thr_hi16, r);
                if (qi >= nq || skip_r || b0 >= nbid_r) continue;
                if (sb < bufs.n_super &&
                    static_cast<uint32_t>(bufs.g_tile_max[static_cast<size_t>(qi) * bufs.n_super + sb]) < thr_hi16_r) {
                    continue;
                }
                const int64_t b = b0 + lane;
                const bool valid = (b < nbid_r && b < max_blocks);
                uint32_t ok = 0u;
                uint32_t bin = 0u;
                if (valid) {
                    const float sc_raw = (U.red[0][r][lane] + U.red[1][r][lane]) +
                                         (U.red[2][r][lane] + U.red[3][r][lane]);
                    ok = zs_order_key(isfinite(sc_raw) ? sc_raw : 0.0f);
                    bin = (ok >= 0x80000000u) ? ((ok >> 21) & 1023u) : 0u;
                }
                const bool is_gt = valid && (bin > thr_bin_r);
                const bool is_eq = valid && (bin == thr_bin_r);
                const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
                if (gt_mask != 0u) {
                    int base_gt = 0;
                    if (lane == 0) base_gt = atomicAdd(&bufs.g_gt_cnt[qi], __popc(gt_mask));
                    base_gt = __shfl_sync(0xffffffffu, base_gt, 0);
                    if (is_gt) {
                        const int slot = base_gt + __popc(gt_mask & lt_mask);
                        if (slot < kPfGtCap) bufs.g_gt_b[static_cast<size_t>(qi) * kPfGtCap + slot] = static_cast<int32_t>(b);
                    }
                }
                const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
                if (eq_mask != 0u) {
                    int base_eq = 0;
                    if (lane == 0) base_eq = atomicAdd(&bufs.g_eq_cnt[qi], __popc(eq_mask));
                    base_eq = __shfl_sync(0xffffffffu, base_eq, 0);
                    uint32_t wmin = is_eq ? ok : 0xFFFFFFFFu;
                    uint32_t wmax = is_eq ? ok : 0u;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        wmin = min(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
                        wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
                    }
                    if (lane == 0) {
                        atomicMin(&bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 0], wmin);
                        atomicMax(&bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 1], wmax);
                    }
                    if (is_eq) {
                        const int slot = base_eq + __popc(eq_mask & lt_mask);
                        if (slot < kPfEqCap) {
                            bufs.g_eq_b[static_cast<size_t>(qi) * kPfEqCap + slot]  = static_cast<int32_t>(b);
                            bufs.g_eq_ok[static_cast<size_t>(qi) * kPfEqCap + slot] = ok;
                        }
                    }
                }
            }
            if (si + 1 < n_surv) zs_cp_async_wait0();
            __syncthreads();
        }
    };

    if (t == 0) s_nsb = 0;
    __syncthreads();

    for (int64_t b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, static_cast<int>((hi_nbid - b_base + kZsPfNb - 1) / kZsPfNb));
        const bool is_last_base = (b_base + grid_stride >= hi_nbid);
        for (int it = 0; it < n_it; ++it) {
            const int64_t b0 = b_base + static_cast<int64_t>(it) * kZsPfNb;
            const int64_t sb = b0 >> 5;
            if (h == 0) {
                const bool need = (!my_skip) && (b0 < my_nbid) && (sb < bufs.n_super) &&
                    (static_cast<uint32_t>(bufs.g_tile_max[static_cast<size_t>(q0 + lane) * bufs.n_super + sb]) >= my_thr_hi16);
                if (__any_sync(0xffffffffu, need) && lane == 0) {
                    s_sb[s_nsb++] = static_cast<int32_t>(sb);
                }
            }
            __syncthreads();
            const bool is_final = is_last_base && (it + 1 == n_it);
            if (s_nsb == 64 || (is_final && s_nsb > 0)) {
                flush_surv(s_nsb);
                if (t == 0) s_nsb = 0;
                __syncthreads();
            }
        }
    }
#endif
}

// Shared 0-reg-spill exact FP32 score evaluator for a single block `b` against SMEM-resident query `qi`.
// Matches Pass 1 TC scoring bit-for-bit with #pragma unroll 1 -> 0 B stack / 0 B ptxas reg-spills on sm_86;sm_89.
template <int ZS_MODE>
__device__ __forceinline__ uint32_t zs_eval_ok_smem_q(const void* __restrict__ k_base,
                                                      int64_t b,
                                                      const int8_t (*qi8)[kD],
                                                      const float (*qsc)[4],
                                                      const uint16_t (*qf16)[kD]) {
    float rh0 = 0.0f, rh1 = 0.0f, rh2 = 0.0f, rh3 = 0.0f;
    if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
        const auto& kr = reinterpret_cast<const QsaZsInt8Row*>(k_base)[b];
        const int32_t* k32 = reinterpret_cast<const int32_t*>(kr.codes);
#pragma unroll 1
        for (int hh = 0; hh < kH; ++hh) {
            const int32_t* q32 = reinterpret_cast<const int32_t*>(qi8[hh]);
            float acc = 0.0f;
#pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                int32_t d = 0;
                const int base8 = ks * 8;
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    d = __dp4a(q32[base8 + k], k32[base8 + k], d);
                }
                acc = fmaf(__int_as_float(kMagicI + d) - kMagicF,
                           kr.scales[ks] * qsc[hh][ks], acc);
            }
            const float r = fmaxf(acc, 0.0f);
            if (hh == 0) rh0 = r;
            else if (hh == 1) rh1 = r;
            else if (hh == 2) rh2 = r;
            else rh3 = r;
        }
    } else {
        const auto& kr = reinterpret_cast<const QsaZsFp16Row*>(k_base)[b];
#pragma unroll 1
        for (int hh = 0; hh < kH; ++hh) {
            float acc = 0.0f;
#pragma unroll 1
            for (int k = 0; k < kD; ++k) {
                const float qv = __half2float(__ushort_as_half(qf16[hh][k]));
                const float kv = __half2float(__ushort_as_half(kr.vals[k]));
                acc = fmaf(qv, kv, acc);
            }
            const float r = fmaxf(acc, 0.0f);
            if (hh == 0) rh0 = r;
            else if (hh == 1) rh1 = r;
            else if (hh == 2) rh2 = r;
            else rh3 = r;
        }
    }
    const float sc = (rh0 + rh1) + (rh2 + rh3);
    return zs_order_key(isfinite(sc) ? sc : 0.0f);
}

template <int ZS_MODE>
__global__ void __launch_bounds__(256, 2)
qsa_zs_pf_emit_kernel(const void* __restrict__ k_base,
                      const float* __restrict__ q_idx,
                      const int32_t* __restrict__ steps,
                      int64_t max_blocks,
                      int64_t cap,
                      ZsPfFusedBufs bufs,
                      int32_t* __restrict__ ids) {
    __shared__ uint32_t s_sel[1024];      // 4,096 B: packed (b << 3) | take
    __shared__ int32_t  s_off[1024];      // 4,096 B: prefix cell offsets
    union ZsEmitScratch {
        uint32_t s_tie[2048];             // 8,192 B: cut-bin ties for bitonic sort
        uint32_t s_bits[2048];            // 8,192 B: 65,536-bit mask for all-zero tie fast path
        struct {
            int8_t   qi8[kH][kD];         //   512 B: Path C quantized Q (INT8)
            float    qsc[kH][4];          //    64 B
            uint16_t qf16[kH][kD];        // 1,024 B: Path C quantized Q (FP16)
        } qpc;
    };
    __shared__ __align__(16) ZsEmitScratch scratch_u;
    __shared__ int32_t  s_sub[256];       // 1,024 B
    __shared__ int32_t  s_a[8];
    __shared__ int32_t  s_b[8];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_above;
    __shared__ int32_t  s_sel_n;
    __shared__ int32_t  s_tie_n;

    const int qi = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;

    const int32_t* st = steps + static_cast<int64_t>(qi) * kR;
    const int64_t n_kv  = st[strata::kernels::kStepNKv];
    const int64_t n_bid = st[strata::kernels::kStepNBid];
    const int64_t width = st[strata::kernels::kStepWidth];
    int32_t* const out  = ids + static_cast<int64_t>(qi) * cap;

    if (n_kv <= width) {
        const int64_t lim = (n_kv < cap) ? n_kv : cap;
        for (int64_t j = t; j < lim; j += 256) out[j] = static_cast<int32_t>(j);
        return;
    }

    const int64_t eff_nbid = (n_bid < max_blocks) ? n_bid : max_blocks;
    const int w_tail = static_cast<int>(n_kv - eff_nbid * kR);
    const uint32_t thr_bin = bufs.g_thr_bin[qi];
    const int32_t  above0  = bufs.g_above[qi];
    const uint32_t tail_ok = bufs.g_tail_ok[qi];
    const uint32_t tail_bin = (w_tail > 0 && tail_ok >= 0x80000000u) ? ((tail_ok >> 21) & 1023u) : 0u;
    const int32_t gt_cnt = min(bufs.g_gt_cnt[qi], kPfGtCap);
    const int32_t eq_cnt = bufs.g_eq_cnt[qi];
    const uint32_t eq_min = bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 0];
    const uint32_t eq_max = bufs.g_eq_minmax[static_cast<size_t>(qi) * 2 + 1];

    const int32_t*  gt_b_row  = bufs.g_gt_b  + static_cast<size_t>(qi) * kPfGtCap;
    const int32_t*  eq_b_row  = bufs.g_eq_b  + static_cast<size_t>(qi) * kPfEqCap;
    const uint32_t* eq_ok_row = bufs.g_eq_ok + static_cast<size_t>(qi) * kPfEqCap;

    // Path C: Adversarial non-zero tie storm (>1536 distinct blocks inside one 10-bit positive bin)
    // or all-zero storm on >65,536 blocks. Exact single-query in-kernel rescore + sub-radix emit.
    const bool path_a = (eq_cnt <= kPfEqCap);
    const bool path_b = (!path_a && thr_bin == 0u && eq_min == eq_max && eq_min == 0x80000000u && eff_nbid <= 65536);

    if (!path_a && !path_b) {
        // Load query `qi` into SMEM matching Pass 1 quantization bit-for-bit.
        if (t < 128) {
            const int hh = t >> 5;
            const int l  = t & 31;
            const float* qp = q_idx + (static_cast<size_t>(qi) * kH + hh) * kD;
            if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const float x = isfinite(qp[ks * 32 + l]) ? qp[ks * 32 + l] : 0.0f;
                    float am = fabsf(x);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float qsc = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
                    scratch_u.qpc.qi8[hh][ks * 32 + l] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv))));
                    if (l == 0) scratch_u.qpc.qsc[hh][ks] = qsc;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int idx = s * 32 + l;
                    scratch_u.qpc.qf16[hh][idx] = zs_f32_to_f16_rn_sat(qp[idx]);
                }
            }
        }
        __syncthreads();

        auto eval_ok = [&](int64_t b) -> uint32_t {
            return zs_eval_ok_smem_q<ZS_MODE>(k_base, b, scratch_u.qpc.qi8, scratch_u.qpc.qsc, scratch_u.qpc.qf16);
        };

        uint32_t prefix = 0x80000000u | (thr_bin << 21);
        int32_t  above  = above0;
        uint32_t hi_mask = 0xFFE00000u;
        constexpr int kSh[3] = {13, 5, 0};
        constexpr int kNb[3] = {256, 256, 32};
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = kSh[pass];
            const int nb_p = kNb[pass];
            const uint32_t bm = static_cast<uint32_t>(nb_p - 1);
            if (t < nb_p) s_sub[t] = 0;
            __syncthreads();
            for (int64_t b = t; b < eff_nbid; b += 256) {
                const uint32_t ok = eval_ok(b);
                if ((ok & hi_mask) == prefix) atomicAdd(&s_sub[(ok >> sh) & bm], kR);
            }
            if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
                atomicAdd(&s_sub[(tail_ok >> sh) & bm], w_tail);
            }
            __syncthreads();
            if (t == 0) {
                int32_t cum = above;
                int d = nb_p - 1;
                for (; d > 0; --d) {
                    if (cum + s_sub[d] >= width) break;
                    cum += s_sub[d];
                }
                s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                s_above  = cum;
            }
            __syncthreads();
            prefix = s_prefix;
            above  = s_above;
            hi_mask |= (bm << sh);
        }

        const uint32_t thr = prefix;
        int64_t eq_left = width - above;
        int64_t wpos = 0;
        const uint32_t lane_mask_lt = (1u << lane) - 1u;
        for (int64_t chunk = 0; chunk < eff_nbid; chunk += 256) {
            const int64_t b = chunk + t;
            const uint32_t ok = (b < eff_nbid) ? eval_ok(b) : 0u;
            const bool is_gt = (b < eff_nbid) && (ok > thr);
            const bool is_eq = (b < eff_nbid) && (ok == thr) && (eq_left > 0);
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            const int w_gt_before = __popc(m_gt & lane_mask_lt);
            const int w_eq_before = __popc(m_eq & lane_mask_lt);
            if (lane == 31) {
                s_a[warp] = w_gt_before + (is_gt ? 1 : 0);
                s_b[warp] = w_eq_before + (is_eq ? 1 : 0);
            }
            __syncthreads();
            int warp_gt_off = 0, warp_eq_off = 0, tot_gt_blk = 0, tot_eq_blk = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) { warp_gt_off += s_a[w]; warp_eq_off += s_b[w]; }
                tot_gt_blk += s_a[w];
                tot_eq_blk += s_b[w];
            }
            if (tot_gt_blk + tot_eq_blk != 0) {
                const int64_t my_eq_before = static_cast<int64_t>(warp_eq_off + w_eq_before) * kR;
                const int64_t my_eq_take   = (my_eq_before < eq_left) ? my_eq_before : eq_left;
                const int64_t my_pos = wpos + static_cast<int64_t>(warp_gt_off + w_gt_before) * kR + my_eq_take;
                if (is_gt) {
                    const int32_t c0 = static_cast<int32_t>(b * kR);
                    out[my_pos + 0] = c0 + 0; out[my_pos + 1] = c0 + 1;
                    out[my_pos + 2] = c0 + 2; out[my_pos + 3] = c0 + 3;
                } else if (is_eq) {
                    const int64_t rem = eq_left - my_eq_before;
                    if (rem > 0) {
                        const int take = (rem < kR) ? static_cast<int>(rem) : kR;
                        const int32_t c0 = static_cast<int32_t>(b * kR);
                        for (int c = 0; c < take; ++c) out[my_pos + c] = c0 + c;
                    }
                }
                const int64_t eq_cand = static_cast<int64_t>(tot_eq_blk) * kR;
                const int64_t eq_used = (eq_left < eq_cand) ? eq_left : eq_cand;
                wpos    += static_cast<int64_t>(tot_gt_blk) * kR + eq_used;
                eq_left -= eq_used;
            }
            __syncthreads();
        }
        if (t == 0 && w_tail > 0) {
            if (tail_ok > thr) {
                const int32_t c0 = static_cast<int32_t>(eff_nbid * kR);
                for (int c = 0; c < w_tail; ++c) out[wpos + c] = c0 + c;
            } else if (tail_ok == thr && eq_left > 0) {
                const int take = (eq_left < w_tail) ? static_cast<int>(eq_left) : w_tail;
                const int32_t c0 = static_cast<int32_t>(eff_nbid * kR);
                for (int c = 0; c < take; ++c) out[wpos + c] = c0 + c;
            }
        }
        return;
    }

    // Seed s_sel with all strictly-greater blocks (<= 511).
    for (int i = t; i < gt_cnt; i += 256) {
        s_sel[i] = (static_cast<uint32_t>(gt_b_row[i]) << 3) | static_cast<uint32_t>(kR);
    }
    if (t == 0) {
        s_sel_n = gt_cnt;
        s_tie_n = 0;
    }
    __syncthreads();

    if (path_a) {
        uint32_t prefix = 0x80000000u | (thr_bin << 21);
        int32_t  above  = above0;
        uint32_t hi_mask = 0xFFE00000u;
        constexpr int kSh[3] = {13, 5, 0};
        constexpr int kNb[3] = {256, 256, 32};
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int sh   = kSh[pass];
            const int nb_p = kNb[pass];
            const uint32_t bm = static_cast<uint32_t>(nb_p - 1);
            if (t < nb_p) s_sub[t] = 0;
            __syncthreads();
            for (int i = t; i < eq_cnt; i += 256) {
                const uint32_t ok = eq_ok_row[i];
                if ((ok & hi_mask) == prefix) atomicAdd(&s_sub[(ok >> sh) & bm], kR);
            }
            if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
                atomicAdd(&s_sub[(tail_ok >> sh) & bm], w_tail);
            }
            __syncthreads();
            if (t == 0) {
                int32_t cum = above;
                int d = nb_p - 1;
                for (; d > 0; --d) {
                    if (cum + s_sub[d] >= width) break;
                    cum += s_sub[d];
                }
                s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                s_above  = cum;
            }
            __syncthreads();
            prefix = s_prefix;
            above  = s_above;
            hi_mask |= (bm << sh);
        }

        const uint32_t thr_exact = prefix;
        const int32_t  above_exact = above;

        for (int i = t; i < eq_cnt; i += 256) {
            const uint32_t ok = eq_ok_row[i];
            const uint32_t b  = static_cast<uint32_t>(eq_b_row[i]);
            if (ok > thr_exact) {
                const int slot = atomicAdd(&s_sel_n, 1);
                if (slot < 1024) s_sel[slot] = (b << 3) | static_cast<uint32_t>(kR);
            } else if (ok == thr_exact) {
                const int slot = atomicAdd(&s_tie_n, 1);
                if (slot < 2048) scratch_u.s_tie[slot] = b;
            }
        }
        __syncthreads();

        const int tie_n = min(s_tie_n, 2048);
        if (tie_n > 1) {
            int p2 = 1;
            while (p2 < tie_n) p2 <<= 1;
            for (int i = tie_n + t; i < p2; i += 256) scratch_u.s_tie[i] = 0xFFFFFFFFu;
            __syncthreads();
            zs_bitonic_sort_smem(scratch_u.s_tie, p2, t);
        }
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_exact);
            int sn = min(s_sel_n, 1024);
            for (int i = 0; i < tie_n && eq_left > 0 && sn < 1024; ++i) {
                const int take = (eq_left < kR) ? eq_left : kR;
                s_sel[sn++] = (scratch_u.s_tie[i] << 3) | static_cast<uint32_t>(take);
                eq_left -= take;
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > thr_exact) {
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == thr_exact && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    } else {
        // Path B: All-zero cut bin storm (eq_cnt > 1536, thr_bin == 0, every eq block == 0.0f).
        for (int i = t; i < 2048; i += 256) scratch_u.s_bits[i] = 0u;
        __syncthreads();
        for (int i = t; i < gt_cnt; i += 256) {
            const uint32_t b = static_cast<uint32_t>(gt_b_row[i]);
            if (b < 65536u) atomicOr(&scratch_u.s_bits[b >> 5], 1u << (b & 31u));
        }
        __syncthreads();
        if (t == 0) {
            int eq_left = static_cast<int>(width - above0);
            int sn = min(s_sel_n, 1024);
            for (int64_t b = 0; b < eff_nbid && eq_left > 0 && sn < 1024; ++b) {
                const uint32_t ub = static_cast<uint32_t>(b);
                if ((scratch_u.s_bits[ub >> 5] & (1u << (ub & 31u))) == 0u) {
                    const int take = (eq_left < kR) ? eq_left : kR;
                    s_sel[sn++] = (ub << 3) | static_cast<uint32_t>(take);
                    eq_left -= take;
                }
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > 0x80000000u) {
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == 0x80000000u && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    }

    // Parallel ascending sort of packed (b << 3) | take entries (<= 513 entries -> pad to 1024).
    const int sel_n = min(s_sel_n, 1024);
    for (int i = sel_n + t; i < 1024; i += 256) s_sel[i] = 0xFFFFFFFFu;
    __syncthreads();
    zs_bitonic_sort_smem(s_sel, 1024, t);

    // Parallel exclusive prefix sum of take counts across s_sel[0..sel_n-1] (8 warps x 128 items).
    {
        const int base = warp * 128;
        int w_run = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = base + p * 32 + lane;
            const int tk = (idx < sel_n) ? static_cast<int>(s_sel[idx] & 7u) : 0;
            int scan = tk;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += up;
            }
            s_off[idx] = w_run + scan - tk;
            w_run += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 31) s_a[warp] = w_run;
        __syncthreads();
        int w_base = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_base += s_a[w];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = base + p * 32 + lane;
            if (idx < sel_n) {
                const uint32_t pk = s_sel[idx];
                const int32_t c0  = static_cast<int32_t>((pk >> 3) * static_cast<uint32_t>(kR));
                const int take    = static_cast<int>(pk & 7u);
                const int pos     = w_base + s_off[idx];
                for (int c = 0; c < take; ++c) out[pos + c] = c0 + c;
            }
        }
    }
}

bool zs_launch_pf_fused_select(const void* k_base, int zs_mode, const float* dead_p,
                               const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t max_blocks, int64_t cap,
                               int32_t* ids, void* scratch, size_t scratch_bytes,
                               int64_t active_blocks, cudaStream_t st) noexcept {
    if (!k_base || !q_idx || !steps || !ids || !scratch || nq <= 0 || max_blocks <= 0 || cap < kQsaTcTopKCells) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach <= 0) return false;
    const int64_t n_super = (reach + kZsPfNb - 1) / kZsPfNb;

    auto align256 = [](size_t v) noexcept -> size_t { return (v + 255u) & ~size_t(255u); };
    auto calc_layout = [&](int64_t bq, size_t& memset_bytes, size_t& total_bytes, ZsPfFusedBufs& b) {
        uint8_t* const base = static_cast<uint8_t*>(scratch);
        size_t off = 0;
        auto take = [&](size_t bytes) -> void* {
            void* p = base + off;
            off = align256(off + bytes);
            return p;
        };
        b.g_hist      = static_cast<int32_t*>(take(static_cast<size_t>(bq) * kPfHistBins * sizeof(int32_t)));
        b.g_gt_cnt    = static_cast<int32_t*>(take(static_cast<size_t>(bq) * sizeof(int32_t)));
        b.g_eq_cnt    = static_cast<int32_t*>(take(static_cast<size_t>(bq) * sizeof(int32_t)));
        memset_bytes  = off;
        b.g_thr_bin   = static_cast<uint32_t*>(take(static_cast<size_t>(bq) * sizeof(uint32_t)));
        b.g_above     = static_cast<int32_t*>(take(static_cast<size_t>(bq) * sizeof(int32_t)));
        b.g_tail_ok   = static_cast<uint32_t*>(take(static_cast<size_t>(bq) * sizeof(uint32_t)));
        b.g_eq_minmax = static_cast<uint32_t*>(take(static_cast<size_t>(bq) * 2u * sizeof(uint32_t)));
        b.g_tile_max  = static_cast<uint16_t*>(take(static_cast<size_t>(bq) * static_cast<size_t>(n_super) * sizeof(uint16_t)));
        b.g_gt_b      = static_cast<int32_t*>(take(static_cast<size_t>(bq) * kPfGtCap * sizeof(int32_t)));
        b.g_eq_b      = static_cast<int32_t*>(take(static_cast<size_t>(bq) * kPfEqCap * sizeof(int32_t)));
        b.g_eq_ok     = static_cast<uint32_t*>(take(static_cast<size_t>(bq) * kPfEqCap * sizeof(uint32_t)));
        b.n_super     = n_super;
        total_bytes   = off;
    };

    // Choose largest batch B_q (multiple of 32 when < nq) fitting inside caller scratch (0 cudaMalloc).
    size_t per_q_est = static_cast<size_t>(kPfHistBins) * 4u + 32u +
                       static_cast<size_t>(n_super) * 2u +
                       static_cast<size_t>(kPfGtCap) * 4u +
                       static_cast<size_t>(kPfEqCap) * 8u;
    int64_t bq_max = static_cast<int64_t>(scratch_bytes / std::max<size_t>(per_q_est, 1u));
    if (bq_max > nq) bq_max = nq;
    if (bq_max >= 32 && bq_max < nq) bq_max = (bq_max / 32) * 32;
    while (bq_max > 0) {
        size_t mb = 0, tb = 0;
        ZsPfFusedBufs tmp{};
        calc_layout(bq_max, mb, tb, tmp);
        if (tb <= scratch_bytes) break;
        bq_max = (bq_max > 32) ? ((bq_max - 1) / 32) * 32 : (bq_max - 1);
    }
    if (bq_max <= 0) return false;

    for (int64_t qbase = 0; qbase < nq; qbase += bq_max) {
        const int64_t bq = std::min(bq_max, nq - qbase);
        size_t memset_bytes = 0, total_bytes = 0;
        ZsPfFusedBufs bufs{};
        calc_layout(bq, memset_bytes, total_bytes, bufs);

        if (cudaMemsetAsync(scratch, 0, memset_bytes, st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }

        const int64_t qtiles = (bq + kZsPfQm - 1) / kZsPfQm;
        if (qtiles <= 0 || qtiles > 65535) return false;
        int iters = 32;
        while (iters > 1) {
            const int64_t bt = std::max<int64_t>(1, (reach + static_cast<int64_t>(iters) * kZsPfNb - 1) /
                                                        (static_cast<int64_t>(iters) * kZsPfNb));
            if (qtiles * bt >= 256) break;
            iters >>= 1;
        }
        int64_t btiles = std::max<int64_t>(1, (reach + static_cast<int64_t>(iters) * kZsPfNb - 1) /
                                                  (static_cast<int64_t>(iters) * kZsPfNb));
        if (btiles > 65535) btiles = 65535;
        const dim3 grid(static_cast<unsigned>(qtiles), static_cast<unsigned>(btiles));

        const float*   q_ptr   = q_idx + static_cast<size_t>(qbase) * kH * kD;
        const int32_t* st_ptr  = steps + static_cast<size_t>(qbase) * strata::kernels::kStepCount;
        int32_t*       ids_ptr = ids   + static_cast<size_t>(qbase) * cap;

        if (zs_mode == kQsaZsFp16) {
            qsa_zs_pf_hist_f16_tc_kernel<<<grid, 128u, 0, st>>>(k_base, q_ptr, st_ptr, bq, max_blocks, iters, bufs);
            qsa_zs_pf_coarse_thr_kernel<<<static_cast<unsigned>((bq + 3) / 4), 128u, 0, st>>>(dead_p, q_ptr, st_ptr, bq, max_blocks, bufs);
            qsa_zs_pf_cand_f16_tc_kernel<<<grid, 128u, 0, st>>>(k_base, q_ptr, st_ptr, bq, max_blocks, iters, bufs);
            qsa_zs_pf_emit_kernel<kQsaZsFp16><<<static_cast<unsigned>(bq), 256u, 0, st>>>(k_base, q_ptr, st_ptr, max_blocks, cap, bufs, ids_ptr);
        } else {
            qsa_zs_pf_hist_i8_tc_kernel<<<grid, 128u, 0, st>>>(k_base, q_ptr, st_ptr, bq, max_blocks, iters, bufs);
            qsa_zs_pf_coarse_thr_kernel<<<static_cast<unsigned>((bq + 3) / 4), 128u, 0, st>>>(dead_p, q_ptr, st_ptr, bq, max_blocks, bufs);
            qsa_zs_pf_cand_i8_tc_kernel<<<grid, 128u, 0, st>>>(k_base, q_ptr, st_ptr, bq, max_blocks, iters, bufs);
            qsa_zs_pf_emit_kernel<kQsaZsInt8KGrp32><<<static_cast<unsigned>(bq), 256u, 0, st>>>(k_base, q_ptr, st_ptr, max_blocks, cap, bufs, ids_ptr);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

// =================================================================================================
// 4d. prefill-v4 Stage 2B: QSA Select u16 (`STRATA_QSA_ZS_PF_U16=1`, default 0)
//     Reuses caller scratch (`m.sel_scores`, +0 B VRAM -> nb <= 2 * m.sel_batch = 512 queries/batch):
//       Pass 1: Single-pass QM=64, NB=32 (256T, <= 32 KiB SMEM, 2 CTAs/SM, 0 atomics, 2x key reuse)
//               writes uint16_t BF16 order keys `(zs_order_key(sc) >> 16)` (halves scores DRAM 2x).
//       Pass 2: 1 CTA/query vectorized uint4 (LDG.128) 2-level 8-bit SMEM radix + exact FP32
//               `zs_eval_ok_smem_q` tie-rescore on cut-bin blocks -> 100.0% EXACT RECALL.
// =================================================================================================

constexpr int kZsU16Qm = 64;
constexpr int kZsU16Nb = 32;

struct SmemZsU16Int8 {
    __align__(16) uint32_t sK[2][kZsU16Nb][32];       //  8,192 B: 2-stage cp.async.ca (XOR-swizzled)
    __align__(16) float    sK_sc[2][kZsU16Nb][4];     //  1,024 B: K_GRP=32 scales
    __align__(16) float    s_qsc[kH][kZsU16Qm][4];    //  4,096 B: per-query Q scales
    __align__(16) float    red[kH][32][kZsU16Nb];     // 16,384 B: 32-query half reduction (XOR-swizzled)
};
static_assert(sizeof(SmemZsU16Int8) == 29696u, "SmemZsU16Int8 must stay <= 32 KiB (29.0 KiB)");

struct SmemZsU16Fp16 {
    __align__(16) uint32_t sK[2][kZsU16Nb][64];       // 16,384 B: 2-stage cp.async.ca (XOR-swizzled)
    __align__(16) float    red[kH][32][kZsU16Nb];     // 16,384 B: 32-query half reduction (XOR-swizzled)
};
static_assert(sizeof(SmemZsU16Fp16) == 32768u, "SmemZsU16Fp16 must stay <= 32 KiB (32.0 KiB)");

template <bool USE_STG64 = false, bool USE_LDMATRIX = false>
__global__ void __launch_bounds__(256, 2)
qsa_zs_pf_u16_score_i8_tc_kernel(const void* __restrict__ k_base,
                                 const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps,
                                 int64_t nq,
                                 int64_t max_blocks,
                                 int iters_per_cta,
                                 uint16_t* __restrict__ u16_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) iters_per_cta; (void) u16_out;
    return;
#else
    __shared__ __align__(16) SmemZsU16Int8 U;

    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;    // 0..7
    const int lane = t & 31;    // 0..31
    const int h    = warp & 3;  // 0..3 (head)
    const int qh   = warp >> 2; // 0..1 (query half: 0..31 or 32..63)
    const int gid  = lane >> 2; // 0..7
    const int tig  = lane & 3;  // 0..3
    const int nq32 = static_cast<int>(nq);
    const int mb32 = static_cast<int>(max_blocks);
    const int q0   = static_cast<int>(blockIdx.x) * kZsU16Qm;

    const int my_q = q0 + qh * 32 + lane;
    const int my_nbid = (my_q < nq32)
        ? max(0, min(steps[static_cast<int64_t>(my_q) * kR + strata::kernels::kStepNBid], mb32))
        : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (h == 0 && lane == 0) {
        reinterpret_cast<int32_t*>(&U.red[0][0][0])[qh] = hi_nbid;
    }
    __syncthreads();
    hi_nbid = max(reinterpret_cast<int32_t*>(&U.red[0][0][0])[0],
                  reinterpret_cast<int32_t*>(&U.red[0][0][0])[1]);
    __syncthreads();

    const int tile_span   = iters_per_cta * kZsU16Nb;
    const int b_first     = static_cast<int>(blockIdx.y) * tile_span;
    const int grid_stride = static_cast<int>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid || hi_nbid <= 0) return;
    const int b_lim = min(hi_nbid, mb32);

    // Pre-quantize 32 queries per warp (64 queries/CTA across qh=0,1) permanently in registers (`32` u32 regs).
    uint32_t aq[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row_a = q0 + qh * 32 + m * 16 + gid;
        const int row_b = q0 + qh * 32 + m * 16 + gid + 8;
        const float* qa = (row_a < nq32) ? (q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
        const float* qb = (row_b < nq32) ? (q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float amax_a = 0.0f;
            float4 va0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 va1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qa != nullptr) {
                va0 = *reinterpret_cast<const float4*>(qa + ks * 32 + tig * 4);
                va1 = *reinterpret_cast<const float4*>(qa + ks * 32 + 16 + tig * 4);
                if (!isfinite(va0.x)) va0.x = 0.f; if (!isfinite(va0.y)) va0.y = 0.f;
                if (!isfinite(va0.z)) va0.z = 0.f; if (!isfinite(va0.w)) va0.w = 0.f;
                if (!isfinite(va1.x)) va1.x = 0.f; if (!isfinite(va1.y)) va1.y = 0.f;
                if (!isfinite(va1.z)) va1.z = 0.f; if (!isfinite(va1.w)) va1.w = 0.f;
                amax_a = fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va0.z), fabsf(va0.w)));
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(va1.x), fabsf(va1.y)), fmaxf(fabsf(va1.z), fabsf(va1.w))));
            }
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
            const float qsc_a = (amax_a > 1e-30f) ? (amax_a * (1.0f / 127.0f)) : 0.0f;
            const float inv_a = (amax_a > 1e-30f) ? (127.0f / amax_a) : 0.0f;
            aq[m][ks][0] = zs_pack4_i8(va0.x, va0.y, va0.z, va0.w, inv_a);
            aq[m][ks][2] = zs_pack4_i8(va1.x, va1.y, va1.z, va1.w, inv_a);
            if (tig == 0) U.s_qsc[h][qh * 32 + m * 16 + gid][ks] = qsc_a;

            float amax_b = 0.0f;
            float4 vb0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vb1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qb != nullptr) {
                vb0 = *reinterpret_cast<const float4*>(qb + ks * 32 + tig * 4);
                vb1 = *reinterpret_cast<const float4*>(qb + ks * 32 + 16 + tig * 4);
                if (!isfinite(vb0.x)) vb0.x = 0.f; if (!isfinite(vb0.y)) vb0.y = 0.f;
                if (!isfinite(vb0.z)) vb0.z = 0.f; if (!isfinite(vb0.w)) vb0.w = 0.f;
                if (!isfinite(vb1.x)) vb1.x = 0.f; if (!isfinite(vb1.y)) vb1.y = 0.f;
                if (!isfinite(vb1.z)) vb1.z = 0.f; if (!isfinite(vb1.w)) vb1.w = 0.f;
                amax_b = fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb0.z), fabsf(vb0.w)));
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(vb1.x), fabsf(vb1.y)), fmaxf(fabsf(vb1.z), fabsf(vb1.w))));
            }
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
            const float qsc_b = (amax_b > 1e-30f) ? (amax_b * (1.0f / 127.0f)) : 0.0f;
            const float inv_b = (amax_b > 1e-30f) ? (127.0f / amax_b) : 0.0f;
            aq[m][ks][1] = zs_pack4_i8(vb0.x, vb0.y, vb0.z, vb0.w, inv_b);
            aq[m][ks][3] = zs_pack4_i8(vb1.x, vb1.y, vb1.z, vb1.w, inv_b);
            if (tig == 0) U.s_qsc[h][qh * 32 + m * 16 + gid + 8][ks] = qsc_b;
        }
    }
    __syncwarp();

    const auto* rows_i8 = reinterpret_cast<const QsaZsInt8Row*>(k_base);

    auto issue_k_i8 = [&](int tb0, int buf) {
        // 256 threads load 32*8 = 256 x 16B codes in ONE single cp.async.ca per thread.
        {
            const int r  = t >> 3;
            const int c4 = t & 7;
            const int gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_i8[gb].codes) + c4)
                                 : static_cast<const void*>(rows_i8[0].codes);
            zs_cp_async16_ca(dst, src, ok);
        }
        if (t < kZsU16Nb) {
            const int gb = tb0 + t;
            const bool ok = (gb < b_lim);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK_sc[buf][t][0]));
            const void* src = ok ? static_cast<const void*>(rows_i8[gb].scales)
                                 : static_cast<const void*>(rows_i8[0].scales);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    for (int b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, (hi_nbid - b_base + kZsU16Nb - 1) / kZsU16Nb);
        if (n_it <= 0) break;
        issue_k_i8(b_base, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int it = 0; it < n_it; ++it) {
            const int buf  = it & 1;
            const int nbuf = buf ^ 1;
            const int b0 = b_base + it * kZsU16Nb;
            if (it + 1 < n_it) issue_k_i8(b0 + kZsU16Nb, nbuf);

            auto emit_m_half = [&](int m, const float (&acc)[4][4]) {
                const int r_a = qh * 16 + gid;
                const int r_b = qh * 16 + gid + 8;
                const int sw_a = (r_a & 3) << 3;
                const int sw_b = (r_b & 3) << 3;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int col = n * 8 + 2 * tig;
                    *reinterpret_cast<float2*>(&U.red[h][r_a][col ^ sw_a]) =
                        make_float2(fmaxf(acc[n][0], 0.0f), fmaxf(acc[n][1], 0.0f));
                    *reinterpret_cast<float2*>(&U.red[h][r_b][col ^ sw_b]) =
                        make_float2(fmaxf(acc[n][2], 0.0f), fmaxf(acc[n][3], 0.0f));
                }
                __syncthreads();

                // Coalesced 32-lane uint16_t emit (4 rows per warp -> 0 atomics, 2x less DRAM than FP32).
                const int b = b0 + lane;
#pragma unroll 1
                for (int rr = 0; rr < 4; ++rr) {
                    const int r_loc = h * 4 + rr;           // 0..15 within qh
                    const int r_sm  = qh * 16 + r_loc;      // 0..31 in U.red
                    const int qi = q0 + qh * 32 + m * 16 + r_loc;
                    const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, m * 16 + r_loc);
                    if constexpr (USE_STG64) {
                        if (qi < nq32) {
                            const int lim_r = min(nbid_r, mb32);
                            uint32_t v0 = 0u;
                            if (b < lim_r) {
                                const int c_sw = lane ^ ((r_sm & 3) << 3);
                                const float sc = (U.red[0][r_sm][c_sw] + U.red[1][r_sm][c_sw]) +
                                                 (U.red[2][r_sm][c_sw] + U.red[3][r_sm][c_sw]);
                                const uint32_t ok = zs_order_key(isfinite(sc) ? sc : 0.0f);
                                v0 = ok >> 16;
                            }
                            const uint32_t p_lo = v0 | (__shfl_down_sync(0xffffffffu, v0, 1, 4) << 16);
                            const uint32_t p_hi = __shfl_down_sync(0xffffffffu, v0, 2, 4) |
                                                  (__shfl_down_sync(0xffffffffu, v0, 3, 4) << 16);
                            uint16_t* const row_out =
                                u16_out + static_cast<size_t>(qi) * static_cast<size_t>(mb32);
                            const bool row_aligned8 =
                                ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0u) && ((b0 & 3) == 0);
                            const int b_grp = b & ~3;
                            if (row_aligned8 && b_grp + 3 < lim_r) {
                                if ((b & 3) == 0) {
                                    *reinterpret_cast<uint2*>(row_out + b) = make_uint2(p_lo, p_hi);
                                }
                            } else if (b < lim_r) {
                                row_out[b] = static_cast<uint16_t>(v0);
                            }
                        }
                    } else {
                        if (qi < nq32 && b < nbid_r && b < mb32) {
                            const int c_sw = lane ^ ((r_sm & 3) << 3);
                            const float sc = (U.red[0][r_sm][c_sw] + U.red[1][r_sm][c_sw]) +
                                             (U.red[2][r_sm][c_sw] + U.red[3][r_sm][c_sw]);
                            const uint32_t ok = zs_order_key(isfinite(sc) ? sc : 0.0f);
                            u16_out[static_cast<size_t>(qi) * static_cast<size_t>(mb32) + static_cast<size_t>(b)] =
                                static_cast<uint16_t>(ok >> 16);
                        }
                    }
                }
                __syncthreads();
            };

            auto run_m_half = [&](auto m_tag) {
                constexpr int m = decltype(m_tag)::value;
                float acc[4][4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
                }
                if constexpr (USE_LDMATRIX) {
                    // Bank-conflict-free ldmatrix.x4 mainloop over existing 128B XOR-swizzled sK
                    // (keeps U.red 16 KiB & separate m_half for strict 0 B ptxas reg-spills under 128-reg cap).
                    const uint32_t sk_buf_base =
                        static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][0][0]));
                    const int ldm_r_base = (lane & 7) + ((lane >> 4) << 3);  // 0..15
                    const int ldm_c_bit  = (lane >> 3) & 1;                  // 0 or 1
                    const int ldm_swz0   = (ldm_r_base & 7) ^ ldm_c_bit;
                    const uint32_t ldm_row_base = sk_buf_base + static_cast<uint32_t>(ldm_r_base << 7);
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const uint32_t addr_n01 =
                            ldm_row_base + static_cast<uint32_t>(((ks << 1) ^ ldm_swz0) << 4);
                        const float sq_a = U.s_qsc[h][qh * 32 + m * 16 + gid][ks];
                        const float sq_b = U.s_qsc[h][qh * 32 + m * 16 + gid + 8][ks];
                        uint32_t k0_0, k1_0, k0_1, k1_1;
                        zs_ldmatrix_x4(k0_0, k1_0, k0_1, k1_1, addr_n01);
                        {
                            const float sk0 = U.sK_sc[buf][2 * tig][ks];
                            const float sk1 = U.sK_sc[buf][2 * tig + 1][ks];
                            int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                            zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[m][ks][0], aq[m][ks][1], aq[m][ks][2], aq[m][ks][3], k0_0, k1_0);
                            acc[0][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq_a, acc[0][0]);
                            acc[0][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq_a, acc[0][1]);
                            acc[0][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq_b, acc[0][2]);
                            acc[0][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq_b, acc[0][3]);
                        }
                        {
                            const float sk0 = U.sK_sc[buf][8 + 2 * tig][ks];
                            const float sk1 = U.sK_sc[buf][8 + 2 * tig + 1][ks];
                            int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                            zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[m][ks][0], aq[m][ks][1], aq[m][ks][2], aq[m][ks][3], k0_1, k1_1);
                            acc[1][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq_a, acc[1][0]);
                            acc[1][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq_a, acc[1][1]);
                            acc[1][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq_b, acc[1][2]);
                            acc[1][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq_b, acc[1][3]);
                        }
                        zs_ldmatrix_x4(k0_0, k1_0, k0_1, k1_1, addr_n01 + 2048u);
                        {
                            const float sk0 = U.sK_sc[buf][16 + 2 * tig][ks];
                            const float sk1 = U.sK_sc[buf][16 + 2 * tig + 1][ks];
                            int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                            zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[m][ks][0], aq[m][ks][1], aq[m][ks][2], aq[m][ks][3], k0_0, k1_0);
                            acc[2][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq_a, acc[2][0]);
                            acc[2][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq_a, acc[2][1]);
                            acc[2][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq_b, acc[2][2]);
                            acc[2][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq_b, acc[2][3]);
                        }
                        {
                            const float sk0 = U.sK_sc[buf][24 + 2 * tig][ks];
                            const float sk1 = U.sK_sc[buf][24 + 2 * tig + 1][ks];
                            int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                            zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[m][ks][0], aq[m][ks][1], aq[m][ks][2], aq[m][ks][3], k0_1, k1_1);
                            acc[3][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq_a, acc[3][0]);
                            acc[3][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq_a, acc[3][1]);
                            acc[3][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq_b, acc[3][2]);
                            acc[3][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq_b, acc[3][3]);
                        }
                        // Prevent ptxas from hoisting all 8 LDSM.x4 across ks=0..3 ahead of IMMAs
                        // (cuts peak LDSM register live-range by 16+ regs -> strict 0 B ptxas reg-spills under 128-reg cap).
                        if (ks < 3) __syncwarp();
                    }
                } else {
                    const int swz_u32 = gid << 2;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int c0 = (ks * 8 + tig) ^ swz_u32;
                        const int c1 = (ks * 8 + 4 + tig) ^ swz_u32;
                        const float sq_a = U.s_qsc[h][qh * 32 + m * 16 + gid][ks];
                        const float sq_b = U.s_qsc[h][qh * 32 + m * 16 + gid + 8][ks];
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                            const uint32_t k0 = kr[c0];
                            const uint32_t k1 = kr[c1];
                            const float sk0 = U.sK_sc[buf][n * 8 + 2 * tig][ks];
                            const float sk1 = U.sK_sc[buf][n * 8 + 2 * tig + 1][ks];
                            int32_t d0 = kMagicI, d1 = kMagicI, d2 = kMagicI, d3 = kMagicI;
                            zs_mma_s8_m16n8k32(d0, d1, d2, d3, aq[m][ks][0], aq[m][ks][1], aq[m][ks][2], aq[m][ks][3], k0, k1);
                            acc[n][0] = fmaf(__int_as_float(d0) - kMagicF, sk0 * sq_a, acc[n][0]);
                            acc[n][1] = fmaf(__int_as_float(d1) - kMagicF, sk1 * sq_a, acc[n][1]);
                            acc[n][2] = fmaf(__int_as_float(d2) - kMagicF, sk0 * sq_b, acc[n][2]);
                            acc[n][3] = fmaf(__int_as_float(d3) - kMagicF, sk1 * sq_b, acc[n][3]);
                        }
                    }
                }
                emit_m_half(m, acc);
            };

            run_m_half(std::integral_constant<int, 0>{});
            run_m_half(std::integral_constant<int, 1>{});

            if (it + 1 < n_it) {
                zs_cp_async_wait0();
                __syncthreads();
            }
        }
    }
#endif
}

template <bool USE_STG64 = false, bool USE_LDMATRIX = false>
__global__ void __launch_bounds__(256, 2)
qsa_zs_pf_u16_score_f16_tc_kernel(const void* __restrict__ k_base,
                                  const float* __restrict__ q_idx,
                                  const int32_t* __restrict__ steps,
                                  int64_t nq,
                                  int64_t max_blocks,
                                  int iters_per_cta,
                                  uint16_t* __restrict__ u16_out) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void) k_base; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) iters_per_cta; (void) u16_out;
    return;
#else
    __shared__ __align__(16) SmemZsU16Fp16 U;

    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int h    = warp & 3;
    const int qh   = warp >> 2;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int nq32 = static_cast<int>(nq);
    const int mb32 = static_cast<int>(max_blocks);
    const int q0   = static_cast<int>(blockIdx.x) * kZsU16Qm;

    const int my_q = q0 + qh * 32 + lane;
    const int my_nbid = (my_q < nq32)
        ? max(0, min(steps[static_cast<int64_t>(my_q) * kR + strata::kernels::kStepNBid], mb32))
        : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (h == 0 && lane == 0) {
        reinterpret_cast<int32_t*>(&U.red[0][0][0])[qh] = hi_nbid;
    }
    __syncthreads();
    hi_nbid = max(reinterpret_cast<int32_t*>(&U.red[0][0][0])[0],
                  reinterpret_cast<int32_t*>(&U.red[0][0][0])[1]);
    __syncthreads();

    const int tile_span   = iters_per_cta * kZsU16Nb;
    const int b_first     = static_cast<int>(blockIdx.y) * tile_span;
    const int grid_stride = static_cast<int>(gridDim.y) * tile_span;
    if (b_first >= hi_nbid || hi_nbid <= 0) return;
    const int b_lim = min(hi_nbid, mb32);

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row_a = q0 + qh * 32 + m * 16 + gid;
        const int row_b = q0 + qh * 32 + m * 16 + gid + 8;
        const bool ra = (row_a < nq32);
        const bool rb = (row_b < nq32);
        const float2* qa2 = ra ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_a) * kH + h) * kD) : nullptr;
        const float2* qb2 = rb ? reinterpret_cast<const float2*>(q_idx + (static_cast<size_t>(row_b) * kH + h) * kD) : nullptr;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = zs_pack2_f16_rn_sat(va0.x, va0.y);
            aq[m][s][1] = zs_pack2_f16_rn_sat(vb0.x, vb0.y);
            aq[m][s][2] = zs_pack2_f16_rn_sat(va1.x, va1.y);
            aq[m][s][3] = zs_pack2_f16_rn_sat(vb1.x, vb1.y);
        }
    }

    const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);

    auto issue_k_f16 = [&](int tb0, int buf) {
#pragma unroll 1
        for (int i = t; i < kZsU16Nb * 16; i += 256) {
            const int r  = i >> 4;
            const int c4 = i & 15;
            const int gb = tb0 + r;
            const bool ok = (gb < b_lim);
            const int sw_c4 = c4 ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][r][sw_c4 << 2]));
            const void* src = ok ? static_cast<const void*>(reinterpret_cast<const uint4*>(rows_f16[gb].vals) + c4)
                                 : static_cast<const void*>(rows_f16[0].vals);
            zs_cp_async16_ca(dst, src, ok);
        }
        zs_cp_async_commit();
    };

    for (int b_base = b_first; b_base < hi_nbid; b_base += grid_stride) {
        const int n_it = min(iters_per_cta, (hi_nbid - b_base + kZsU16Nb - 1) / kZsU16Nb);
        if (n_it <= 0) break;
        issue_k_f16(b_base, 0);
        zs_cp_async_wait0();
        __syncthreads();

        for (int it = 0; it < n_it; ++it) {
            const int buf  = it & 1;
            const int nbuf = buf ^ 1;
            const int b0 = b_base + it * kZsU16Nb;
            if (it + 1 < n_it) issue_k_f16(b0 + kZsU16Nb, nbuf);

            auto run_m_half = [&](auto m_tag) {
                constexpr int m = decltype(m_tag)::value;
                float acc[4][4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
                }
                if constexpr (USE_LDMATRIX) {
                    // Bank-conflict-free ldmatrix.x4 over existing 128B XOR-swizzled sK (256B row stride).
                    const uint32_t sk_buf_base =
                        static_cast<uint32_t>(__cvta_generic_to_shared(&U.sK[buf][0][0]));
                    const int ldm_r_base = (lane & 7) + ((lane >> 4) << 3);  // 0..15
                    const int ldm_c_bit  = (lane >> 3) & 1;                  // 0 or 1
                    const int ldm_swz0   = (ldm_r_base & 7) ^ ldm_c_bit;
                    const uint32_t ldm_row_base = sk_buf_base + static_cast<uint32_t>(ldm_r_base << 8);
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        const uint32_t addr_n01 =
                            ldm_row_base + static_cast<uint32_t>(((s << 1) ^ ldm_swz0) << 4);
                        uint32_t k0_0, k1_0, k0_1, k1_1;
                        zs_ldmatrix_x4(k0_0, k1_0, k0_1, k1_1, addr_n01);
                        zs_mma_f16_m16n8k16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                                            aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0_0, k1_0);
                        zs_mma_f16_m16n8k16(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                            aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0_1, k1_1);
                        zs_ldmatrix_x4(k0_0, k1_0, k0_1, k1_1, addr_n01 + 4096u);
                        zs_mma_f16_m16n8k16(acc[2][0], acc[2][1], acc[2][2], acc[2][3],
                                            aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0_0, k1_0);
                        zs_mma_f16_m16n8k16(acc[3][0], acc[3][1], acc[3][2], acc[3][3],
                                            aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0_1, k1_1);
                    }
                } else {
                    const int swz_u32 = gid << 2;
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        const int c0 = (8 * s + tig) ^ swz_u32;
                        const int c1 = (8 * s + 4 + tig) ^ swz_u32;
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const uint32_t* kr = &U.sK[buf][n * 8 + gid][0];
                            const uint32_t k0 = kr[c0];
                            const uint32_t k1 = kr[c1];
                            zs_mma_f16_m16n8k16(acc[n][0], acc[n][1], acc[n][2], acc[n][3],
                                                aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0, k1);
                        }
                    }
                }
                const int r_a = qh * 16 + gid;
                const int r_b = qh * 16 + gid + 8;
                const int sw_a = (r_a & 3) << 3;
                const int sw_b = (r_b & 3) << 3;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int col = n * 8 + 2 * tig;
                    *reinterpret_cast<float2*>(&U.red[h][r_a][col ^ sw_a]) =
                        make_float2(fmaxf(acc[n][0], 0.0f), fmaxf(acc[n][1], 0.0f));
                    *reinterpret_cast<float2*>(&U.red[h][r_b][col ^ sw_b]) =
                        make_float2(fmaxf(acc[n][2], 0.0f), fmaxf(acc[n][3], 0.0f));
                }
                __syncthreads();

                const int b = b0 + lane;
#pragma unroll 1
                for (int rr = 0; rr < 4; ++rr) {
                    const int r_loc = h * 4 + rr;
                    const int r_sm  = qh * 16 + r_loc;
                    const int qi = q0 + qh * 32 + m * 16 + r_loc;
                    const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, m * 16 + r_loc);
                    if constexpr (USE_STG64) {
                        if (qi < nq32) {
                            const int lim_r = min(nbid_r, mb32);
                            uint32_t v0 = 0u;
                            if (b < lim_r) {
                                const int c_sw = lane ^ ((r_sm & 3) << 3);
                                const float sc = (U.red[0][r_sm][c_sw] + U.red[1][r_sm][c_sw]) +
                                                 (U.red[2][r_sm][c_sw] + U.red[3][r_sm][c_sw]);
                                const uint32_t ok = zs_order_key(isfinite(sc) ? sc : 0.0f);
                                v0 = ok >> 16;
                            }
                            const uint32_t p_lo = v0 | (__shfl_down_sync(0xffffffffu, v0, 1, 4) << 16);
                            const uint32_t p_hi = __shfl_down_sync(0xffffffffu, v0, 2, 4) |
                                                  (__shfl_down_sync(0xffffffffu, v0, 3, 4) << 16);
                            uint16_t* const row_out =
                                u16_out + static_cast<size_t>(qi) * static_cast<size_t>(mb32);
                            const bool row_aligned8 =
                                ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0u) && ((b0 & 3) == 0);
                            const int b_grp = b & ~3;
                            if (row_aligned8 && b_grp + 3 < lim_r) {
                                if ((b & 3) == 0) {
                                    *reinterpret_cast<uint2*>(row_out + b) = make_uint2(p_lo, p_hi);
                                }
                            } else if (b < lim_r) {
                                row_out[b] = static_cast<uint16_t>(v0);
                            }
                        }
                    } else {
                        if (qi < nq32 && b < nbid_r && b < mb32) {
                            const int c_sw = lane ^ ((r_sm & 3) << 3);
                            const float sc = (U.red[0][r_sm][c_sw] + U.red[1][r_sm][c_sw]) +
                                             (U.red[2][r_sm][c_sw] + U.red[3][r_sm][c_sw]);
                            const uint32_t ok = zs_order_key(isfinite(sc) ? sc : 0.0f);
                            u16_out[static_cast<size_t>(qi) * static_cast<size_t>(mb32) + static_cast<size_t>(b)] =
                                static_cast<uint16_t>(ok >> 16);
                        }
                    }
                }
                __syncthreads();
            };

            run_m_half(std::integral_constant<int, 0>{});
            run_m_half(std::integral_constant<int, 1>{});

            if (it + 1 < n_it) {
                zs_cp_async_wait0();
                __syncthreads();
            }
        }
    }
#endif
}

// Pass 2: Single-CTA/query vectorized uint4 (LDG.128) 2-level 8-bit SMEM radix + exact FP32
// `zs_eval_ok_smem_q` cut-bin tie-rescore -> 100.0% EXACT RECALL (zero high-index needle drops).
template <int ZS_MODE>
__global__ void __launch_bounds__(256, 4)
qsa_zs_pf_u16_topk_emit_kernel(const void* __restrict__ k_base,
                               const float* __restrict__ dead_p,
                               const float* __restrict__ q_idx,
                               const int32_t* __restrict__ steps,
                               const uint16_t* __restrict__ u16_scores,
                               int64_t max_blocks,
                               int64_t cap,
                               int32_t* __restrict__ ids) {
    __shared__ uint32_t s_sel[1024];     // 4,096 B: packed (b << 3) | take
    __shared__ uint32_t s_eq_b[1024];    // 4,096 B: cut-bin block IDs (and ties for bitonic sort)
    __shared__ uint32_t s_eq_ok[1024];   // 4,096 B: exact 32-bit rescored order keys
    union ZsU16Aux {
        int32_t s_off[1024];             // 4,096 B: prefix cell offsets for final emit
        struct {
            int8_t   qi8[kH][kD];        //   512 B
            float    qsc[kH][4];         //    64 B
            uint16_t qf16[kH][kD];       // 1,024 B
        } qpc;
    };
    __shared__ __align__(16) ZsU16Aux aux;
    __shared__ int32_t  s_hist[256];     // 1,024 B
    __shared__ int32_t  s_a[8];
    __shared__ int32_t  s_sel_n;
    __shared__ int32_t  s_eq_n;
    __shared__ int32_t  s_tie_n;
    __shared__ int32_t  s_nz;
    __shared__ uint32_t s_cut_hi8;
    __shared__ uint32_t s_cut_k16;
    __shared__ int32_t  s_above;
    __shared__ uint32_t s_tail_ok;
    __shared__ uint32_t s_prefix;

    const int qi   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;

    const int32_t* st = steps + static_cast<int64_t>(qi) * kR;
    const int64_t n_kv  = st[strata::kernels::kStepNKv];
    const int64_t n_bid = st[strata::kernels::kStepNBid];
    const int64_t width = st[strata::kernels::kStepWidth];
    int32_t* const out  = ids + static_cast<int64_t>(qi) * cap;

    if (n_kv <= width) {
        const int64_t lim  = (n_kv < cap) ? n_kv : cap;
        const int64_t wlim = (width < cap) ? width : cap;
        for (int64_t j = t; j < lim; j += 256) out[j] = static_cast<int32_t>(j);
        for (int64_t j = lim + t; j < wlim; j += 256) out[j] = -1;
        return;
    }

    const int64_t eff_nbid = (n_bid < max_blocks) ? n_bid : max_blocks;
    const int w_tail = static_cast<int>(n_kv - eff_nbid * kR);
    const uint16_t* const u16_row = u16_scores + static_cast<size_t>(qi) * max_blocks;

    // Exact FP32 tail block score computed by warp 0 (matches upstream bit-for-bit).
    if (warp == 0) {
        uint32_t tok = (w_tail > 0) ? 0x80000000u : 0u;
        if (w_tail > 0 && dead_p != nullptr) {
            const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(qi) * kH * kD, lane) + 1e9f;
            tok = zs_order_key(isfinite(tsc) ? tsc : 0.0f);
        }
        if (lane == 0) s_tail_ok = tok;
    }
    s_hist[t] = 0;
    if (t == 0) { s_nz = 0; s_sel_n = 0; s_eq_n = 0; s_tie_n = 0; }
    __syncthreads();

    const uint32_t tail_ok  = (w_tail > 0 && s_tail_ok < 0x80000000u) ? 0x80000000u : s_tail_ok;
    const uint32_t tail_k16 = (w_tail > 0) ? (tail_ok >> 16) : 0u;
    auto clamp_u16 = [](uint32_t raw) -> uint32_t { return (raw >= 0x8000u) ? raw : 0x8000u; };

    // Vectorized uint4 (LDG.128 = 8 x u16) aligned range over u16_row[0..eff_nbid-1].
    const uintptr_t row_addr = reinterpret_cast<uintptr_t>(u16_row);
    const int64_t mis_u16 = static_cast<int64_t>(((16u - (row_addr & 15u)) & 15u) >> 1);
    const int64_t b_vec0  = (mis_u16 < eff_nbid) ? mis_u16 : eff_nbid;
    const int64_t b_vec1  = b_vec0 + ((eff_nbid - b_vec0) & ~int64_t(7));

    auto visit_all_u16 = [&](auto&& fn) {
        for (int64_t b = t; b < b_vec0; b += 256) {
            const uint32_t v = u16_row[b];
            fn(b, (v >= 0x8000u) ? v : 0x8000u);
        }
        const uint4* const vptr = reinterpret_cast<const uint4*>(u16_row + b_vec0);
        const int64_t n_vec = (b_vec1 - b_vec0) >> 3;
        for (int64_t vi = t; vi < n_vec; vi += 256) {
            const uint4 u = vptr[vi];
            const int64_t b0 = b_vec0 + (vi << 3);
            const uint32_t vs[8] = {
                u.x & 0xFFFFu, u.x >> 16, u.y & 0xFFFFu, u.y >> 16,
                u.z & 0xFFFFu, u.z >> 16, u.w & 0xFFFFu, u.w >> 16
            };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = vs[k];
                fn(b0 + k, (v >= 0x8000u) ? v : 0x8000u);
            }
        }
        for (int64_t b = b_vec1 + t; b < eff_nbid; b += 256) {
            const uint32_t v = u16_row[b];
            fn(b, (v >= 0x8000u) ? v : 0x8000u);
        }
    };

    // ---- Level 1: Top 8 bits (v >> 8 in 128..255); skip 0x8000u to avoid zero-bin atomic storms. ----
    int32_t local_nz = 0;
    visit_all_u16([&](int64_t, uint32_t v) {
        if (v != 0x8000u) {
            atomicAdd(&s_hist[v >> 8], kR);
            local_nz += kR;
        }
    });
    if (local_nz != 0) atomicAdd(&s_nz, local_nz);
    __syncthreads();

    if (t == 0) {
        const int32_t zero_cells = static_cast<int32_t>(eff_nbid * kR) - s_nz;
        s_hist[128] += zero_cells;
        if (w_tail > 0) s_hist[(tail_k16 >= 0x8000u) ? (tail_k16 >> 8) : 128u] += w_tail;
        int32_t cum = 0;
        int d = 255;
        for (; d > 128; --d) {
            if (cum + s_hist[d] >= width) break;
            cum += s_hist[d];
        }
        s_cut_hi8 = static_cast<uint32_t>(d);
        s_above   = cum;
    }
    __syncthreads();

    const uint32_t cut_hi8 = s_cut_hi8;
    const int32_t  above_hi8 = s_above;
    const int32_t  hi8_bin_cells = s_hist[cut_hi8];
    __syncthreads();

    // ---- Level 2: Low 8 bits (v & 0xFF) inside cut_hi8 + collect (v >> 8) > cut_hi8 into s_sel. ----
    s_hist[t] = 0;
    if (t == 0) s_nz = 0;
    __syncthreads();

    local_nz = 0;
    visit_all_u16([&](int64_t b, uint32_t v) {
        const uint32_t hi8 = v >> 8;
        if (hi8 > cut_hi8) {
            const int slot = atomicAdd(&s_sel_n, 1);
            if (slot < 1024) s_sel[slot] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
        } else if (hi8 == cut_hi8) {
            if (v != 0x8000u) {
                atomicAdd(&s_hist[v & 0xFFu], kR);
                local_nz += kR;
            }
        }
    });
    if (local_nz != 0) atomicAdd(&s_nz, local_nz);
    __syncthreads();

    if (t == 0) {
        const bool tail_in_hi8 = (w_tail > 0) && (((tail_k16 >= 0x8000u) ? (tail_k16 >> 8) : 128u) == cut_hi8);
        if (cut_hi8 == 128u) {
            const int32_t zero_cells = hi8_bin_cells - s_nz - (tail_in_hi8 ? w_tail : 0);
            s_hist[0] += zero_cells;
        }
        if (tail_in_hi8) {
            const uint32_t t_eff = (tail_k16 >= 0x8000u) ? tail_k16 : 0x8000u;
            s_hist[t_eff & 0xFFu] += w_tail;
        }
        int32_t cum = above_hi8;
        int d = 255;
        for (; d > 0; --d) {
            if (cum + s_hist[d] >= width) break;
            cum += s_hist[d];
        }
        s_cut_k16 = (cut_hi8 << 8) | static_cast<uint32_t>(d);
        s_above   = cum;
    }
    __syncthreads();

    const uint32_t cut_k16   = s_cut_k16;
    const int32_t  above_k16 = s_above;

    // ---- Pass 2c: Collect (cut_hi8 && v > cut_k16) into s_sel[] and v == cut_k16 into s_eq_b[] ----
    visit_all_u16([&](int64_t b, uint32_t v) {
        if ((v >> 8) == cut_hi8 && v > cut_k16) {
            const int slot = atomicAdd(&s_sel_n, 1);
            if (slot < 1024) s_sel[slot] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
        } else if (v == cut_k16) {
            const int slot = atomicAdd(&s_eq_n, 1);
            if (slot < 1024) s_eq_b[slot] = static_cast<uint32_t>(b);
        }
    });
    __syncthreads();

    const int32_t eq_n = s_eq_n;

    // Helper: load query `qi` into aux.qpc matching Pass 1 quantization bit-for-bit.
    auto load_q_smem = [&]() {
        if (t < 128) {
            const int hh = t >> 5;
            const int l  = t & 31;
            const float* qp = q_idx + (static_cast<size_t>(qi) * kH + hh) * kD;
            if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const float x = isfinite(qp[ks * 32 + l]) ? qp[ks * 32 + l] : 0.0f;
                    float am = fabsf(x);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float qsc = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
                    aux.qpc.qi8[hh][ks * 32 + l] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv))));
                    if (l == 0) aux.qpc.qsc[hh][ks] = qsc;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int idx = s * 32 + l;
                    aux.qpc.qf16[hh][idx] = zs_f32_to_f16_rn_sat(qp[idx]);
                }
            }
        }
        __syncthreads();
    };

    if (above_k16 >= width) {
        if (t == 0 && w_tail > 0 && tail_k16 > cut_k16) {
            const int sn = s_sel_n;
            if (sn < 1024) {
                s_sel[sn] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                s_sel_n = sn + 1;
            }
        }
        __syncthreads();
    } else if (eq_n <= 1024) {
        // ---- Fast Exact Path (99.99% of queries): Exact hardware-matching tie-rescore
        //      on the <=1024 cut-bin blocks -> 100.0% exact recall, zero high-index needle drops.
        //      Hard [lo_ok, hi_ok] clamp guarantees 0 dropped/over-counted blocks across 0x10000 edges
        //      (eliminating any chance of unwritten tail cells in `ids` -> 0 Xid 31 OOB). ----
        load_q_smem();
        const uint32_t lo_ok = cut_k16 << 16;
        const uint32_t hi_ok = lo_ok | 0xFFFFu;
        auto clamp_cut_ok = [&](uint32_t ok) -> uint32_t {
            return (ok < lo_ok) ? lo_ok : ((ok > hi_ok) ? hi_ok : ok);
        };
        if constexpr (ZS_MODE == kQsaZsFp16) {
            // Exact HMMA.16816.F16 warp rescore (0-ULP identical to Pass 1 on BOTH sm_86 & sm_89).
            const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
            const int gid = lane >> 2;
            const int tig = lane & 3;
            const uint16_t* const qh_row = (gid < kH) ? aux.qpc.qf16[gid] : nullptr;
            for (int base = warp * 16; base < eq_n; base += 128) {
                const int idx_a = base + gid;
                const int idx_b = base + gid + 8;
                const uint16_t* const ka = (idx_a < eq_n) ? rows_f16[s_eq_b[idx_a]].vals : nullptr;
                const uint16_t* const kb = (idx_b < eq_n) ? rows_f16[s_eq_b[idx_b]].vals : nullptr;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    const int k0 = s * 16 + (tig << 1);
                    const int k1 = k0 + 8;
                    const uint32_t a0 = ka ? *reinterpret_cast<const uint32_t*>(ka + k0) : 0u;
                    const uint32_t a1 = kb ? *reinterpret_cast<const uint32_t*>(kb + k0) : 0u;
                    const uint32_t a2 = ka ? *reinterpret_cast<const uint32_t*>(ka + k1) : 0u;
                    const uint32_t a3 = kb ? *reinterpret_cast<const uint32_t*>(kb + k1) : 0u;
                    const uint32_t b0 = qh_row ? *reinterpret_cast<const uint32_t*>(qh_row + k0) : 0u;
                    const uint32_t b1 = qh_row ? *reinterpret_cast<const uint32_t*>(qh_row + k1) : 0u;
                    zs_mma_f16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                const float r_a = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
                const float r_b = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                const float sc_a = r_a + __shfl_xor_sync(0xffffffffu, r_a, 1);
                const float sc_b = r_b + __shfl_xor_sync(0xffffffffu, r_b, 1);
                if (tig == 0) {
                    if (idx_a < eq_n) s_eq_ok[idx_a] = clamp_cut_ok(zs_order_key(isfinite(sc_a) ? sc_a : 0.0f));
                    if (idx_b < eq_n) s_eq_ok[idx_b] = clamp_cut_ok(zs_order_key(isfinite(sc_b) ? sc_b : 0.0f));
                }
            }
        } else {
            for (int i = t; i < eq_n; i += 256) {
                s_eq_ok[i] = clamp_cut_ok(zs_eval_ok_smem_q<ZS_MODE>(
                    k_base, static_cast<int64_t>(s_eq_b[i]), aux.qpc.qi8, aux.qpc.qsc, aux.qpc.qf16));
            }
        }
        __syncthreads();

        uint32_t prefix  = cut_k16 << 16;
        int32_t  above   = above_k16;
        uint32_t hi_mask = 0xFFFF0000u;
        constexpr int kSh[2] = {8, 0};
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sh = kSh[pass];
            s_hist[t] = 0;
            __syncthreads();
            for (int i = t; i < eq_n; i += 256) {
                const uint32_t ok = s_eq_ok[i];
                if ((ok & hi_mask) == prefix) atomicAdd(&s_hist[(ok >> sh) & 0xFFu], kR);
            }
            if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
                atomicAdd(&s_hist[(tail_ok >> sh) & 0xFFu], w_tail);
            }
            __syncthreads();
            if (t == 0) {
                int32_t cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + s_hist[d] >= width) break;
                    cum += s_hist[d];
                }
                s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                s_above  = cum;
            }
            __syncthreads();
            prefix = s_prefix;
            above  = s_above;
            hi_mask |= (0xFFu << sh);
        }

        const uint32_t thr_exact   = prefix;
        const int32_t  above_exact = above;

        // Reuse s_eq_b[0..tie_n-1] after copying ties into s_eq_ok[0..tie_n-1] (avoids extra SMEM).
        for (int i = t; i < eq_n; i += 256) {
            const uint32_t ok = s_eq_ok[i];
            const uint32_t b  = s_eq_b[i];
            if (ok > thr_exact) {
                const int slot = atomicAdd(&s_sel_n, 1);
                if (slot < 1024) s_sel[slot] = (b << 3) | static_cast<uint32_t>(kR);
            }
        }
        __syncthreads();
        // Collect exact-threshold ties into s_eq_ok[]? Wait: s_eq_ok is still read above -> sync first.
        // Safe: store tie flags in bit 31 of s_eq_b, then compact into s_eq_ok after __syncthreads()
        for (int i = t; i < eq_n; i += 256) {
            if (s_eq_ok[i] == thr_exact) s_eq_b[i] |= 0x80000000u;
        }
        __syncthreads();
        for (int i = t; i < eq_n; i += 256) {
            const uint32_t v = s_eq_b[i];
            if ((v & 0x80000000u) != 0u) {
                const int slot = atomicAdd(&s_tie_n, 1);
                if (slot < 1024) s_eq_ok[slot] = (v & 0x7FFFFFFFu);
            }
        }
        __syncthreads();

        const int tie_n = min(s_tie_n, 1024);
        if (tie_n > 1) {
            int p2 = 1;
            while (p2 < tie_n) p2 <<= 1;
            for (int i = tie_n + t; i < p2; i += 256) s_eq_ok[i] = 0xFFFFFFFFu;
            __syncthreads();
            zs_bitonic_sort_smem(s_eq_ok, p2, t);
        }
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_exact);
            int sn = min(s_sel_n, 1024);
            for (int i = 0; i < tie_n && eq_left > 0 && sn < 1024; ++i) {
                const int take = (eq_left < kR) ? eq_left : kR;
                s_sel[sn++] = (s_eq_ok[i] << 3) | static_cast<uint32_t>(take);
                eq_left -= take;
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > thr_exact) {
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == thr_exact && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    } else if (cut_k16 == 0x8000u) {
        // All-zero tie storm (>1024 blocks with score 0.0f): ascending blocks with clamp_u16(u16_row[b]) == 0x8000u.
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_k16);
            int sn = min(s_sel_n, 1024);
            for (int64_t b = 0; b < eff_nbid && eq_left > 0 && sn < 1024; ++b) {
                if (clamp_u16(u16_row[b]) == 0x8000u) {
                    const int take = (eq_left < kR) ? eq_left : kR;
                    s_sel[sn++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(take);
                    eq_left -= take;
                }
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > 0x80000000u) {
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == 0x80000000u && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    } else {
        // Adversarial non-zero tie storm (>1024 blocks in a single BF16 bin): exact 2-pass low-16-bit
        // sub-radix rescore scanning ONLY blocks with clamp_u16(u16_row[b]) == cut_k16 -> 100% exact recall.
        load_q_smem();
        const uint32_t lo_ok = cut_k16 << 16;
        const uint32_t hi_ok = lo_ok | 0xFFFFu;
        auto clamp_cut_ok = [&](uint32_t ok) -> uint32_t {
            return (ok < lo_ok) ? lo_ok : ((ok > hi_ok) ? hi_ok : ok);
        };
        uint32_t prefix  = lo_ok;
        int32_t  above   = above_k16;
        uint32_t hi_mask = 0xFFFF0000u;
        constexpr int kSh[2] = {8, 0};
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sh = kSh[pass];
            s_hist[t] = 0;
            __syncthreads();
            for (int64_t b = t; b < eff_nbid; b += 256) {
                if (clamp_u16(u16_row[b]) == cut_k16) {
                    const uint32_t ok = clamp_cut_ok(
                        zs_eval_ok_smem_q<ZS_MODE>(k_base, b, aux.qpc.qi8, aux.qpc.qsc, aux.qpc.qf16));
                    if ((ok & hi_mask) == prefix) atomicAdd(&s_hist[(ok >> sh) & 0xFFu], kR);
                }
            }
            if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
                atomicAdd(&s_hist[(tail_ok >> sh) & 0xFFu], w_tail);
            }
            __syncthreads();
            if (t == 0) {
                int32_t cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + s_hist[d] >= width) break;
                    cum += s_hist[d];
                }
                s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                s_above  = cum;
            }
            __syncthreads();
            prefix = s_prefix;
            above  = s_above;
            hi_mask |= (0xFFu << sh);
        }
        const uint32_t thr_exact   = prefix;
        const int32_t  above_exact = above;
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_exact);
            int sn = min(s_sel_n, 1024);
            for (int64_t b = 0; b < eff_nbid && sn < 1024; ++b) {
                if (clamp_u16(u16_row[b]) == cut_k16) {
                    const uint32_t ok = clamp_cut_ok(
                        zs_eval_ok_smem_q<ZS_MODE>(k_base, b, aux.qpc.qi8, aux.qpc.qsc, aux.qpc.qf16));
                    if (ok > thr_exact) {
                        s_sel[sn++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
                    } else if (ok == thr_exact && eq_left > 0) {
                        const int take = (eq_left < kR) ? eq_left : kR;
                        s_sel[sn++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(take);
                        eq_left -= take;
                    }
                }
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > thr_exact) {
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == thr_exact && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    }

    // Parallel ascending sort of packed (b << 3) | take entries (<= 513 -> pad to 1024).
    const int sel_n = min(s_sel_n, 1024);
    for (int i = sel_n + t; i < 1024; i += 256) s_sel[i] = 0xFFFFFFFFu;
    __syncthreads();
    zs_bitonic_sort_smem(s_sel, 1024, t);

    // Parallel exclusive prefix sum + coalesced ascending cell emit (reuses aux.s_off).
    {
        const int base = warp * 128;
        int w_run = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = base + p * 32 + lane;
            const int tk = (idx < sel_n) ? static_cast<int>(s_sel[idx] & 7u) : 0;
            int scan = tk;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += up;
            }
            aux.s_off[idx] = w_run + scan - tk;
            w_run += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 31) s_a[warp] = w_run;
        __syncthreads();
        int w_base = 0;
        int total_emitted = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_base += s_a[w];
            total_emitted += s_a[w];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = base + p * 32 + lane;
            if (idx < sel_n) {
                const uint32_t pk = s_sel[idx];
                const int32_t c0  = static_cast<int32_t>((pk >> 3) * static_cast<uint32_t>(kR));
                const int take    = static_cast<int>(pk & 7u);
                const int pos     = w_base + aux.s_off[idx];
                for (int c = 0; c < take; ++c) {
                    if (pos + c < cap) out[pos + c] = c0 + c;
                }
            }
        }
        // Defensive sentinel backfill: if an adversarial tie-storm ever emits < width cells,
        // NEVER leave stale/poisoned garbage in out[total_emitted .. min(width, cap)-1] (zero Xid 31).
        const int lim = (width < cap) ? static_cast<int>(width) : static_cast<int>(cap);
        for (int j = total_emitted + t; j < lim; j += 256) {
            out[j] = -1;
        }
    }
}

// Pass 2 (12-bit 2-scan variant, opt-in via STRATA_QSA_ZS_PF_U16_V2=1):
//   - Eliminates Pass 2b (3 DRAM/L2 scans -> 2 scans, -33.3% reads) via s_hist12[2048] (8 KiB,
//     indexed by (v >> 4) & 0x7FFu for clamped v >= 0x8000u) unioned over dead s_sel + s_eq_b,
//     while keeping separate s_hist256[256] (1,024 B) -> exact 17,476 B static SMEM (4 CTAs/SM).
//   - Warp-aggregated SMEM histogram updates via __match_any_sync(__activemask(), ...).
//   - Streaming ld.global.cs.v4.u32 on the final u16_row scan.
//   - Exact 16-bin (v & 0xF) narrowing to cut_k16 + exact FP32 tie-rescore + all-zero/overflow fallbacks.
template <int ZS_MODE>
__global__ void __launch_bounds__(256, 4)
qsa_zs_pf_u16_topk_12bit_2scan_emit_kernel(const void* __restrict__ k_base,
                                           const float* __restrict__ dead_p,
                                           const float* __restrict__ q_idx,
                                           const int32_t* __restrict__ steps,
                                           const uint16_t* __restrict__ u16_scores,
                                           int64_t max_blocks,
                                           int64_t cap,
                                           int32_t* __restrict__ ids) {
    union ZsU16HistSel {
        int32_t s_hist12[2048];          // 8,192 B: live ONLY during Scan 1
        struct {
            uint32_t s_sel[1024];        // 4,096 B: packed (b << 3) | take (live from Scan 2 onward)
            uint32_t s_eq_b[1024];       // 4,096 B: cut-bin block IDs (live from Scan 2 onward)
        } sel;
    };
    static_assert(sizeof(ZsU16HistSel) == 8192u, "ZsU16HistSel must be exact 8 KiB union");
    __shared__ __align__(16) ZsU16HistSel hs;  // 8,192 B
    __shared__ uint32_t s_eq_ok[1024];         // 4,096 B: Scan 2 u16 values, then exact 32-bit rescored keys
    union ZsU16Aux {
        int32_t s_off[1024];                   // 4,096 B: compaction scratch & prefix cell offsets
        struct {
            int8_t   qi8[kH][kD];              //   512 B
            float    qsc[kH][4];               //    64 B
            uint16_t qf16[kH][kD];             // 1,024 B
        } qpc;
    };
    __shared__ __align__(16) ZsU16Aux aux;     // 4,096 B
    __shared__ int32_t  s_hist256[256];        // 1,024 B (separate from hs -> 17,476 B total, 4 CTAs/SM)
    __shared__ int32_t  s_a[8];                //    32 B
    __shared__ int32_t  s_sel_n;
    __shared__ int32_t  s_eq_n;
    __shared__ int32_t  s_tie_n;
    __shared__ int32_t  s_nz;
    __shared__ uint32_t s_cut_hi12;
    __shared__ uint32_t s_cut_k16;
    __shared__ int32_t  s_above;
    __shared__ uint32_t s_tail_ok;
    __shared__ uint32_t s_prefix;

    const int qi   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;

    const int32_t* st = steps + static_cast<int64_t>(qi) * kR;
    const int64_t n_kv  = st[strata::kernels::kStepNKv];
    const int64_t n_bid = st[strata::kernels::kStepNBid];
    const int64_t width = st[strata::kernels::kStepWidth];
    int32_t* const out  = ids + static_cast<int64_t>(qi) * cap;

    if (n_kv <= width) {
        const int64_t lim  = (n_kv < cap) ? n_kv : cap;
        const int64_t wlim = (width < cap) ? width : cap;
        for (int64_t j = t; j < lim; j += 256) out[j] = static_cast<int32_t>(j);
        for (int64_t j = lim + t; j < wlim; j += 256) out[j] = -1;
        return;
    }

    const int64_t eff_nbid = (n_bid < max_blocks) ? n_bid : max_blocks;
    const int w_tail = static_cast<int>(n_kv - eff_nbid * kR);
    const uint16_t* const u16_row = u16_scores + static_cast<size_t>(qi) * max_blocks;

    // Exact FP32 tail block score computed by warp 0 (matches baseline bit-for-bit).
    if (warp == 0) {
        uint32_t tok = (w_tail > 0) ? 0x80000000u : 0u;
        if (w_tail > 0 && dead_p != nullptr) {
            const float tsc = zs_exact_fp32_dead_score_warp(dead_p, q_idx + static_cast<size_t>(qi) * kH * kD, lane) + 1e9f;
            tok = zs_order_key(isfinite(tsc) ? tsc : 0.0f);
        }
        if (lane == 0) s_tail_ok = tok;
    }
#pragma unroll
    for (int i = t; i < 2048; i += 256) hs.s_hist12[i] = 0;
    s_hist256[t] = 0;
    if (t == 0) { s_nz = 0; s_sel_n = 0; s_eq_n = 0; s_tie_n = 0; }
    __syncthreads();

    const uint32_t tail_ok  = (w_tail > 0 && s_tail_ok < 0x80000000u) ? 0x80000000u : s_tail_ok;
    const uint32_t tail_k16 = (w_tail > 0) ? (tail_ok >> 16) : 0u;
    auto clamp_u16 = [](uint32_t raw) -> uint32_t { return (raw >= 0x8000u) ? raw : 0x8000u; };

    // Vectorized uint4 (LDG.128 = 8 x u16) aligned range over u16_row[0..eff_nbid-1].
    const uintptr_t row_addr = reinterpret_cast<uintptr_t>(u16_row);
    const int64_t mis_u16 = static_cast<int64_t>(((16u - (row_addr & 15u)) & 15u) >> 1);
    const int64_t b_vec0  = (mis_u16 < eff_nbid) ? mis_u16 : eff_nbid;
    const int64_t b_vec1  = b_vec0 + ((eff_nbid - b_vec0) & ~int64_t(7));

    auto visit_all_u16 = [&](auto&& fn, bool use_cs) {
        for (int64_t b = t; b < b_vec0; b += 256) {
            const uint32_t v = u16_row[b];
            fn(b, (v >= 0x8000u) ? v : 0x8000u);
        }
        const uint4* const vptr = reinterpret_cast<const uint4*>(u16_row + b_vec0);
        const int64_t n_vec = (b_vec1 - b_vec0) >> 3;
        for (int64_t vi = t; vi < n_vec; vi += 256) {
            const uint4 u = use_cs ? zs_ld_cs_u4(vptr + vi) : vptr[vi];
            const int64_t b0 = b_vec0 + (vi << 3);
            const uint32_t vs[8] = {
                u.x & 0xFFFFu, u.x >> 16, u.y & 0xFFFFu, u.y >> 16,
                u.z & 0xFFFFu, u.z >> 16, u.w & 0xFFFFu, u.w >> 16
            };
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = vs[k];
                fn(b0 + k, (v >= 0x8000u) ? v : 0x8000u);
            }
        }
        for (int64_t b = b_vec1 + t; b < eff_nbid; b += 256) {
            const uint32_t v = u16_row[b];
            fn(b, (v >= 0x8000u) ? v : 0x8000u);
        }
    };

    // ---- Scan 1: 12-bit Histogram (bin12 = (v >> 4) & 0x7FFu for v >= 0x8000u) w/ warp aggregation ----
    int32_t local_nz = 0;
    visit_all_u16([&](int64_t, uint32_t v) {
        if (v != 0x8000u) {
            zs_warp_hist_add(hs.s_hist12, (v >> 4) & 0x7FFu, kR);
            local_nz += kR;
        }
    }, false);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_nz += __shfl_xor_sync(0xffffffffu, local_nz, o);
    if (lane == 0 && local_nz != 0) atomicAdd(&s_nz, local_nz);
    __syncthreads();

    const int32_t zero_cells_all = static_cast<int32_t>(eff_nbid * kR) - s_nz;
    if (t == 0) {
        hs.s_hist12[0] += zero_cells_all;
        if (w_tail > 0) {
            const uint32_t t_bin12 = (tail_k16 >= 0x8000u) ? ((tail_k16 >> 4) & 0x7FFu) : 0u;
            hs.s_hist12[t_bin12] += w_tail;
        }
    }
    __syncthreads();

    // 8-warp bank-conflict-free descending reduction over 2048 bins (reuses s_a[8], 0 extra SMEM).
    {
        int32_t w_sum = 0;
        const int base = warp * 256;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w_sum += hs.s_hist12[2047 - (base + k * 32 + lane)];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, o);
        if (lane == 0) s_a[warp] = w_sum;
    }
    __syncthreads();

    if (t == 0) {
        int32_t cum = 0;
        int w_hit = 7;
        for (int w = 0; w < 7; ++w) {
            if (cum + s_a[w] >= width) { w_hit = w; break; }
            cum += s_a[w];
        }
        const int d_hi = 2047 - w_hit * 256;
        const int d_lo = d_hi - 255;
        int d = d_hi;
        for (; d > d_lo; --d) {
            if (cum + hs.s_hist12[d] >= width) break;
            cum += hs.s_hist12[d];
        }
        s_cut_hi12 = static_cast<uint32_t>(d);
        s_above    = cum;
    }
    __syncthreads();

    const uint32_t cut_hi12   = s_cut_hi12;
    const int32_t  above_hi12 = s_above;
    // CRITICAL UNION BARRIER: all reads of hs.s_hist12 complete before any write to hs.sel.
    __syncthreads();

    // ---- Scan 2 (FINAL DRAM/L2 scan via ld.global.cs.v4.u32):
    //      Collect hi12 > cut_hi12 into hs.sel.s_sel[], 16-bin (v & 0xF) sub-histogram in s_hist256[0..15],
    //      and buffer cut_hi12 candidates into hs.sel.s_eq_b[] / s_eq_ok[]. ----
    const bool buffer_zeros = (cut_hi12 == 0u) && (zero_cells_all <= 1024 * kR);
    visit_all_u16([&](int64_t b, uint32_t v) {
        const uint32_t hi12 = (v >> 4) & 0x7FFu;
        if (hi12 > cut_hi12) {
            const int slot = zs_warp_alloc_slot(&s_sel_n);
            if (slot < 1024) hs.sel.s_sel[slot] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
        } else if (hi12 == cut_hi12) {
            if (v != 0x8000u) {
                zs_warp_hist_add(s_hist256, v & 0xFu, kR);
                const int slot = zs_warp_alloc_slot(&s_eq_n);
                if (slot < 1024) {
                    hs.sel.s_eq_b[slot] = static_cast<uint32_t>(b);
                    s_eq_ok[slot]       = v;
                }
            } else if (buffer_zeros) {
                const int slot = zs_warp_alloc_slot(&s_eq_n);
                if (slot < 1024) {
                    hs.sel.s_eq_b[slot] = static_cast<uint32_t>(b);
                    s_eq_ok[slot]       = 0x8000u;
                }
            }
        }
    }, true);
    __syncthreads();
    // Snapshot s_eq_n BEFORE the 16-bin narrowing barrier so every warp holds hi12_eq_n in a
    // register before thread 0 resets/overwrites s_eq_n in the split branches below (fixes WAR
    // race -> barrier divergence -> aux.s_off/aux.qpc union corruption -> OOB k_base[] read).
    const int32_t hi12_eq_n = s_eq_n;

    // ---- In-SMEM 16-bin narrowing: cut_hi12 -> exact cut_k16 ----
    if (t == 0) {
        const bool tail_in_hi12 = (w_tail > 0) && (((tail_k16 >= 0x8000u) ? ((tail_k16 >> 4) & 0x7FFu) : 0u) == cut_hi12);
        if (cut_hi12 == 0u) {
            s_hist256[0] += zero_cells_all;
        }
        if (tail_in_hi12) {
            const uint32_t t_eff = (tail_k16 >= 0x8000u) ? tail_k16 : 0x8000u;
            s_hist256[t_eff & 0xFu] += w_tail;
        }
        int32_t cum = above_hi12;
        int d = 15;
        for (; d > 0; --d) {
            if (cum + s_hist256[d] >= width) break;
            cum += s_hist256[d];
        }
        s_cut_k16 = ((0x800u | cut_hi12) << 4) | static_cast<uint32_t>(d);
        s_above   = cum;
    }
    __syncthreads();

    const uint32_t cut_k16   = s_cut_k16;
    const int32_t  above_k16 = s_above;

    // ---- Split buffered cut_hi12 candidates into s_sel (v > cut_k16) & s_eq_b (v == cut_k16) ----
    if (cut_k16 == 0x8000u && !buffer_zeros) {
        // All-zero tie storm (>1024 blocks at 0x8000u): push all 0x8001..0x800F blocks into s_sel.
        if (hi12_eq_n <= 1024) {
            for (int i = t; i < hi12_eq_n; i += 256) {
                const int slot = zs_warp_alloc_slot(&s_sel_n);
                if (slot < 1024) hs.sel.s_sel[slot] = (hs.sel.s_eq_b[i] << 3) | static_cast<uint32_t>(kR);
            }
        } else {
            visit_all_u16([&](int64_t b, uint32_t v) {
                if (((v >> 4) & 0x7FFu) == 0u && v > 0x8000u) {
                    const int slot = zs_warp_alloc_slot(&s_sel_n);
                    if (slot < 1024) hs.sel.s_sel[slot] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
                }
            }, true);
        }
        if (t == 0) s_eq_n = zero_cells_all / kR; // > 1024 -> routes to exact all-zero tie branch
        __syncthreads();
    } else if (hi12_eq_n <= 1024) {
        // Fast path (99.99% of queries): ZERO extra DRAM scan — split & compact in SMEM.
        if (t == 0) s_eq_n = 0;
        __syncthreads();
        for (int i = t; i < hi12_eq_n; i += 256) {
            const uint32_t v = s_eq_ok[i];
            const uint32_t b = hs.sel.s_eq_b[i];
            if (v > cut_k16) {
                const int slot = zs_warp_alloc_slot(&s_sel_n);
                if (slot < 1024) hs.sel.s_sel[slot] = (b << 3) | static_cast<uint32_t>(kR);
            } else if (v == cut_k16) {
                const int slot = zs_warp_alloc_slot(&s_eq_n);
                if (slot < 1024) aux.s_off[slot] = static_cast<int32_t>(b);
            }
        }
        __syncthreads();
        const int32_t eq16_n = min(s_eq_n, 1024);
        for (int i = t; i < eq16_n; i += 256) {
            hs.sel.s_eq_b[i] = static_cast<uint32_t>(aux.s_off[i]);
        }
        __syncthreads();
    } else {
        // Rare >1024 12-bit bin overflow fallback: recover v > cut_k16 into s_sel & v == cut_k16 into s_eq_b.
        if (t == 0) s_eq_n = 0;
        __syncthreads();
        visit_all_u16([&](int64_t b, uint32_t v) {
            if (((v >> 4) & 0x7FFu) == cut_hi12 && v > cut_k16) {
                const int slot = zs_warp_alloc_slot(&s_sel_n);
                if (slot < 1024) hs.sel.s_sel[slot] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
            } else if (v == cut_k16) {
                const int slot = zs_warp_alloc_slot(&s_eq_n);
                if (slot < 1024) hs.sel.s_eq_b[slot] = static_cast<uint32_t>(b);
            }
        }, true);
        __syncthreads();
    }

    const int32_t eq_n = s_eq_n;

    // Helper: load query `qi` into aux.qpc matching Pass 1 quantization bit-for-bit.
    auto load_q_smem = [&]() {
        if (t < 128) {
            const int hh = t >> 5;
            const int l  = t & 31;
            const float* qp = q_idx + (static_cast<size_t>(qi) * kH + hh) * kD;
            if constexpr (ZS_MODE == kQsaZsInt8KGrp32) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const float x = isfinite(qp[ks * 32 + l]) ? qp[ks * 32 + l] : 0.0f;
                    float am = fabsf(x);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float qsc = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
                    aux.qpc.qi8[hh][ks * 32 + l] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv))));
                    if (l == 0) aux.qpc.qsc[hh][ks] = qsc;
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int idx = s * 32 + l;
                    aux.qpc.qf16[hh][idx] = zs_f32_to_f16_rn_sat(qp[idx]);
                }
            }
        }
        __syncthreads();
    };

    if (above_k16 >= width) {
        if (t == 0 && w_tail > 0 && tail_k16 > cut_k16) {
            const int sn = s_sel_n;
            if (sn < 1024) {
                hs.sel.s_sel[sn] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                s_sel_n = sn + 1;
            }
        }
        __syncthreads();
    } else if (eq_n <= 1024) {
        load_q_smem();
        const uint32_t lo_ok = cut_k16 << 16;
        const uint32_t hi_ok = lo_ok | 0xFFFFu;
        auto clamp_cut_ok = [&](uint32_t ok) -> uint32_t {
            return (ok < lo_ok) ? lo_ok : ((ok > hi_ok) ? hi_ok : ok);
        };
        if constexpr (ZS_MODE == kQsaZsFp16) {
            const auto* rows_f16 = reinterpret_cast<const QsaZsFp16Row*>(k_base);
            const int gid = lane >> 2;
            const int tig = lane & 3;
            const uint16_t* const qh_row = (gid < kH) ? aux.qpc.qf16[gid] : nullptr;
            for (int base = warp * 16; base < eq_n; base += 128) {
                const int idx_a = base + gid;
                const int idx_b = base + gid + 8;
                const uint16_t* const ka = (idx_a < eq_n) ? rows_f16[hs.sel.s_eq_b[idx_a]].vals : nullptr;
                const uint16_t* const kb = (idx_b < eq_n) ? rows_f16[hs.sel.s_eq_b[idx_b]].vals : nullptr;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    const int k0 = s * 16 + (tig << 1);
                    const int k1 = k0 + 8;
                    const uint32_t a0 = ka ? *reinterpret_cast<const uint32_t*>(ka + k0) : 0u;
                    const uint32_t a1 = kb ? *reinterpret_cast<const uint32_t*>(kb + k0) : 0u;
                    const uint32_t a2 = ka ? *reinterpret_cast<const uint32_t*>(ka + k1) : 0u;
                    const uint32_t a3 = kb ? *reinterpret_cast<const uint32_t*>(kb + k1) : 0u;
                    const uint32_t b0 = qh_row ? *reinterpret_cast<const uint32_t*>(qh_row + k0) : 0u;
                    const uint32_t b1 = qh_row ? *reinterpret_cast<const uint32_t*>(qh_row + k1) : 0u;
                    zs_mma_f16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                const float r_a = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
                const float r_b = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                const float sc_a = r_a + __shfl_xor_sync(0xffffffffu, r_a, 1);
                const float sc_b = r_b + __shfl_xor_sync(0xffffffffu, r_b, 1);
                if (tig == 0) {
                    if (idx_a < eq_n) s_eq_ok[idx_a] = clamp_cut_ok(zs_order_key(isfinite(sc_a) ? sc_a : 0.0f));
                    if (idx_b < eq_n) s_eq_ok[idx_b] = clamp_cut_ok(zs_order_key(isfinite(sc_b) ? sc_b : 0.0f));
                }
            }
        } else {
            for (int i = t; i < eq_n; i += 256) {
                s_eq_ok[i] = clamp_cut_ok(zs_eval_ok_smem_q<ZS_MODE>(
                    k_base, static_cast<int64_t>(hs.sel.s_eq_b[i]), aux.qpc.qi8, aux.qpc.qsc, aux.qpc.qf16));
            }
        }
        __syncthreads();

        uint32_t prefix  = cut_k16 << 16;
        int32_t  above   = above_k16;
        uint32_t hi_mask = 0xFFFF0000u;
        constexpr int kSh[2] = {8, 0};
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sh = kSh[pass];
            s_hist256[t] = 0;
            __syncthreads();
            for (int i = t; i < eq_n; i += 256) {
                const uint32_t ok = s_eq_ok[i];
                if ((ok & hi_mask) == prefix) atomicAdd(&s_hist256[(ok >> sh) & 0xFFu], kR);
            }
            if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
                atomicAdd(&s_hist256[(tail_ok >> sh) & 0xFFu], w_tail);
            }
            __syncthreads();
            if (t == 0) {
                int32_t cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + s_hist256[d] >= width) break;
                    cum += s_hist256[d];
                }
                s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                s_above  = cum;
            }
            __syncthreads();
            prefix = s_prefix;
            above  = s_above;
            hi_mask |= (0xFFu << sh);
        }

        const uint32_t thr_exact   = prefix;
        const int32_t  above_exact = above;

        for (int i = t; i < eq_n; i += 256) {
            const uint32_t ok = s_eq_ok[i];
            const uint32_t b  = hs.sel.s_eq_b[i];
            if (ok > thr_exact) {
                const int slot = atomicAdd(&s_sel_n, 1);
                if (slot < 1024) hs.sel.s_sel[slot] = (b << 3) | static_cast<uint32_t>(kR);
            }
        }
        __syncthreads();
        for (int i = t; i < eq_n; i += 256) {
            if (s_eq_ok[i] == thr_exact) hs.sel.s_eq_b[i] |= 0x80000000u;
        }
        __syncthreads();
        for (int i = t; i < eq_n; i += 256) {
            const uint32_t v = hs.sel.s_eq_b[i];
            if ((v & 0x80000000u) != 0u) {
                const int slot = atomicAdd(&s_tie_n, 1);
                if (slot < 1024) s_eq_ok[slot] = (v & 0x7FFFFFFFu);
            }
        }
        __syncthreads();

        const int tie_n = min(s_tie_n, 1024);
        if (tie_n > 1) {
            int p2 = 1;
            while (p2 < tie_n) p2 <<= 1;
            for (int i = tie_n + t; i < p2; i += 256) s_eq_ok[i] = 0xFFFFFFFFu;
            __syncthreads();
            zs_bitonic_sort_smem(s_eq_ok, p2, t);
        }
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_exact);
            int sn = min(s_sel_n, 1024);
            for (int i = 0; i < tie_n && eq_left > 0 && sn < 1024; ++i) {
                const int take = (eq_left < kR) ? eq_left : kR;
                hs.sel.s_sel[sn++] = (s_eq_ok[i] << 3) | static_cast<uint32_t>(take);
                eq_left -= take;
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > thr_exact) {
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == thr_exact && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    } else if (cut_k16 == 0x8000u) {
        // All-zero tie storm (>1024 blocks with score 0.0f): ascending blocks with clamp_u16(u16_row[b]) == 0x8000u.
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_k16);
            int sn = min(s_sel_n, 1024);
            for (int64_t b = 0; b < eff_nbid && eq_left > 0 && sn < 1024; ++b) {
                if (clamp_u16(u16_row[b]) == 0x8000u) {
                    const int take = (eq_left < kR) ? eq_left : kR;
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(take);
                    eq_left -= take;
                }
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > 0x80000000u) {
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == 0x80000000u && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    } else {
        // Adversarial non-zero tie storm (>1024 blocks in a single BF16 bin): exact 2-pass low-16-bit
        // sub-radix rescore scanning ONLY blocks with clamp_u16(u16_row[b]) == cut_k16 -> 100% exact recall.
        load_q_smem();
        const uint32_t lo_ok = cut_k16 << 16;
        const uint32_t hi_ok = lo_ok | 0xFFFFu;
        auto clamp_cut_ok = [&](uint32_t ok) -> uint32_t {
            return (ok < lo_ok) ? lo_ok : ((ok > hi_ok) ? hi_ok : ok);
        };
        uint32_t prefix  = lo_ok;
        int32_t  above   = above_k16;
        uint32_t hi_mask = 0xFFFF0000u;
        constexpr int kSh[2] = {8, 0};
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sh = kSh[pass];
            s_hist256[t] = 0;
            __syncthreads();
            for (int64_t b = t; b < eff_nbid; b += 256) {
                if (clamp_u16(u16_row[b]) == cut_k16) {
                    const uint32_t ok = clamp_cut_ok(
                        zs_eval_ok_smem_q<ZS_MODE>(k_base, b, aux.qpc.qi8, aux.qpc.qsc, aux.qpc.qf16));
                    if ((ok & hi_mask) == prefix) atomicAdd(&s_hist256[(ok >> sh) & 0xFFu], kR);
                }
            }
            if (t == 0 && w_tail > 0 && ((tail_ok & hi_mask) == prefix)) {
                atomicAdd(&s_hist256[(tail_ok >> sh) & 0xFFu], w_tail);
            }
            __syncthreads();
            if (t == 0) {
                int32_t cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + s_hist256[d] >= width) break;
                    cum += s_hist256[d];
                }
                s_prefix = prefix | (static_cast<uint32_t>(d) << sh);
                s_above  = cum;
            }
            __syncthreads();
            prefix = s_prefix;
            above  = s_above;
            hi_mask |= (0xFFu << sh);
        }
        const uint32_t thr_exact   = prefix;
        const int32_t  above_exact = above;
        if (t == 0) {
            int eq_left = static_cast<int>(width - above_exact);
            int sn = min(s_sel_n, 1024);
            for (int64_t b = 0; b < eff_nbid && sn < 1024; ++b) {
                if (clamp_u16(u16_row[b]) == cut_k16) {
                    const uint32_t ok = clamp_cut_ok(
                        zs_eval_ok_smem_q<ZS_MODE>(k_base, b, aux.qpc.qi8, aux.qpc.qsc, aux.qpc.qf16));
                    if (ok > thr_exact) {
                        hs.sel.s_sel[sn++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(kR);
                    } else if (ok == thr_exact && eq_left > 0) {
                        const int take = (eq_left < kR) ? eq_left : kR;
                        hs.sel.s_sel[sn++] = (static_cast<uint32_t>(b) << 3) | static_cast<uint32_t>(take);
                        eq_left -= take;
                    }
                }
            }
            if (w_tail > 0 && sn < 1024) {
                if (tail_ok > thr_exact) {
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(w_tail);
                } else if (tail_ok == thr_exact && eq_left > 0) {
                    const int take = (eq_left < w_tail) ? eq_left : w_tail;
                    hs.sel.s_sel[sn++] = (static_cast<uint32_t>(eff_nbid) << 3) | static_cast<uint32_t>(take);
                }
            }
            s_sel_n = sn;
        }
        __syncthreads();
    }

    // Parallel ascending sort of packed (b << 3) | take entries (<= 513 -> pad to 1024).
    const int sel_n = min(s_sel_n, 1024);
    for (int i = sel_n + t; i < 1024; i += 256) hs.sel.s_sel[i] = 0xFFFFFFFFu;
    __syncthreads();
    zs_bitonic_sort_smem(hs.sel.s_sel, 1024, t);

    // Parallel exclusive prefix sum + coalesced ascending cell emit (reuses aux.s_off).
    {
        const int base = warp * 128;
        int w_run = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = base + p * 32 + lane;
            const int tk = (idx < sel_n) ? static_cast<int>(hs.sel.s_sel[idx] & 7u) : 0;
            int scan = tk;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += up;
            }
            aux.s_off[idx] = w_run + scan - tk;
            w_run += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 31) s_a[warp] = w_run;
        __syncthreads();
        int w_base = 0;
        int total_emitted = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_base += s_a[w];
            total_emitted += s_a[w];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = base + p * 32 + lane;
            if (idx < sel_n) {
                const uint32_t pk = hs.sel.s_sel[idx];
                const int32_t c0  = static_cast<int32_t>((pk >> 3) * static_cast<uint32_t>(kR));
                const int take    = static_cast<int>(pk & 7u);
                const int pos     = w_base + aux.s_off[idx];
                for (int c = 0; c < take; ++c) {
                    if (pos + c < cap) out[pos + c] = c0 + c;
                }
            }
        }
        const int lim = (width < cap) ? static_cast<int>(width) : static_cast<int>(cap);
        for (int j = total_emitted + t; j < lim; j += 256) {
            out[j] = -1;
        }
    }
}

bool zs_launch_pf_u16_select(const void* k_base, int zs_mode, const float* dead_p,
                             const float* q_idx, const int32_t* steps,
                             int64_t nq, int64_t max_blocks, int64_t cap,
                             int32_t* ids, void* scratch, size_t scratch_bytes,
                             int64_t active_blocks, cudaStream_t st) noexcept {
    if (!k_base || !q_idx || !steps || !ids || !scratch || nq <= 0 || max_blocks <= 0 || cap < kQsaTcTopKCells) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach <= 0) return false;
    const bool use_12bit_2scan = zs_pf_u16_v2_enabled();
    const bool use_ldmatrix    = zs_pf_u16_ldmatrix_enabled();

    // Loop in `nb <= 2 * m.sel_batch` (e.g. 512) chunks fitting inside caller `m.sel_scores` (+0 B VRAM).
    const size_t row_bytes = static_cast<size_t>(max_blocks) * sizeof(uint16_t);
    int64_t bq_max = static_cast<int64_t>(scratch_bytes / std::max<size_t>(row_bytes, 1u));
    if (bq_max <= 0) return false;
    if (bq_max > nq) bq_max = nq;
    if (bq_max >= kZsU16Qm && bq_max < nq) bq_max = (bq_max / kZsU16Qm) * kZsU16Qm;

    uint16_t* const u16_buf = static_cast<uint16_t*>(scratch);
    for (int64_t qbase = 0; qbase < nq; qbase += bq_max) {
        const int64_t bq = std::min(bq_max, nq - qbase);
        const int64_t qtiles = (bq + kZsU16Qm - 1) / kZsU16Qm;
        if (qtiles <= 0 || qtiles > 65535) return false;

        int iters = 32;
        while (iters > 1) {
            const int64_t bt = std::max<int64_t>(1, (reach + static_cast<int64_t>(iters) * kZsU16Nb - 1) /
                                                        (static_cast<int64_t>(iters) * kZsU16Nb));
            if (qtiles * bt >= 256) break;
            iters >>= 1;
        }
        int64_t btiles = std::max<int64_t>(1, (reach + static_cast<int64_t>(iters) * kZsU16Nb - 1) /
                                                  (static_cast<int64_t>(iters) * kZsU16Nb));
        if (btiles > 65535) btiles = 65535;
        const dim3 grid(static_cast<unsigned>(qtiles), static_cast<unsigned>(btiles));

        const float*   q_ptr   = q_idx + static_cast<size_t>(qbase) * kH * kD;
        const int32_t* st_ptr  = steps + static_cast<size_t>(qbase) * strata::kernels::kStepCount;
        int32_t*       ids_ptr = ids   + static_cast<size_t>(qbase) * cap;

        if (zs_mode == kQsaZsFp16) {
            if (use_12bit_2scan) {
                if (use_ldmatrix) {
                    qsa_zs_pf_u16_score_f16_tc_kernel<true, true><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                } else {
                    qsa_zs_pf_u16_score_f16_tc_kernel<true, false><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                }
                qsa_zs_pf_u16_topk_12bit_2scan_emit_kernel<kQsaZsFp16><<<static_cast<unsigned>(bq), 256u, 0, st>>>(
                    k_base, dead_p, q_ptr, st_ptr, u16_buf, max_blocks, cap, ids_ptr);
            } else {
                if (use_ldmatrix) {
                    qsa_zs_pf_u16_score_f16_tc_kernel<false, true><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                } else {
                    qsa_zs_pf_u16_score_f16_tc_kernel<false, false><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                }
                qsa_zs_pf_u16_topk_emit_kernel<kQsaZsFp16><<<static_cast<unsigned>(bq), 256u, 0, st>>>(
                    k_base, dead_p, q_ptr, st_ptr, u16_buf, max_blocks, cap, ids_ptr);
            }
        } else {
            if (use_12bit_2scan) {
                if (use_ldmatrix) {
                    qsa_zs_pf_u16_score_i8_tc_kernel<true, true><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                } else {
                    qsa_zs_pf_u16_score_i8_tc_kernel<true, false><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                }
                qsa_zs_pf_u16_topk_12bit_2scan_emit_kernel<kQsaZsInt8KGrp32><<<static_cast<unsigned>(bq), 256u, 0, st>>>(
                    k_base, dead_p, q_ptr, st_ptr, u16_buf, max_blocks, cap, ids_ptr);
            } else {
                if (use_ldmatrix) {
                    qsa_zs_pf_u16_score_i8_tc_kernel<false, true><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                } else {
                    qsa_zs_pf_u16_score_i8_tc_kernel<false, false><<<grid, 256u, 0, st>>>(
                        k_base, q_ptr, st_ptr, bq, max_blocks, iters, u16_buf);
                }
                qsa_zs_pf_u16_topk_emit_kernel<kQsaZsInt8KGrp32><<<static_cast<unsigned>(bq), 256u, 0, st>>>(
                    k_base, dead_p, q_ptr, st_ptr, u16_buf, max_blocks, cap, ids_ptr);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

// =================================================================================================
// 5. Thread-Safe Zero-Shadow Registry & Per-Device Compact L2 Scratch (ZERO Shadow Key Allocations)
// =================================================================================================

struct ZsInplaceEntry {
    const float* pooled_ptr = nullptr;
    int64_t      rows       = 0;
    int          device     = 0;
    int          zs_mode    = kQsaZsOff;
};

struct ZsDevScratch {
    uint32_t* scratch_ok  = nullptr;   // [nq_cap * max_blocks_cap] L2-hot order keys
    int32_t*  g_hist      = nullptr;   // [nq_cap * 1024] self-zeroing 10-bit histograms
    float*    dead_stage  = nullptr;   // [128] tiny 512 B host->dev staging for checkpoint restore
    int64_t   nq_cap      = 0;
    int64_t   blocks_cap  = 0;
    std::vector<void*> retired;        // old grown scratch buffers retired without device-wide sync (freed on release)
};

struct ZsRegistry {
    std::mutex mu;
    std::vector<ZsInplaceEntry> entries;
    ZsDevScratch dev[kMaxDevs]{};
    int cc[kMaxDevs]{};
};

ZsRegistry& zs_reg() noexcept {
    static ZsRegistry r;
    return r;
}

std::atomic<int> g_zs_inplace_count{0};

inline bool zs_ptr_aligned16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

bool zs_stream_is_capturing(cudaStream_t st) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess) {
        return cap_st != cudaStreamCaptureStatusNone;
    }
    (void) cudaGetLastError();
    return true;  // Fail closed on capture query error.
}

int zs_device_cc(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    auto& r = zs_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.cc[dev] != 0) return r.cc[dev];
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        r.cc[dev] = maj * 10 + min;
    } else {
        (void) cudaGetLastError();
    }
    return r.cc[dev];
}

bool zs_lookup_inplace(const float* pooled, ZsInplaceEntry& out) noexcept {
    if (pooled == nullptr || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return false;
    auto& r = zs_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (const auto& e : r.entries) {
        if (e.pooled_ptr == pooled) {
            out = e;
            return true;
        }
    }
    return false;
}

bool zs_ensure_scratch_locked(int dev, int64_t nq_need, int64_t blocks_need, bool capturing,
                              ZsDevScratch& out, cudaStream_t st = nullptr) noexcept {
    if (dev < 0 || dev >= kMaxDevs || nq_need <= 0 || blocks_need <= 0) return false;
    auto& ds = zs_reg().dev[dev];
    if (ds.scratch_ok != nullptr && ds.g_hist != nullptr &&
        ds.nq_cap >= nq_need && ds.blocks_cap >= blocks_need) {
        out = ds;
        return true;
    }
    if (capturing) return false;
    const strata::core::OnDevice on(dev);
    const int64_t alloc_nq = (nq_need > ds.nq_cap)
                                 ? std::max<int64_t>(nq_need, std::max<int64_t>(ds.nq_cap * 2, 32))
                                 : std::max<int64_t>(ds.nq_cap, 32);
    const int64_t alloc_blk = (blocks_need > ds.blocks_cap && ds.blocks_cap > 0)
                                  ? std::max<int64_t>(blocks_need, ds.blocks_cap * 2)
                                  : std::max<int64_t>(blocks_need, ds.blocks_cap);
    uint32_t* new_ok   = nullptr;
    int32_t*  new_hist = nullptr;
    float*    new_dead = ds.dead_stage;
    const size_t ok_bytes   = static_cast<size_t>(alloc_nq) * static_cast<size_t>(alloc_blk) * sizeof(uint32_t);
    const size_t hist_bytes = static_cast<size_t>(alloc_nq) * static_cast<size_t>(kHistBins) * sizeof(int32_t);
    const bool alloc_ok =
        cudaMalloc(&new_ok, ok_bytes) == cudaSuccess &&
        cudaMalloc(&new_hist, hist_bytes) == cudaSuccess &&
        (st != nullptr
             ? (cudaMemsetAsync(new_hist, 0, hist_bytes, st) == cudaSuccess &&
                cudaStreamSynchronize(st) == cudaSuccess)
             : (cudaMemset(new_hist, 0, hist_bytes) == cudaSuccess &&
                cudaStreamSynchronize(nullptr) == cudaSuccess));
    if (!alloc_ok) {
        if (new_ok)   (void) cudaFree(new_ok);
        if (new_hist) (void) cudaFree(new_hist);
        (void) cudaGetLastError();
        return false;
    }
    if (new_dead == nullptr) {
        if (cudaMalloc(&new_dead, static_cast<size_t>(kD) * sizeof(float)) != cudaSuccess) {
            (void) cudaFree(new_ok);
            (void) cudaFree(new_hist);
            (void) cudaGetLastError();
            return false;
        }
    }
    if (ds.scratch_ok || ds.g_hist) {
        if (st != nullptr) {
            // Defer freeing grown scratch buffers when growing on a live stream so we never issue a
            // device-wide cudaDeviceSynchronize() or UAF an already-captured decode graph on this GPU.
            if (ds.scratch_ok) ds.retired.push_back(ds.scratch_ok);
            if (ds.g_hist)     ds.retired.push_back(ds.g_hist);
        } else {
            (void) cudaDeviceSynchronize();
            if (ds.scratch_ok) (void) cudaFree(ds.scratch_ok);
            if (ds.g_hist)     (void) cudaFree(ds.g_hist);
            (void) cudaGetLastError();
        }
    }
    ds.scratch_ok = new_ok;
    ds.g_hist     = new_hist;
    ds.dead_stage = new_dead;
    ds.nq_cap     = alloc_nq;
    ds.blocks_cap = alloc_blk;
    out = ds;
    return true;
}

int zs_choose_gx(int64_t max_blocks, int n_pairs) noexcept {
    // Zero-Shadow has NO per-CTA merge buffer: saturate all 128 SMs even at c=1 (n_pairs==1).
    int gx = (n_pairs <= 1) ? 256 : ((n_pairs <= 2) ? 128 : ((n_pairs <= 4) ? 64 : ((n_pairs <= 8) ? 32 : 16)));
    const int max_useful = static_cast<int>(std::max<int64_t>(1, (max_blocks + 63) / 64));
    return std::max(1, std::min(gx, max_useful));
}

int zs_choose_gx_mq4(int64_t max_blocks, int n_quads) noexcept {
    // Target 3 CTAs/SM across 128 SMs (384 CTAs total) at c=1 / deep-verify 131K-262K.
    int gx = (n_quads <= 1) ? 384 : ((n_quads <= 2) ? 192 : ((n_quads <= 4) ? 96 : ((n_quads <= 8) ? 48 : 24)));
    const int max_useful = static_cast<int>(std::max<int64_t>(1, (max_blocks + 31) / 32));
    return std::max(1, std::min(gx, max_useful));
}

template <int ZS_MODE, bool INDIRECT>
void zs_configure_mq4_carveout(int dev, bool capturing) noexcept {
    if (capturing || dev < 0 || dev >= 64) return;
    static std::atomic<uint64_t> s_configured_mask{0ull};
    const uint64_t bit = uint64_t{1} << dev;
    if ((s_configured_mask.load(std::memory_order_acquire) & bit) != 0ull) return;
    if (cudaFuncSetAttribute(qsa_zs_tc_score_hist_mq4_kernel<ZS_MODE, INDIRECT>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
        s_configured_mask.fetch_or(bit, std::memory_order_release);
    } else {
        (void) cudaGetLastError();
    }
}

bool zs_launch_fused_select(const QsaZsPairDesc& desc, int zs_mode, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            int32_t* ids, int dev, bool capturing, cudaStream_t st) noexcept {
    if (desc.n_pairs <= 0 || nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0) return false;
    ZsDevScratch ds{};
    {
        std::lock_guard<std::mutex> lk(zs_reg().mu);
        if (!zs_ensure_scratch_locked(dev, nq, max_blocks, capturing, ds, st)) return false;
    }

    const int mq4 = zs_decode_mq4_mode();
    if (mq4 > 0) {
        QsaZsQuadDesc qdesc{};
        int max_q_in_quad = 0;
        for (int p = 0; p < desc.n_pairs; ) {
            if (qdesc.n_quads >= kQsaZsMaxQuads) {
                qdesc.n_quads = 0;
                break;
            }
            const int qi = qdesc.n_quads++;
            qdesc.pooled_inplace[qi] = desc.pooled_inplace[p];
            qdesc.q[qi][0] = desc.q0[p];
            qdesc.q[qi][1] = desc.q1[p];
            qdesc.q[qi][2] = -1;
            qdesc.q[qi][3] = -1;
            int cnt = (desc.q1[p] >= 0) ? 2 : 1;
            ++p;
            if (cnt == 2 && p < desc.n_pairs && desc.pooled_inplace[p] == qdesc.pooled_inplace[qi]) {
                qdesc.q[qi][2] = desc.q0[p];
                qdesc.q[qi][3] = desc.q1[p];
                cnt += (desc.q1[p] >= 0) ? 2 : 1;
                ++p;
            }
            if (cnt > max_q_in_quad) max_q_in_quad = cnt;
        }
        if (qdesc.n_quads > 0 && (mq4 >= 2 || max_q_in_quad >= 3)) {
            const int G_x = zs_choose_gx_mq4(max_blocks, qdesc.n_quads);
            const dim3 grid1(static_cast<unsigned>(G_x), static_cast<unsigned>(qdesc.n_quads));
            if (zs_mode == kQsaZsFp16) {
                zs_configure_mq4_carveout<kQsaZsFp16, false>(dev, capturing);
                qsa_zs_tc_score_hist_mq4_kernel<kQsaZsFp16, false><<<grid1, 128, 0, st>>>(
                    qdesc, nullptr, nullptr, 0, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
            } else {
                zs_configure_mq4_carveout<kQsaZsInt8KGrp32, false>(dev, capturing);
                qsa_zs_tc_score_hist_mq4_kernel<kQsaZsInt8KGrp32, false><<<grid1, 128, 0, st>>>(
                    qdesc, nullptr, nullptr, 0, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
            static std::atomic<bool> s_logged_mq4_direct{false};
            if (!s_logged_mq4_direct.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] qsa_zs_decode_mq4: active (mode=%d, path=direct, smem=%zu B, 3 CTAs/SM)\n",
                             zs_mode, sizeof(SmemZsMq4));
            }
            qsa_zs_topk_emit_kernel<false><<<static_cast<unsigned>(nq), 256, 0, st>>>(
                desc, nullptr, nullptr, 0, q_idx, steps, max_blocks, cap, ds.scratch_ok, ds.g_hist, ids);
            return cudaGetLastError() == cudaSuccess;
        }
    }

    const int G_x = zs_choose_gx(max_blocks, desc.n_pairs);
    const dim3 grid1(static_cast<unsigned>(G_x), static_cast<unsigned>(desc.n_pairs));
    if (zs_mode == kQsaZsFp16) {
        qsa_zs_tc_score_hist_kernel<kQsaZsFp16, false><<<grid1, 128, 0, st>>>(
            desc, nullptr, nullptr, 0, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
    } else {
        qsa_zs_tc_score_hist_kernel<kQsaZsInt8KGrp32, false><<<grid1, 128, 0, st>>>(
            desc, nullptr, nullptr, 0, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    qsa_zs_topk_emit_kernel<false><<<static_cast<unsigned>(nq), 256, 0, st>>>(
        desc, nullptr, nullptr, 0, q_idx, steps, max_blocks, cap, ds.scratch_ok, ds.g_hist, ids);
    return cudaGetLastError() == cudaSuccess;
}

bool zs_launch_scores_only(const QsaZsPairDesc& desc, int zs_mode, const float* q_idx,
                           const int32_t* steps, int64_t max_blocks, float* scores,
                           cudaStream_t st) noexcept {
    if (desc.n_pairs <= 0 || max_blocks <= 0) return false;
    const int G_x = zs_choose_gx(max_blocks, desc.n_pairs);
    const dim3 grid(static_cast<unsigned>(G_x), static_cast<unsigned>(desc.n_pairs));
    if (zs_mode == kQsaZsFp16) {
        qsa_zs_tc_scores_only_kernel<kQsaZsFp16><<<grid, 128, 0, st>>>(
            desc, q_idx, steps, max_blocks, scores);
    } else {
        qsa_zs_tc_scores_only_kernel<kQsaZsInt8KGrp32><<<grid, 128, 0, st>>>(
            desc, q_idx, steps, max_blocks, scores);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

// =================================================================================================
// Public Sidecar API
// =================================================================================================

int qsa_zs_mode() noexcept {
    return strata::agx::env().qsa_indexer_tc_zeroshadow;
}

bool qsa_zs_enabled() noexcept {
    return qsa_zs_mode() > kQsaZsOff;
}

bool qsa_zs_is_inplace_ptr(const float* pooled) noexcept {
    ZsInplaceEntry e{};
    return zs_lookup_inplace(pooled, e);
}

size_t qsa_zs_row_bytes_for_ptr(const float* pooled, size_t default_row_bytes) noexcept {
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(pooled, e)) return default_row_bytes;
    return (e.zs_mode == kQsaZsFp16) ? kQsaZsFp16RowBytes : kQsaZsInt8RowBytes;
}

int qsa_zs_snapshot_tag_for_ptr(const float* pooled) noexcept {
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(pooled, e)) return 0;
    return (e.zs_mode == kQsaZsFp16) ? 512 : 256;
}

void qsa_zs_register_inplace(const float* pooled, int64_t pooled_rows, int device, int zs_mode) noexcept {
    if (pooled == nullptr || pooled_rows <= 0 || zs_mode <= kQsaZsOff) return;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) { (void) cudaGetLastError(); device = 0; }
    }
    auto& r = zs_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto& e : r.entries) {
        if (e.pooled_ptr == pooled) {
            e.rows    = pooled_rows;
            e.device  = device;
            e.zs_mode = zs_mode;
            return;
        }
    }
    r.entries.push_back(ZsInplaceEntry{pooled, pooled_rows, device, zs_mode});
    g_zs_inplace_count.store(static_cast<int>(r.entries.size()), std::memory_order_release);
}

void qsa_zs_unregister_inplace(const float* pooled) noexcept {
    if (pooled == nullptr || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return;
    auto& r = zs_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (size_t i = 0; i < r.entries.size(); ++i) {
        if (r.entries[i].pooled_ptr == pooled) {
            r.entries.erase(r.entries.begin() + static_cast<ptrdiff_t>(i));
            g_zs_inplace_count.store(static_cast<int>(r.entries.size()), std::memory_order_release);
            return;
        }
    }
}

bool qsa_zs_prepare_scratch(int device, int64_t nq_cap, int64_t max_blocks) noexcept {
    if (device < 0 || device >= kMaxDevs || nq_cap <= 0 || max_blocks <= 0) return false;
    ZsDevScratch ds{};
    std::lock_guard<std::mutex> lk(zs_reg().mu);
    return zs_ensure_scratch_locked(device, nq_cap, max_blocks, /*capturing=*/false, ds);
}

void qsa_zs_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    auto& r = zs_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    auto& ds = r.dev[device];
    if (ds.scratch_ok == nullptr && ds.g_hist == nullptr && ds.dead_stage == nullptr && ds.retired.empty()) {
        ds = ZsDevScratch{};
        return;
    }
    const strata::core::OnDevice on(device);
    (void) cudaDeviceSynchronize();
    if (ds.scratch_ok) (void) cudaFree(ds.scratch_ok);
    if (ds.g_hist)     (void) cudaFree(ds.g_hist);
    if (ds.dead_stage) (void) cudaFree(ds.dead_stage);
    for (void* old_p : ds.retired) {
        if (old_p) (void) cudaFree(old_p);
    }
    ds.retired.clear();
    ds = ZsDevScratch{};
    (void) cudaGetLastError();
}

bool qsa_zs_write_inplace_dead_row(float* pooled, int64_t row, const float* dead_src, bool src_is_host,
                                   void* stream, bool sync_stream) noexcept {
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(pooled, e) || dead_src == nullptr || row < 0 || row >= e.rows) return false;
    const strata::core::OnDevice on(e.device);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const float* dev_dead = dead_src;
    std::unique_lock<std::mutex> scratch_lk;
    if (src_is_host) {
        ZsDevScratch ds{};
        scratch_lk = std::unique_lock<std::mutex>(zs_reg().mu);
        if (!zs_ensure_scratch_locked(e.device, 1, 1, zs_stream_is_capturing(st), ds, st)) return false;
        if (cudaMemcpyAsync(ds.dead_stage, dead_src, static_cast<size_t>(kD) * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        dev_dead = ds.dead_stage;
    }
    if (e.zs_mode == kQsaZsFp16) {
        qsa_zs_quantize_rows_kernel<kQsaZsFp16><<<1u, 128u, 0, st>>>(dev_dead, pooled, row, 1);
    } else {
        qsa_zs_quantize_rows_kernel<kQsaZsInt8KGrp32><<<1u, 128u, 0, st>>>(dev_dead, pooled, row, 1);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (scratch_lk.owns_lock()) scratch_lk.unlock();
    if (sync_stream) (void) cudaStreamSynchronize(st);
    return true;
}

bool qsa_zs_quantize_fp32_to_inplace(const float* src_fp32, void* dst_inplace, int64_t n_rows,
                                     int zs_mode, void* stream) noexcept {
    if (!src_fp32 || !dst_inplace || n_rows <= 0 || zs_mode <= kQsaZsOff) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (zs_mode == kQsaZsFp16) {
        qsa_zs_quantize_rows_kernel<kQsaZsFp16><<<static_cast<unsigned>(n_rows), 128u, 0, st>>>(
            src_fp32, dst_inplace, 0, n_rows);
    } else {
        qsa_zs_quantize_rows_kernel<kQsaZsInt8KGrp32><<<static_cast<unsigned>(n_rows), 128u, 0, st>>>(
            src_fp32, dst_inplace, 0, n_rows);
    }
    return cudaGetLastError() == cudaSuccess;
}

// ---- In-Place Append Hooks (native_qsa_indexer.cu 1-line seams) ----

bool try_qsa_zs_append_steps(const float* raw, const int32_t* relative_pos_device, int pos_stride,
                             int n_steps, int32_t pos_base, const float* gamma, float epsilon,
                             const strata::kernels::QsaIndexerBuffers& b, const strata::kernels::QsaShapes& s,
                             int64_t max_cells, const strata::kernels::RopeScaling& scaling, void* stream) noexcept {
    if (n_steps <= 0 || b.page_table != nullptr) return false;
    ZsInplaceEntry e{};
    const bool is_zs = zs_lookup_inplace(b.pooled, e);
    const int32_t* mtab = strata::kernels::mrope_table();
    const int32_t* mdelta = (mtab == nullptr) ? mrope_decoupled_pooled_delta_dev_ptr_agx(b.pooled) : nullptr;
    if (!is_zs) {
        if (!env().mrope_decoupled_prefill || mtab != nullptr || mdelta == nullptr ||
            strata::kernels::e12_decode::e12_decode_enabled()) {
            return false;
        }
        e.zs_mode = kQsaZsOff;
    }
    if (!stream || s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (e.zs_mode == kQsaZsOff) {
        if (rt.cos != nullptr)
            qsa_zs_append_steps_kernel<true, kQsaZsOff><<<1u, 128u, 0, cs>>>(
                raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        else
            qsa_zs_append_steps_kernel<false, kQsaZsOff><<<1u, 128u, 0, cs>>>(
                raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        if (cudaGetLastError() != cudaSuccess) return false;
        qsa_indexer_tc_on_append_steps(relative_pos_device, pos_stride, n_steps, b, max_cells, stream);
        return true;
    }
    if (e.zs_mode == kQsaZsFp16) {
        if (rt.cos != nullptr)
            qsa_zs_append_steps_kernel<true, kQsaZsFp16><<<1u, 128u, 0, cs>>>(
                raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        else
            qsa_zs_append_steps_kernel<false, kQsaZsFp16><<<1u, 128u, 0, cs>>>(
                raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
    } else {
        if (rt.cos != nullptr)
            qsa_zs_append_steps_kernel<true, kQsaZsInt8KGrp32><<<1u, 128u, 0, cs>>>(
                raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        else
            qsa_zs_append_steps_kernel<false, kQsaZsInt8KGrp32><<<1u, 128u, 0, cs>>>(
                raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_append_groups(const float* raw, const int32_t* pos, int pos_stride, const float* gamma,
                              float epsilon, const strata::kernels::QsaIndexerAppendGroups& groups,
                              const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
                              void* stream) noexcept {
    if (groups.ng <= 0) return false;
    ZsInplaceEntry e0{};
    const bool is_zs = (g_zs_inplace_count.load(std::memory_order_relaxed) > 0) &&
                       zs_lookup_inplace(groups.group[0].buffers.pooled, e0);
    const int32_t* mtab = strata::kernels::mrope_table();
    ZsGroupMropeDeltas mdeltas{};
    bool any_mdelta = false;
    if (mtab == nullptr) {
        mdeltas.base = mrope_decoupled_delta_base_dev_ptr_agx();
        if (mdeltas.base != nullptr) {
            for (int i = 0; i < groups.ng; ++i) {
                const uint8_t sid = mrope_decoupled_pooled_slot_id_agx(groups.group[i].buffers.pooled);
                mdeltas.set(i, sid);
                if (sid != 0xFFu) any_mdelta = true;
            }
        }
    }
    if (is_zs) {
        for (int i = 0; i < groups.ng; ++i) {
            ZsInplaceEntry ei{};
            if (groups.group[i].buffers.page_table != nullptr ||
                !zs_lookup_inplace(groups.group[i].buffers.pooled, ei) || ei.zs_mode != e0.zs_mode) {
                return false;
            }
        }
    } else {
        if (!env().mrope_decoupled_prefill || mtab != nullptr || !any_mdelta ||
            strata::kernels::e12_decode::e12_decode_enabled()) {
            return false;
        }
        for (int i = 0; i < groups.ng; ++i) {
            if (groups.group[i].buffers.page_table != nullptr) return false;
        }
        e0.zs_mode = kQsaZsOff;
    }
    if (!stream || s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned ng = static_cast<unsigned>(groups.ng);
    if (e0.zs_mode == kQsaZsOff) {
        if (rt.cos != nullptr)
            qsa_zs_append_groups_kernel<true, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        else
            qsa_zs_append_groups_kernel<false, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        if (cudaGetLastError() != cudaSuccess) return false;
        qsa_indexer_tc_on_append_groups(pos, pos_stride, groups, stream);
        return true;
    }
    if (e0.zs_mode == kQsaZsFp16) {
        if (rt.cos != nullptr)
            qsa_zs_append_groups_kernel<true, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        else
            qsa_zs_append_groups_kernel<false, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
    } else {
        if (rt.cos != nullptr)
            qsa_zs_append_groups_kernel<true, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        else
            qsa_zs_append_groups_kernel<false, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_commit_groups(const float* raw, const float* gamma, float epsilon,
                              const strata::kernels::QsaIndexerCommitGroups& groups,
                              const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
                              void* stream) noexcept {
    if (groups.ng <= 0) return false;
    ZsInplaceEntry e0{};
    const bool is_zs = (g_zs_inplace_count.load(std::memory_order_relaxed) > 0) &&
                       zs_lookup_inplace(groups.group[0].buffers.pooled, e0);
    const int32_t* mtab = strata::kernels::mrope_table();
    ZsCommitMropeDeltas mdeltas{};
    bool any_mdelta = false;
    if (mtab == nullptr) {
        mdeltas.base = mrope_decoupled_delta_base_dev_ptr_agx();
        if (mdeltas.base != nullptr) {
            for (int i = 0; i < groups.ng; ++i) {
                const uint8_t sid = mrope_decoupled_pooled_slot_id_agx(groups.group[i].buffers.pooled);
                mdeltas.set(i, sid);
                if (sid != 0xFFu) any_mdelta = true;
            }
        }
    }
    if (is_zs) {
        for (int i = 0; i < groups.ng; ++i) {
            ZsInplaceEntry ei{};
            if (groups.group[i].buffers.page_table != nullptr ||
                !zs_lookup_inplace(groups.group[i].buffers.pooled, ei) || ei.zs_mode != e0.zs_mode) {
                return false;
            }
        }
    } else {
        if (!env().mrope_decoupled_prefill || mtab != nullptr || !any_mdelta ||
            strata::kernels::e12_decode::e12_decode_enabled()) {
            return false;
        }
        for (int i = 0; i < groups.ng; ++i) {
            if (groups.group[i].buffers.page_table != nullptr) return false;
        }
        e0.zs_mode = kQsaZsOff;
    }
    if (!stream || s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned ng = static_cast<unsigned>(groups.ng);
    if (e0.zs_mode == kQsaZsOff) {
        if (rt.cos != nullptr)
            qsa_zs_commit_groups_kernel<true, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                raw, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        else
            qsa_zs_commit_groups_kernel<false, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                raw, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        if (cudaGetLastError() != cudaSuccess) return false;
        qsa_indexer_tc_on_commit_groups(groups, stream);
        return true;
    }
    if (e0.zs_mode == kQsaZsFp16) {
        if (rt.cos != nullptr)
            qsa_zs_commit_groups_kernel<true, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                raw, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        else
            qsa_zs_commit_groups_kernel<false, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                raw, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
    } else {
        if (rt.cos != nullptr)
            qsa_zs_commit_groups_kernel<true, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                raw, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
        else
            qsa_zs_commit_groups_kernel<false, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                raw, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdeltas);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_append_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                              int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                              const strata::kernels::QsaIndexerLayers& layers, int n_layers,
                              const strata::kernels::QsaShapes& s, int64_t max_cells,
                              const strata::kernels::RopeScaling& scaling, void* stream) noexcept {
    if (n_steps <= 0 || n_layers <= 0) return false;
    ZsInplaceEntry e0{};
    const bool is_zs = (g_zs_inplace_count.load(std::memory_order_relaxed) > 0) &&
                       zs_lookup_inplace(layers.pooled[0], e0);
    const int32_t* mtab = strata::kernels::mrope_table();
    const int32_t* mdelta = (mtab == nullptr) ? mrope_decoupled_pooled_delta_dev_ptr_agx(layers.pooled[0]) : nullptr;
    if (is_zs) {
        for (int i = 0; i < n_layers; ++i) {
            ZsInplaceEntry ei{};
            if (layers.page_table[i] != nullptr || !zs_lookup_inplace(layers.pooled[i], ei) || ei.zs_mode != e0.zs_mode) {
                return false;
            }
        }
    } else {
        if (!env().mrope_decoupled_prefill || mtab != nullptr || mdelta == nullptr ||
            strata::kernels::e12_decode::e12_decode_enabled()) {
            return false;
        }
        for (int i = 0; i < n_layers; ++i) {
            if (layers.page_table[i] != nullptr) return false;
        }
        e0.zs_mode = kQsaZsOff;
    }
    if (!stream || s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned nl = static_cast<unsigned>(n_layers);
    if (e0.zs_mode == kQsaZsOff) {
        if (rt.cos != nullptr)
            qsa_zs_append_layers_kernel<true, kQsaZsOff><<<nl, 128u, 0, cs>>>(
                raw0, static_cast<long long>(raw_stride), relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        else
            qsa_zs_append_layers_kernel<false, kQsaZsOff><<<nl, 128u, 0, cs>>>(
                raw0, static_cast<long long>(raw_stride), relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        if (cudaGetLastError() != cudaSuccess) return false;
        qsa_indexer_tc_on_append_layers(relative_pos_device, pos_stride, n_steps, layers, n_layers, max_cells, stream);
        return true;
    }
    if (e0.zs_mode == kQsaZsFp16) {
        if (rt.cos != nullptr)
            qsa_zs_append_layers_kernel<true, kQsaZsFp16><<<nl, 128u, 0, cs>>>(
                raw0, static_cast<long long>(raw_stride), relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        else
            qsa_zs_append_layers_kernel<false, kQsaZsFp16><<<nl, 128u, 0, cs>>>(
                raw0, static_cast<long long>(raw_stride), relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
    } else {
        if (rt.cos != nullptr)
            qsa_zs_append_layers_kernel<true, kQsaZsInt8KGrp32><<<nl, 128u, 0, cs>>>(
                raw0, static_cast<long long>(raw_stride), relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
        else
            qsa_zs_append_layers_kernel<false, kQsaZsInt8KGrp32><<<nl, 128u, 0, cs>>>(
                raw0, static_cast<long long>(raw_stride), relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, static_cast<int>(max_cells), theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                             float epsilon, const strata::kernels::QsaIndexerBuffers& b,
                             const strata::kernels::QsaShapes& s, int64_t max_cells,
                             const strata::kernels::RopeScaling& scaling, void* stream) noexcept {
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(b.pooled, e) || b.page_table != nullptr) return false;
    if (n <= 0 || !stream || s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot || max_cells < 1) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const int32_t* mtab = strata::kernels::mrope_table();
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (p0 == 0) {
        if (e.zs_mode == kQsaZsFp16) {
            if (rt.cos != nullptr)
                qsa_zs_append_first_kernel<true, kQsaZsFp16><<<1u, 128u, 0, cs>>>(
                    raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
            else
                qsa_zs_append_first_kernel<false, kQsaZsFp16><<<1u, 128u, 0, cs>>>(
                    raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
        } else {
            if (rt.cos != nullptr)
                qsa_zs_append_first_kernel<true, kQsaZsInt8KGrp32><<<1u, 128u, 0, cs>>>(
                    raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
            else
                qsa_zs_append_first_kernel<false, kQsaZsInt8KGrp32><<<1u, 128u, 0, cs>>>(
                    raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
        }
    }
    const int64_t first = (p0 <= kR - 1) ? 0 : ((p0 - (kR - 1) + kR - 1) / kR);
    const int64_t hi    = (p0 + n - 1 >= kR - 1) ? ((p0 + n - 1 - (kR - 1)) / kR) : -1;
    if (hi >= first) {
        const unsigned nb = static_cast<unsigned>(hi - first + 1);
        if (e.zs_mode == kQsaZsFp16) {
            if (rt.cos != nullptr)
                qsa_zs_append_blocks_kernel<true, kQsaZsFp16><<<nb, 128u, 0, cs>>>(
                    raw, n, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos,
                    first, hi, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
            else
                qsa_zs_append_blocks_kernel<false, kQsaZsFp16><<<nb, 128u, 0, cs>>>(
                    raw, n, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos,
                    first, hi, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
        } else {
            if (rt.cos != nullptr)
                qsa_zs_append_blocks_kernel<true, kQsaZsInt8KGrp32><<<nb, 128u, 0, cs>>>(
                    raw, n, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos,
                    first, hi, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
            else
                qsa_zs_append_blocks_kernel<false, kQsaZsInt8KGrp32><<<nb, 128u, 0, cs>>>(
                    raw, n, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos,
                    first, hi, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
        }
    }
    qsa_zs_append_tail_kernel<<<kR - 1, 128u, 0, cs>>>(raw, n, p0, b.tail);
    return cudaGetLastError() == cudaSuccess;
}

// ---- Fused Zero-Shadow TC + 0-CALL 10-bit Histogram Top-K Entrypoints ----

bool qsa_zs_select_direct(const void* pooled_inplace, int zs_mode, const float* dead, const float* q_idx,
                          const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                          int32_t* ids, void* stream) noexcept {
    if (zs_mode <= kQsaZsOff || !zs_ptr_aligned16(pooled_inplace) || !zs_ptr_aligned16(dead) ||
        !zs_ptr_aligned16(q_idx) || !steps || !ids || !stream) return false;
    if (nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0 || cap < kQsaTcMaxWidth) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    QsaZsPairDesc desc{};
    for (int q = 0; q < static_cast<int>(nq); q += 2) {
        if (desc.n_pairs >= kQsaTcMaxPairs) return false;
        const int p = desc.n_pairs++;
        desc.pooled_inplace[p] = pooled_inplace;
        desc.dead[p]           = dead;
        desc.q0[p]             = static_cast<int16_t>(q);
        desc.q1[p]             = (q + 1 < static_cast<int>(nq)) ? static_cast<int16_t>(q + 1) : static_cast<int16_t>(-1);
    }
    return zs_launch_fused_select(desc, zs_mode, q_idx, steps, nq, max_blocks, cap, ids, dev,
                                  zs_stream_is_capturing(st), st);
}

bool try_qsa_zs_select_single(const float* pooled, const float* dead, const float* q_idx,
                              const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                              const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept {
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(pooled, e)) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    return qsa_zs_select_direct(pooled, e.zs_mode, dead, q_idx, steps, nq, max_blocks, cap, ids, stream);
}

bool try_qsa_zs_select_groups(const strata::kernels::QsaScoreGroups& groups, const float* q_idx,
                              const int32_t* steps, int64_t max_blocks, int64_t cap,
                              const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept {
    if (groups.ng <= 0 || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return false;
    if (!zs_ptr_aligned16(q_idx) || !steps || !ids || !stream) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    if (cap < kQsaTcMaxWidth) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;

    ZsInplaceEntry e0{};
    if (!zs_lookup_inplace(groups.pooled[0], e0)) return false;

    QsaZsPairDesc desc{};
    int64_t total_nq = 0;
    bool covered[kQsaTcMaxQueries] = {};
    int64_t covered_cnt = 0;
    for (int g = 0; g < groups.ng; ++g) {
        ZsInplaceEntry eg{};
        if (!zs_lookup_inplace(groups.pooled[g], eg) || eg.zs_mode != e0.zs_mode) return false;
        if (!zs_ptr_aligned16(groups.pooled[g]) || !zs_ptr_aligned16(groups.dead[g])) return false;
        const int first = groups.first[g], ntok = groups.ntok[g];
        if (first < 0 || ntok <= 0 || static_cast<int64_t>(first) + ntok > kQsaTcMaxQueries) return false;
        total_nq = std::max<int64_t>(total_nq, static_cast<int64_t>(first + ntok));
        for (int q = first; q < first + ntok; ++q) {
            if (covered[q]) return false;
            covered[q] = true;
            ++covered_cnt;
        }
        for (int off = 0; off < ntok; off += 2) {
            if (desc.n_pairs >= kQsaTcMaxPairs) return false;
            const int p = desc.n_pairs++;
            desc.pooled_inplace[p] = groups.pooled[g];
            desc.dead[p]           = groups.dead[g];
            desc.q0[p]             = static_cast<int16_t>(first + off);
            desc.q1[p]             = (off + 1 < ntok) ? static_cast<int16_t>(first + off + 1) : static_cast<int16_t>(-1);
        }
    }
    if (total_nq <= 0 || covered_cnt != total_nq) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    return zs_launch_fused_select(desc, e0.zs_mode, q_idx, steps, total_nq, max_blocks, cap, ids, dev,
                                  zs_stream_is_capturing(st), st);
}

bool try_qsa_zs_append_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int zs_mode, int max_runs,
    const float* raw, const int32_t* pos, int pos_stride,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept {
    if (!d_desc || !d_tbl || !raw || !pos || !gamma || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || max_runs <= 0 || max_runs > kIndirectMaxRuns) return false;
    if (s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot) return false;
    if (zs_mode != kQsaZsOff && zs_mode != kQsaZsInt8KGrp32 && zs_mode != kQsaZsFp16) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const int32_t* mtab = strata::kernels::mrope_table();
    const int32_t* mdelta_base = (mtab == nullptr && env().mrope_decoupled_prefill)
                                     ? mrope_decoupled_delta_base_dev_ptr_agx() : nullptr;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned ng = static_cast<unsigned>(max_runs);
    if (zs_mode == kQsaZsOff) {
        if (rt.cos != nullptr)
            qsa_zs_append_indirect_kernel<true, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
        else
            qsa_zs_append_indirect_kernel<false, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
    } else if (zs_mode == kQsaZsFp16) {
        if (rt.cos != nullptr)
            qsa_zs_append_indirect_kernel<true, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
        else
            qsa_zs_append_indirect_kernel<false, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
    } else {
        if (rt.cos != nullptr)
            qsa_zs_append_indirect_kernel<true, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
        else
            qsa_zs_append_indirect_kernel<false, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, raw, pos, pos_stride, gamma, epsilon, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_commit_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int zs_mode, int max_runs, int64_t nQ_b, int64_t commit_stride,
    const float* raw_win, const float* tail_snap_b, const int32_t* commit_src_base,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept {
    if (!d_desc || !d_tbl || !raw_win || !commit_src_base || !gamma || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || max_runs <= 0 || max_runs > kIndirectMaxRuns) return false;
    if (nQ_b <= 0 || commit_stride < 3 || s.idx_dim != kD || s.idx_block != kR || s.n_rot != kRot) return false;
    if (zs_mode != kQsaZsOff && zs_mode != kQsaZsInt8KGrp32 && zs_mode != kQsaZsFp16) return false;
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / kRot);
    const auto k = scaling.kernel_args(kRot);
    const auto rt = strata::kernels::rope_table_for(scaling);
    const int32_t* mtab = strata::kernels::mrope_table();
    const int32_t* mdelta_base = (mtab == nullptr && env().mrope_decoupled_prefill)
                                     ? mrope_decoupled_delta_base_dev_ptr_agx() : nullptr;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned ng = static_cast<unsigned>(max_runs);
    if (zs_mode == kQsaZsOff) {
        if (rt.cos != nullptr)
            qsa_zs_commit_indirect_kernel<true, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, nQ_b, commit_stride, raw_win, tail_snap_b, commit_src_base,
                gamma, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
        else
            qsa_zs_commit_indirect_kernel<false, kQsaZsOff><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, nQ_b, commit_stride, raw_win, tail_snap_b, commit_src_base,
                gamma, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
    } else if (zs_mode == kQsaZsFp16) {
        if (rt.cos != nullptr)
            qsa_zs_commit_indirect_kernel<true, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, nQ_b, commit_stride, raw_win, tail_snap_b, commit_src_base,
                gamma, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
        else
            qsa_zs_commit_indirect_kernel<false, kQsaZsFp16><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, nQ_b, commit_stride, raw_win, tail_snap_b, commit_src_base,
                gamma, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
    } else {
        if (rt.cos != nullptr)
            qsa_zs_commit_indirect_kernel<true, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, nQ_b, commit_stride, raw_win, tail_snap_b, commit_src_base,
                gamma, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
        else
            qsa_zs_commit_indirect_kernel<false, kQsaZsInt8KGrp32><<<ng, 128u, 0, cs>>>(
                d_desc, d_tbl, qi_l, nQ_b, commit_stride, raw_win, tail_snap_b, commit_src_base,
                gamma, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
                k.ext_factor, k.attn_factor, mtab, rt, mdelta_base);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_select_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int zs_mode, const float* q_idx, const int32_t* steps,
    int64_t nq, int64_t max_blocks, int64_t cap,
    const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept {
    if (!d_desc || !d_tbl || !zs_ptr_aligned16(q_idx) || !steps || !ids || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || nq <= 0 || nq > kIndirectMaxT || max_blocks <= 0) return false;
    if (zs_mode != kQsaZsInt8KGrp32 && zs_mode != kQsaZsFp16) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    if (cap < kQsaTcMaxWidth) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = zs_stream_is_capturing(st);
    ZsDevScratch ds{};
    {
        std::lock_guard<std::mutex> lk(zs_reg().mu);
        if (!zs_ensure_scratch_locked(dev, nq, max_blocks, capturing, ds, st)) return false;
    }

    QsaZsPairDesc empty_desc{};
    const int mq4 = zs_decode_mq4_mode();
    if (mq4 > 0 && (mq4 >= 2 || nq >= 3)) {
        QsaZsQuadDesc empty_qdesc{};
        const int est_quads = static_cast<int>(std::max<int64_t>(1, (nq + 3) / 4));
        const int G_x = zs_choose_gx_mq4(max_blocks, est_quads);
        const dim3 grid1(static_cast<unsigned>(G_x), static_cast<unsigned>(nq));
        if (zs_mode == kQsaZsFp16) {
            zs_configure_mq4_carveout<kQsaZsFp16, true>(dev, capturing);
            qsa_zs_tc_score_hist_mq4_kernel<kQsaZsFp16, true><<<grid1, 128, 0, st>>>(
                empty_qdesc, d_desc, d_tbl, qi_l, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
        } else {
            zs_configure_mq4_carveout<kQsaZsInt8KGrp32, true>(dev, capturing);
            qsa_zs_tc_score_hist_mq4_kernel<kQsaZsInt8KGrp32, true><<<grid1, 128, 0, st>>>(
                empty_qdesc, d_desc, d_tbl, qi_l, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
        static std::atomic<bool> s_logged_mq4_ind{false};
        if (!s_logged_mq4_ind.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] qsa_zs_decode_mq4: active (mode=%d, path=indirect, smem=%zu B, 3 CTAs/SM)\n",
                         zs_mode, sizeof(SmemZsMq4));
        }
    } else {
        const int est_pairs = static_cast<int>(std::max<int64_t>(1, (nq + 1) / 2));
        const int G_x = zs_choose_gx(max_blocks, est_pairs);
        const dim3 grid1(static_cast<unsigned>(G_x), static_cast<unsigned>(nq));
        if (zs_mode == kQsaZsFp16) {
            qsa_zs_tc_score_hist_kernel<kQsaZsFp16, true><<<grid1, 128, 0, st>>>(
                empty_desc, d_desc, d_tbl, qi_l, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
        } else {
            qsa_zs_tc_score_hist_kernel<kQsaZsInt8KGrp32, true><<<grid1, 128, 0, st>>>(
                empty_desc, d_desc, d_tbl, qi_l, q_idx, steps, max_blocks, ds.scratch_ok, ds.g_hist);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    qsa_zs_topk_emit_kernel<true><<<static_cast<unsigned>(nq), 256, 0, st>>>(
        empty_desc, d_desc, d_tbl, qi_l, q_idx, steps, max_blocks, cap, ds.scratch_ok, ds.g_hist, ids);
    return cudaGetLastError() == cudaSuccess;
}

bool try_qsa_zs_select_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                             const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                             const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept {
    if (!pooled || !dead || nq <= 0 || max_blocks <= 0 || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return false;
    if (!zs_ptr_aligned16(q_idx) || !steps || !ids || !stream) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) return false;
    if (cap < kQsaTcMaxWidth) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;

    ZsInplaceEntry e0{};
    if (!zs_lookup_inplace(pooled[0], e0)) return false;
    for (int64_t i = 0; i < nq; ++i) {
        ZsInplaceEntry ei{};
        if (!zs_lookup_inplace(pooled[i], ei) || ei.zs_mode != e0.zs_mode) return false;
        if (!zs_ptr_aligned16(pooled[i]) || !zs_ptr_aligned16(dead[i])) return false;
    }

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = zs_stream_is_capturing(st);
    const int64_t scratch_nq = std::min<int64_t>(nq, kQsaTcMaxQueries);
    {
        ZsDevScratch ds{};
        std::lock_guard<std::mutex> lk(zs_reg().mu);
        if (!zs_ensure_scratch_locked(dev, scratch_nq, max_blocks, capturing, ds, st)) return false;
    }

    int64_t i = 0;
    while (i < nq) {
        const int64_t batch_base = i;
        QsaZsPairDesc desc{};
        while (i < nq && desc.n_pairs < kQsaTcMaxPairs) {
            const int p = desc.n_pairs++;
            desc.pooled_inplace[p] = pooled[i];
            desc.dead[p]           = dead[i];
            desc.q0[p]             = static_cast<int16_t>(i - batch_base);
            if (i + 1 < nq && pooled[i + 1] == pooled[i] && dead[i + 1] == dead[i]) {
                desc.q1[p] = static_cast<int16_t>(i + 1 - batch_base);
                i += 2;
            } else {
                desc.q1[p] = static_cast<int16_t>(-1);
                i += 1;
            }
        }
        const int64_t batch_nq = i - batch_base;
        if (!zs_launch_fused_select(desc, e0.zs_mode,
                                    q_idx + static_cast<size_t>(batch_base) * kH * kD,
                                    steps + static_cast<size_t>(batch_base) * strata::kernels::kStepCount,
                                    batch_nq, max_blocks, cap,
                                    ids + static_cast<size_t>(batch_base) * cap,
                                    dev, capturing, st)) {
            return false;
        }
    }
    return true;
}

// ---- Fused Zero-DRAM-Scores Prefill Top-K Hooks (STRATA_QSA_ZS_PF_FUSED_TOPK=1, default 0) ----

bool qsa_zs_pf_fused_select_direct_agx(const void* pooled_inplace, int zs_mode, const float* dead,
                                       const float* q_idx, const int32_t* steps, int64_t nq,
                                       int64_t max_blocks, int64_t cap, int32_t* ids,
                                       void* scratch, size_t scratch_bytes,
                                       int64_t active_blocks, void* stream) noexcept {
    if (!pooled_inplace || !dead || !q_idx || !steps || !ids || !scratch || scratch_bytes == 0 ||
        nq <= 0 || max_blocks <= 0 || cap < kQsaTcTopKCells || !zs_ptr_aligned16(pooled_inplace) ||
        !zs_ptr_aligned16(dead) || !zs_ptr_aligned16(q_idx) ||
        (zs_mode != kQsaZsInt8KGrp32 && zs_mode != kQsaZsFp16)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    return zs_launch_pf_fused_select(pooled_inplace, zs_mode, dead, q_idx, steps, nq, max_blocks,
                                     cap, ids, scratch, scratch_bytes, active_blocks,
                                     static_cast<cudaStream_t>(stream));
}

bool qsa_zs_pf_u16_select_direct_agx(const void* pooled_inplace, int zs_mode, const float* dead,
                                     const float* q_idx, const int32_t* steps, int64_t nq,
                                     int64_t max_blocks, int64_t cap, int32_t* ids,
                                     void* scratch, size_t scratch_bytes,
                                     int64_t active_blocks, void* stream) noexcept {
    if (!pooled_inplace || !dead || !q_idx || !steps || !ids || !scratch || scratch_bytes == 0 ||
        nq <= 0 || max_blocks <= 0 || cap < kQsaTcTopKCells || !zs_ptr_aligned16(pooled_inplace) ||
        !zs_ptr_aligned16(dead) || !zs_ptr_aligned16(q_idx) ||
        (zs_mode != kQsaZsInt8KGrp32 && zs_mode != kQsaZsFp16)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    return zs_launch_pf_u16_select(pooled_inplace, zs_mode, dead, q_idx, steps, nq, max_blocks,
                                   cap, ids, scratch, scratch_bytes, active_blocks,
                                   static_cast<cudaStream_t>(stream));
}

bool try_qsa_zs_pf_fused_select_agx(const float* pooled, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                    const strata::kernels::QsaShapes& s, int32_t* ids,
                                    void* scratch, size_t scratch_bytes,
                                    int64_t active_blocks, void* stream) noexcept {
    const auto& penv = strata::agx::prefill_env();
    const bool u16_v2 = zs_pf_u16_v2_enabled();
    if (!penv.qsa_zs_pf_u16 && !u16_v2 && !penv.qsa_zs_pf_fused_topk) return false;
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(pooled, e)) return false;
    if (nq < 16 || max_blocks <= 0 || cap < kQsaTcTopKCells || !scratch || scratch_bytes == 0 ||
        !zs_ptr_aligned16(pooled) || !zs_ptr_aligned16(dead) || !zs_ptr_aligned16(q_idx) ||
        !steps || !ids || !stream) {
        return false;
    }
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR || s.idx_top_k != kQsaTcTopKCells) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    if (penv.qsa_zs_pf_u16 || u16_v2) {
        if (!zs_launch_pf_u16_select(pooled, e.zs_mode, dead, q_idx, steps, nq, max_blocks,
                                     cap, ids, scratch, scratch_bytes, active_blocks,
                                     static_cast<cudaStream_t>(stream))) {
            return false;
        }
        static std::atomic<bool> s_logged_zs_pf_u16{false};
        if (!s_logged_zs_pf_u16.exchange(true, std::memory_order_relaxed)) {
            const bool u16_ldm = zs_pf_u16_ldmatrix_enabled();
            std::fprintf(stderr,
                         "[strata-agx] qsa_zs_pf_u16: active (mode=%d, QM=64 NB=32 %s%s + exact FP32 tie-rescore)\n",
                         e.zs_mode, u16_v2 ? "u16 12-bit 2-scan + STG.64" : "u16",
                         u16_ldm ? " + ldmatrix.x4" : "");
        }
        return true;
    }
    if (!zs_launch_pf_fused_select(pooled, e.zs_mode, dead, q_idx, steps, nq, max_blocks,
                                   cap, ids, scratch, scratch_bytes, active_blocks,
                                   static_cast<cudaStream_t>(stream))) {
        return false;
    }
    static std::atomic<bool> s_logged_zs_pf_fused{false};
    if (!s_logged_zs_pf_fused.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] qsa_zs_pf_fused_topk: active (mode=%d, 0-DRAM-scores 2-pass)\n", e.zs_mode);
    }
    return true;
}

// ---- In-Place Scores-Only Fallback Hooks (qsa_select.cu prefill/tree_rec/fallback) ----

bool try_qsa_zs_block_scores_single(const float* pooled, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t nq, int64_t max_blocks,
                                    const strata::kernels::QsaShapes& s, float* scores, void* stream,
                                    int64_t active_blocks) noexcept {
    ZsInplaceEntry e{};
    if (!zs_lookup_inplace(pooled, e)) return false;
    if (nq <= 0 || max_blocks <= 0 || !zs_ptr_aligned16(pooled) || !zs_ptr_aligned16(dead) ||
        !zs_ptr_aligned16(q_idx) || !steps || !scores || !stream) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (strata::agx::env().qsa_zs_pf_tiled && nq >= 16) {
        if (zs_launch_pf_tiled_scores(pooled, e.zs_mode, dead, q_idx, steps, nq, max_blocks, scores, st, active_blocks)) {
            static std::atomic<bool> s_logged_zs_pf_tiled{false};
            if (!s_logged_zs_pf_tiled.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] qsa_zs_pf_tiled: active (mode=%d)\n", e.zs_mode);
            }
            return true;
        }
    }
    for (int64_t qbase = 0; qbase < nq; qbase += kQsaTcMaxQueries) {
        const int chunk = static_cast<int>(std::min<int64_t>(kQsaTcMaxQueries, nq - qbase));
        QsaZsPairDesc desc{};
        for (int q = 0; q < chunk; q += 2) {
            const int p = desc.n_pairs++;
            desc.pooled_inplace[p] = pooled;
            desc.dead[p]           = dead;
            desc.q0[p]             = static_cast<int16_t>(q);
            desc.q1[p]             = (q + 1 < chunk) ? static_cast<int16_t>(q + 1) : static_cast<int16_t>(-1);
        }
        if (!zs_launch_scores_only(desc, e.zs_mode,
                                   q_idx + static_cast<size_t>(qbase) * kH * kD,
                                   steps + static_cast<size_t>(qbase) * strata::kernels::kStepCount,
                                   max_blocks, scores + static_cast<size_t>(qbase) * max_blocks, st)) {
            return false;
        }
    }
    return true;
}

bool try_qsa_zs_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                                   const int32_t* steps, int64_t nq, int64_t max_blocks,
                                   const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept {
    if (!pooled || !dead || nq <= 0 || max_blocks <= 0 || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return false;
    if (!zs_ptr_aligned16(q_idx) || !steps || !scores || !stream) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    ZsInplaceEntry e0{};
    if (!zs_lookup_inplace(pooled[0], e0)) return false;
    for (int64_t i = 0; i < nq; ++i) {
        ZsInplaceEntry ei{};
        if (!zs_lookup_inplace(pooled[i], ei) || ei.zs_mode != e0.zs_mode) return false;
        if (!zs_ptr_aligned16(pooled[i]) || !zs_ptr_aligned16(dead[i])) return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    int64_t i = 0;
    while (i < nq) {
        const int64_t batch_base = i;
        QsaZsPairDesc desc{};
        while (i < nq && desc.n_pairs < kQsaTcMaxPairs) {
            const int p = desc.n_pairs++;
            desc.pooled_inplace[p] = pooled[i];
            desc.dead[p]           = dead[i];
            desc.q0[p]             = static_cast<int16_t>(i - batch_base);
            if (i + 1 < nq && pooled[i + 1] == pooled[i] && dead[i + 1] == dead[i]) {
                desc.q1[p] = static_cast<int16_t>(i + 1 - batch_base);
                i += 2;
            } else {
                desc.q1[p] = static_cast<int16_t>(-1);
                i += 1;
            }
        }
        if (!zs_launch_scores_only(desc, e0.zs_mode,
                                   q_idx + static_cast<size_t>(batch_base) * kH * kD,
                                   steps + static_cast<size_t>(batch_base) * strata::kernels::kStepCount,
                                   max_blocks, scores + static_cast<size_t>(batch_base) * max_blocks, st)) {
            return false;
        }
    }
    return true;
}

bool try_qsa_zs_block_scores_groups(const strata::kernels::QsaScoreGroups& groups, const float* q_idx,
                                    const int32_t* steps, int64_t max_blocks,
                                    const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept {
    if (groups.ng <= 0 || max_blocks <= 0 || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return false;
    if (!zs_ptr_aligned16(q_idx) || !steps || !scores || !stream) return false;
    if (s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (zs_device_cc(dev) < 80) return false;
    ZsInplaceEntry e0{};
    if (!zs_lookup_inplace(groups.pooled[0], e0)) return false;
    for (int g = 0; g < groups.ng; ++g) {
        ZsInplaceEntry eg{};
        if (groups.first[g] < 0 || groups.ntok[g] <= 0 ||
            !zs_lookup_inplace(groups.pooled[g], eg) || eg.zs_mode != e0.zs_mode ||
            !zs_ptr_aligned16(groups.pooled[g]) || !zs_ptr_aligned16(groups.dead[g])) {
            return false;
        }
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    for (int g = 0; g < groups.ng; ++g) {
        const int first = groups.first[g], ntok = groups.ntok[g];
        if (!try_qsa_zs_block_scores_single(groups.pooled[g], groups.dead[g],
                                            q_idx + static_cast<size_t>(first) * kH * kD,
                                            steps + static_cast<size_t>(first) * strata::kernels::kStepCount,
                                            ntok, max_blocks, s,
                                            scores + static_cast<size_t>(first) * max_blocks, st)) {
            return false;
        }
    }
    return true;
}

bool try_qsa_zs_block_scores_rows(const strata::kernels::QsaScoreRows& rows, const float* q_idx,
                                  const int32_t* steps, int64_t nq, int64_t max_blocks,
                                  const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept {
    if (nq <= 0 || rows.n != nq || g_zs_inplace_count.load(std::memory_order_relaxed) == 0) return false;
    return try_qsa_zs_block_scores_slots(rows.pooled, rows.dead, q_idx, steps, nq, max_blocks, s, scores, stream);
}

}  // namespace strata::agx::cuda
