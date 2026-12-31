// src/agx/cuda/gemm_fp8_e4m3_agx.cu - KL-Clean Grouped INT8 Tensor Core Dense GEMM (W8I8_KGRP=32/128,
// native Q8_0 zero-loss unpack, persistent dense weight cache, writer-stamped X_i8 reuse,
// SHEXP_IMMA / HC_IMMA) + Ada sm_89 FP8 E4M3 DM16 GEMM Sidecar.
//
// Prevents coarse per-row W8A8 long-context needle recall loss on sm_86 and improves sm_86
// prefill throughput when VRAM headroom permits:
//   - Direct zero-loss unpack of native Q8_0 weights (K_GRP=32) with opt-in persistent VRAM cache
//     (`STRATA_PF_W8I8_KGRP_CACHE_MIB`, default 0; safety floor `STRATA_PF_W8I8_KGRP_RESERVE_MIB`,
//     default 1024 MiB) + LoRA/vision weight-epoch in-place re-unpack invalidation.
//   - Writer-stamped X_i8 activation reuse across projections sharing the same HC activation (`x_epoch != 0`).
//   - Full-rate mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 with kMagicI exact FP32 conversion,
//     cp.async L2::128B weight prefetch, float2 STG.64 epilogue, and tuned sm_86 64x64 3-CTA/SM tile
//     for N <= 512. 0 B ptxas local-memory register spills.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int kTypeQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
constexpr int kMaxDevs = 32;
constexpr int kMagicI = 0x4B400000;     // IEEE-754 bits of 1.5 * 2^23 (12582912.0f)
constexpr float kMagicF = 12582912.0f;  // Exact for |d| <= 32 * 128 * 128 = 524,288 < 2^22
constexpr int kL2AdaptiveMaxBytes = 16 << 20;  // Gate dynamic group_n strictly on <= 16 MiB L2 GPUs

inline size_t align256(size_t v) noexcept {
    return (v + 255u) & ~size_t(255u);
}

// Opt-in dynamic l2CacheSize-adaptive W8I8 K_GRP=32 swizzle (`STRATA_PREFILL_KGRP32_L2_ADAPTIVE`,
// default 0; 1 = 0.35*L2 cap, 2 = 0.20*L2 cap, 3 = 0.67*L2 cap) and unbundled coalesced s_sc[8][33]
// quantizer (`STRATA_PREFILL_KGRP32_COALESCED_QUANT`, default 0); 0-ULP, 0 extra VRAM.
int parse_env_int_flag(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return 0;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 0);
    if (end != v) return (n > 0) ? static_cast<int>(n) : 0;
    return 1;
}

int pf_kgrp32_l2_adaptive_mode() noexcept {
    static const int mode = parse_env_int_flag("STRATA_PREFILL_KGRP32_L2_ADAPTIVE");
    return mode;
}

bool pf_kgrp32_l2_adaptive_enabled() noexcept {
    return pf_kgrp32_l2_adaptive_mode() > 0;
}

bool pf_kgrp32_coalesced_quant_enabled() noexcept {
    static const bool enabled = (parse_env_int_flag("STRATA_PREFILL_KGRP32_COALESCED_QUANT") > 0);
    return enabled;
}

int cached_device_cc(int dev) noexcept;

int cached_device_l2_bytes(int dev) noexcept {
    static std::atomic<int> l2_by_dev[kMaxDevs]{};
    if (dev < 0 || dev >= kMaxDevs) return 0;
    int l2 = l2_by_dev[dev].load(std::memory_order_acquire);
    if (l2 == 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrL2CacheSize, dev) == cudaSuccess && val > 0) {
            l2 = val;
        } else {
            l2 = -1;
            (void) cudaGetLastError();
        }
        l2_by_dev[dev].store(l2, std::memory_order_release);
    }
    return (l2 > 0) ? l2 : 0;
}

// Compute N-group width from live L2 capacity:
//   mode 1 (default): 0.35 * L2 (~2.1 MiB on 6 MiB L2 -> group_n=8 on K=2048, 4 on K=4096, 2 on K=8192)
//   mode 2:           0.20 * L2 (~1.2 MiB on 6 MiB L2 -> group_n=4 on K=2048, 2 on K=4096)
//   mode >= 3:        0.67 * L2 (~4.0 MiB on 6 MiB L2 -> group_n=16 on K=2048, 8 on K=4096)
// Clamped to pow2 in [2, 16]. Strictly returns 0 when L2 > 16 MiB (large-L2 GPUs stay on stock
// kGroupM=8) or when group_n == 16 on cc == 86 (fall through to stock constexpr kGroupN=16).
int compute_kgrp32_l2_group_n(int dev, int bn, int64_t K) noexcept {
    const int mode = pf_kgrp32_l2_adaptive_mode();
    if (mode <= 0) return 0;
    const int l2_bytes = cached_device_l2_bytes(dev);
    if (l2_bytes <= 0 || l2_bytes > kL2AdaptiveMaxBytes) return 0;
    if (bn <= 0 || K <= 0) return 0;
    const double l2_frac = (mode == 1) ? 0.35 : ((mode == 2) ? 0.20 : 0.67);
    const double raw = (l2_frac * static_cast<double>(l2_bytes)) /
                       (static_cast<double>(bn) * static_cast<double>(K));
    const int raw_i = (raw > 0.0) ? static_cast<int>(raw) : 0;
    int p = 1;
    while ((p << 1) <= raw_i && p < 16) p <<= 1;
    const int group_n = std::max(2, std::min(16, p));
    if (group_n == 16 && cached_device_cc(dev) == 86) return 0;
    return group_n;
}

void note_kgrp32_l2_adaptive_hit(int dev, int group_n, bool from_gemm) noexcept {
    static std::atomic<uint64_t> gemm_hits{0};
    static std::atomic<uint64_t> quant_hits{0};
    if (from_gemm) {
        if (gemm_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
            const int l2_bytes = cached_device_l2_bytes(dev);
            std::fprintf(stderr,
                         "[strata-agx] prefill: kgrp32_l2_adaptive active=1 "
                         "(dev=%d, mode=%d, l2_mib=%.1f, group_n=%d, kernel=dense_gemm_w8i8_kgrp32_l2groupn_kernel, 0-ULP)\n",
                         dev, pf_kgrp32_l2_adaptive_mode(),
                         static_cast<double>(l2_bytes) / (1024.0 * 1024.0), group_n);
        }
    } else {
        if (quant_hits.fetch_add(1, std::memory_order_relaxed) == 0) {
            const int l2_bytes = (dev >= 0) ? cached_device_l2_bytes(dev) : 0;
            std::fprintf(stderr,
                         "[strata-agx] prefill: kgrp32_coalesced_quant active=1 "
                         "(dev=%d, l2_mib=%.1f, kernel=quant_f16_to_i8_kgrp32_coalesced_scale_kernel, 0-ULP)\n",
                         dev, static_cast<double>(l2_bytes) / (1024.0 * 1024.0));
        }
    }
}

__device__ __forceinline__ float dotf_magic(int d) {
    return __int_as_float(d) - kMagicF;
}

__device__ __forceinline__ uint2 pack8_half_to_i8(uint4 v_vec, float inv) {
    const half2* h2 = reinterpret_cast<const half2*>(&v_vec);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f = __half22float2(h2[j]);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.x * inv))))));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.y * inv))))));
        w0 |= (b0 << (16 * j)) | (b1 << (16 * j + 8));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f = __half22float2(h2[2 + j]);
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.x * inv))))));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.y * inv))))));
        w1 |= (b0 << (16 * j)) | (b1 << (16 * j + 8));
    }
    return make_uint2(w0, w1);
}

// Per-K_GRP=32 symmetric INT8 quantizer for FP16 rows (4 lanes per 32-elem group, 0 SMEM, 0 B ptxas reg-spills).
__global__ void __launch_bounds__(256)
f16_per_kgrp32_quantize_i8_kernel(const half* __restrict__ src, int8_t* __restrict__ dst,
                                  float* __restrict__ d_scale, int64_t R, int64_t K, int64_t ld) {
    const int64_t n_grp = K >> 5;
    const int64_t total_grps = R * n_grp;
    const int64_t grp_id = (static_cast<int64_t>(blockIdx.x) << 6) + static_cast<int64_t>(threadIdx.x >> 2);
    const int sub = threadIdx.x & 3;
    const bool active = grp_id < total_grps;

    int64_t r = 0, g = 0;
    const half* grp_in = nullptr;
    int8_t* grp_out = nullptr;
    bool can_vec = false;
    uint4 v_vec{};
    float f_sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;

    if (active) {
        r = grp_id / n_grp;
        g = grp_id - r * n_grp;
        grp_in = src + r * ld + (g << 5);
        grp_out = dst + r * K + (g << 5);
        can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u);
        if (can_vec) {
            v_vec = reinterpret_cast<const uint4*>(grp_in)[sub];
            const half2* h2 = reinterpret_cast<const half2*>(&v_vec);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        } else {
            const int base = sub << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                f_sc[j] = __half2float(grp_in[base + j]);
                local_max = fmaxf(local_max, fabsf(f_sc[j]));
            }
        }
    }

    float gmax = local_max;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));

    if (!active) return;
    const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (sub == 0) d_scale[g * R + r] = gmax * (1.0f / 127.0f);
    if (can_vec) {
        reinterpret_cast<uint2*>(grp_out)[sub] = pack8_half_to_i8(v_vec, inv);
    } else {
        const int base = sub << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            grp_out[base + j] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f_sc[j] * inv))));
        }
    }
}

// Per-K_GRP=32 symmetric INT8 quantizer with transposed SMEM scale staging (0-ULP vs stock):
// 1D-flattened 32x8 (row x group) tiles, 4 lanes/group for unit-stride LDG.128/STG.64 on src/dst,
// staged through bank-conflict-free s_sc[8][33] (1,056 B SMEM) and drained with coalesced
// stride-1 STG.32 to d_scale[g * R + r] (eliminates 8x sector / 32x cacheline write amplification).
__global__ void __launch_bounds__(256)
quant_f16_to_i8_kgrp32_coalesced_scale_kernel(const half* __restrict__ src, int8_t* __restrict__ dst,
                                              float* __restrict__ d_scale, int64_t R, int64_t K, int64_t ld) {
    const int64_t n_grp = K >> 5;
    if (R <= 0 || n_grp <= 0) return;

    __shared__ float s_sc[8][33];

    const int64_t grid_g = (n_grp + 7) >> 3;
    const int64_t tile_id = static_cast<int64_t>(blockIdx.x);
    const int64_t tile_r = tile_id / grid_g;
    const int64_t tile_g = tile_id - tile_r * grid_g;
    const int64_t r0 = tile_r << 5;
    const int64_t g0 = tile_g << 3;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;       // 0..7 -> 8 rows per pass
    const int gl = (tid >> 2) & 7;      // 0..7 -> 8 consecutive K_GRP=32 groups per warp
    const int sub = tid & 3;            // 0..3 -> 4 lanes per 32-elem group
    const int64_t g = g0 + gl;

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rl = (p << 3) | warp_id;  // 0..31
        const int64_t r = r0 + rl;
        const bool active = (r < R) && (g < n_grp);

        const half* grp_in = nullptr;
        int8_t* grp_out = nullptr;
        bool can_vec = false;
        uint4 v_vec{};
        float f_sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float local_max = 0.0f;

        if (active) {
            grp_in = src + r * ld + (g << 5);
            grp_out = dst + r * K + (g << 5);
            can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u);
            if (can_vec) {
                v_vec = reinterpret_cast<const uint4*>(grp_in)[sub];
                const half2* h2 = reinterpret_cast<const half2*>(&v_vec);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(h2[j]);
                    local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            } else {
                const int base = sub << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    f_sc[j] = __half2float(grp_in[base + j]);
                    local_max = fmaxf(local_max, fabsf(f_sc[j]));
                }
            }
        }

        float gmax = local_max;
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));

        if (active) {
            const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
            if (sub == 0) s_sc[gl][rl] = gmax * (1.0f / 127.0f);
            if (can_vec) {
                reinterpret_cast<uint2*>(grp_out)[sub] = pack8_half_to_i8(v_vec, inv);
            } else {
                const int base = sub << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    grp_out[base + j] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f_sc[j] * inv))));
                }
            }
        }
    }

    __syncthreads();

    // Transposed coalesced stride-1 drain: warp gl2 writes 32 consecutive rows r0..r0+31.
    const int gl2 = tid >> 5;
    const int rl2 = tid & 31;
    const int64_t r2 = r0 + rl2;
    const int64_t g2 = g0 + gl2;
    if (r2 < R && g2 < n_grp) {
        d_scale[g2 * R + r2] = s_sc[gl2][rl2];
    }
}

void launch_quant_f16_to_i8_kgrp32(const half* src, int8_t* dst, float* d_scale,
                                   int64_t R, int64_t K, int64_t ld,
                                   bool coalesced, int dev, cudaStream_t s) noexcept {
    const int64_t n_grp = K >> 5;
    if (R <= 0 || n_grp <= 0) return;
    if (coalesced && R >= 64 && R * n_grp >= 5248) {
        note_kgrp32_l2_adaptive_hit(dev, 0, false);
        const int64_t grid_r = (R + 31) >> 5;
        const int64_t grid_g = (n_grp + 7) >> 3;
        const unsigned blocks = static_cast<unsigned>(grid_r * grid_g);
        quant_f16_to_i8_kgrp32_coalesced_scale_kernel<<<blocks, 256, 0, s>>>(src, dst, d_scale, R, K, ld);
    } else {
        const unsigned blocks = static_cast<unsigned>((R * n_grp + 63) / 64);
        f16_per_kgrp32_quantize_i8_kernel<<<blocks, 256, 0, s>>>(src, dst, d_scale, R, K, ld);
    }
}

// Per-K_GRP=128 symmetric INT8 quantizer for FP16 rows (16 lanes per 128-elem group, 0 SMEM, 0 B ptxas reg-spills).
__global__ void __launch_bounds__(256)
f16_per_kgrp128_quantize_i8_kernel(const half* __restrict__ src, int8_t* __restrict__ dst,
                                   float* __restrict__ d_scale, int64_t R, int64_t K, int64_t ld) {
    const int64_t n_grp = K >> 7;
    const int64_t total_grps = R * n_grp;
    const int64_t grp_id = (static_cast<int64_t>(blockIdx.x) << 4) + static_cast<int64_t>(threadIdx.x >> 4);
    const int sub = threadIdx.x & 15;
    const bool active = grp_id < total_grps;

    int64_t r = 0, g = 0;
    const half* grp_in = nullptr;
    int8_t* grp_out = nullptr;
    bool can_vec = false;
    uint4 v_vec{};
    float f_sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_max = 0.0f;

    if (active) {
        r = grp_id / n_grp;
        g = grp_id - r * n_grp;
        grp_in = src + r * ld + (g << 7);
        grp_out = dst + r * K + (g << 7);
        can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u);
        if (can_vec) {
            v_vec = reinterpret_cast<const uint4*>(grp_in)[sub];
            const half2* h2 = reinterpret_cast<const half2*>(&v_vec);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f2 = __half22float2(h2[j]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        } else {
            const int base = sub << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                f_sc[j] = __half2float(grp_in[base + j]);
                local_max = fmaxf(local_max, fabsf(f_sc[j]));
            }
        }
    }

    float gmax = local_max;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));

    if (!active) return;
    const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (sub == 0) d_scale[g * R + r] = gmax * (1.0f / 127.0f);
    if (can_vec) {
        reinterpret_cast<uint2*>(grp_out)[sub] = pack8_half_to_i8(v_vec, inv);
    } else {
        const int base = sub << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            grp_out[base + j] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f_sc[j] * inv))));
        }
    }
}

// Direct zero-loss unpack of native GGML Q8_0 (34 B/block = {fp16 d, int8 qs[32]}) into
// contiguous row-major int8 dst[R, K] + group-major FP32 d_scale[K/32, R]. Zero re-quantization error.
__global__ void __launch_bounds__(256)
q8_0_unpack_kgrp32_kernel(const uint8_t* __restrict__ src_q8, int8_t* __restrict__ dst,
                          float* __restrict__ d_scale, int64_t R, int64_t K) {
    const int64_t n_grp = K >> 5;
    const int64_t blk_id = (static_cast<int64_t>(blockIdx.x) << 6) + static_cast<int64_t>(threadIdx.x >> 2);
    if (blk_id >= R * n_grp) return;

    const int sub = threadIdx.x & 3;
    const int64_t r = blk_id / n_grp;
    const int64_t g = blk_id - r * n_grp;
    const uint8_t* blk = src_q8 + blk_id * 34ll;
    int8_t* grp_out = dst + r * K + (g << 5);

    const bool aligned2 = ((reinterpret_cast<uintptr_t>(src_q8) & 1u) == 0u);
    if (sub == 0) {
        const uint16_t dh = aligned2
            ? __ldg(reinterpret_cast<const uint16_t*>(blk))
            : static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
        d_scale[g * R + r] = __half2float(__ushort_as_half(dh));
    }

    const uint8_t* qp = blk + 2 + (sub << 3);
    uint32_t lo = 0u, hi = 0u;
    if (aligned2) {
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(qp);
        lo = static_cast<uint32_t>(__ldg(q16 + 0)) | (static_cast<uint32_t>(__ldg(q16 + 1)) << 16);
        hi = static_cast<uint32_t>(__ldg(q16 + 2)) | (static_cast<uint32_t>(__ldg(q16 + 3)) << 16);
    } else {
        lo = static_cast<uint32_t>(qp[0]) | (static_cast<uint32_t>(qp[1]) << 8) |
             (static_cast<uint32_t>(qp[2]) << 16) | (static_cast<uint32_t>(qp[3]) << 24);
        hi = static_cast<uint32_t>(qp[4]) | (static_cast<uint32_t>(qp[5]) << 8) |
             (static_cast<uint32_t>(qp[6]) << 16) | (static_cast<uint32_t>(qp[7]) << 24);
    }
    if ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u) {
        reinterpret_cast<uint2*>(grp_out)[sub] = make_uint2(lo, hi);
    } else {
        const int base = sub << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) grp_out[base + j] = static_cast<int8_t>((lo >> (j * 8)) & 0xFFu);
#pragma unroll
        for (int j = 0; j < 4; ++j) grp_out[base + 4 + j] = static_cast<int8_t>((hi >> (j * 8)) & 0xFFu);
    }
}

__device__ __forceinline__ uint32_t i8_smem_swizzle_off(int row, int chunk16) {
    const int sw_chunk = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw_chunk << 4));
}

// CTA tile swizzle shared identically by mainloop AND epilogue (prevents silent output corruption):
//   - On sm_86 (6 MiB L2) when N > T && T >= 2048 (e.g. attn_qkv N=6144, attn_q N=8192):
//     kGroupN=16 (tile_n inner, tile_m outer) pins 16*128*2048 = 4 MiB of W in L2 across all M tiles,
//     cutting DRAM reads ~65% without touching sm_89 (72 MiB L2 keeps kGroupM=8).
__device__ __forceinline__ void i8_kgrp_cta_tile_origin(
    int linear_id, int grid_m, int grid_n, int T32, int N32,
    int& tile_m, int& tile_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
    if (N32 > T32 && T32 >= 2048) {
        constexpr int kGroupN = 16;
        const int group_tiles = kGroupN * grid_m;
        const int group_id = linear_id / group_tiles;
        const int first_n = group_id * kGroupN;
        const int rem_n = grid_n - first_n;
        const int group_n_size = rem_n < kGroupN ? rem_n : kGroupN;
        const int rem = linear_id - group_id * group_tiles;
        tile_m = rem / group_n_size;
        tile_n = first_n + (rem - tile_m * group_n_size);
        return;
    }
#else
    (void) T32; (void) N32;
#endif
    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    tile_n = rem / group_m_size;
    tile_m = first_m + (rem - tile_n * group_m_size);
}

// Host-parameterized N-grouped CTA swizzle shared identically by mainloop and epilogue
// (group_n >= 1, clamped by host from live cudaDevAttrL2CacheSize <= 16 MiB).
__device__ __forceinline__ void i8_kgrp_cta_tile_origin_groupn(
    int linear_id, int grid_m, int grid_n, int group_n,
    int& tile_m, int& tile_n) {
    const int gn = (group_n >= 1) ? group_n : 1;
    const int group_tiles = gn * grid_m;
    const int group_id = linear_id / group_tiles;
    const int first_n = group_id * gn;
    const int rem_n = grid_n - first_n;
    const int group_n_size = rem_n < gn ? rem_n : gn;
    const int rem = linear_id - group_id * group_tiles;
    tile_m = rem / group_n_size;
    tile_n = first_n + (rem - tile_m * group_n_size);
}

// Unified Ampere/Ada (sm_86 + sm_89) cp.async + XOR-swizzled ldmatrix + mma.m16n8k32 INT8 TC GEMM
// with K_GRP=32 (exact Q8_0 block scale) or K_GRP=128 (exact 1 GDN head scale), kMagicI bit-exact
// FP32 dot conversion (0 I2F stalls), L2::128B weight cp.async, sm_86 shape-gated kGroupN=16 CTA
// swizzle, hoisted sx_r scales, and zero-extra-SMEM half-pass float4 STG.128 epilogue (0 B ptxas reg-spills).
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int K_GRP, bool HAS_BETA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp_fused_kernel(const int8_t* __restrict__ X, const int8_t* __restrict__ W,
                          const float* __restrict__ d_sx_grp, const float* __restrict__ d_sw_grp,
                          float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(K_GRP == 32 || K_GRP == 128, "K_GRP must be 32 or 128");
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr int S_PER_STAGE = (K_GRP == 32) ? 2 : 1;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = static_cast<uint32_t>(S_PER_STAGE * BM * sizeof(float));
    constexpr uint32_t STAGE_SW_BYTES = static_cast<uint32_t>(S_PER_STAGE * BN * sizeof(float));
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    int tile_m = 0, tile_n = 0;
    i8_kgrp_cta_tile_origin(linear_id, grid_m, grid_n, T32, N32, tile_m, tile_n);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;

    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;

    const int kbt = K32 / BK;

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
        const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0 + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * K32 + gk) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0 + r;
            const bool ok = gr < N32;
            const int8_t* src = ok ? (W + static_cast<size_t>(gr) * K32 + gk) : W;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
        if constexpr (K_GRP == 32) {
            if constexpr (2 * BM <= NT) {
                if (tid < 2 * BM) {
                    const int ks = tid / BM;
                    const int r = tid - ks * BM;
                    const int gr = m0 + r;
                    const bool ok = gr < T32;
                    const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                    const unsigned sz = ok ? 4u : 0u;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                                 :: "r"(stage_sx + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
                }
            } else {
#pragma unroll
                for (int idx = tid; idx < 2 * BM; idx += NT) {
                    const int ks = idx / BM;
                    const int r = idx - ks * BM;
                    const int gr = m0 + r;
                    const bool ok = gr < T32;
                    const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                    const unsigned sz = ok ? 4u : 0u;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                                 :: "r"(stage_sx + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
                }
            }
            if constexpr (2 * BN <= NT) {
                if (tid < 2 * BN) {
                    const int ks = tid / BN;
                    const int r = tid - ks * BN;
                    const int gr = n0 + r;
                    const bool ok = gr < N32;
                    const float* src = ok ? (d_sw_grp + static_cast<size_t>(kb * 2 + ks) * N32 + gr) : d_sw_grp;
                    const unsigned sz = ok ? 4u : 0u;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                                 :: "r"(stage_sw + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
                }
            } else {
#pragma unroll
                for (int idx = tid; idx < 2 * BN; idx += NT) {
                    const int ks = idx / BN;
                    const int r = idx - ks * BN;
                    const int gr = n0 + r;
                    const bool ok = gr < N32;
                    const float* src = ok ? (d_sw_grp + static_cast<size_t>(kb * 2 + ks) * N32 + gr) : d_sw_grp;
                    const unsigned sz = ok ? 4u : 0u;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                                 :: "r"(stage_sw + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
                }
            }
        } else {
            const int g128 = kb >> 1;
            if (tid < BM) {
                const int gr = m0 + tid;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(g128) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
            if (tid < BN) {
                const int gr = n0 + tid;
                const bool ok = gr < N32;
                const float* src = ok ? (d_sw_grp + static_cast<size_t>(g128) * N32 + gr) : d_sw_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < kbt) issue_stage(st, st);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_lane_c = (lane >> 3) & 1;
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_off = static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_a = smem_base + stage_off;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t sx_base_f = (stage_off + STAGE_A_BYTES + STAGE_B_BYTES) >> 2;
        const uint32_t sw_base_f = sx_base_f + (STAGE_SX_BYTES >> 2);
        const float* smem_f = reinterpret_cast<const float*>(smem_raw);

        auto run_ks = [&](int ks) {
            const uint32_t sx_off = sx_base_f + ((K_GRP == 32) ? static_cast<uint32_t>(ks * BM) : 0u);
            const uint32_t sw_off = sw_base_f + ((K_GRP == 32) ? static_cast<uint32_t>(ks * BN) : 0u);
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
            float sx_r[WM_TILES][2];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int sr0 = warp_m0 + mi * 16 + ep_g;
                sx_r[mi][0] = smem_f[sx_off + sr0];
                sx_r[mi][1] = smem_f[sx_off + sr0 + 8];
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
                const float2 sw0 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni0 * 8 + ep_t * 2);
                const float2 sw1 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni1 * 8 + ep_t * 2);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const float sx0 = sx_r[mi][0];
                    const float sx1 = sx_r[mi][1];
                    {
                        int32_t d0[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d0[0]), "=r"(d0[1]), "=r"(d0[2]), "=r"(d0[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[0]), "r"(b_frag[1]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni0][0] = fmaf(dotf_magic(d0[0]), sx0 * sw0.x, facc[mi][ni0][0]);
                        facc[mi][ni0][1] = fmaf(dotf_magic(d0[1]), sx0 * sw0.y, facc[mi][ni0][1]);
                        facc[mi][ni0][2] = fmaf(dotf_magic(d0[2]), sx1 * sw0.x, facc[mi][ni0][2]);
                        facc[mi][ni0][3] = fmaf(dotf_magic(d0[3]), sx1 * sw0.y, facc[mi][ni0][3]);
                    }
                    {
                        int32_t d1[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d1[0]), "=r"(d1[1]), "=r"(d1[2]), "=r"(d1[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[2]), "r"(b_frag[3]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni1][0] = fmaf(dotf_magic(d1[0]), sx0 * sw1.x, facc[mi][ni1][0]);
                        facc[mi][ni1][1] = fmaf(dotf_magic(d1[1]), sx0 * sw1.y, facc[mi][ni1][1]);
                        facc[mi][ni1][2] = fmaf(dotf_magic(d1[2]), sx1 * sw1.x, facc[mi][ni1][2]);
                        facc[mi][ni1][3] = fmaf(dotf_magic(d1[3]), sx1 * sw1.y, facc[mi][ni1][3]);
                    }
                }
            }
        };
        if constexpr (MIN_CTA >= 4 && BM == 64 && BN == 64) {
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    int ep_tid = threadIdx.x;
    asm("" : "+r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm0 = (ep_warp / WN) * WARP_M;
    const int ep_wn0 = (ep_warp % WN) * WARP_N;
    const int ep_g2 = ep_lane >> 2;
    const int ep_t2 = ep_lane & 3;
    const int ep_gm = static_cast<int>((T + BM - 1) / BM);
    const int ep_gn = static_cast<int>((N + BN - 1) / BN);
    int ep_lin = static_cast<int>(blockIdx.x);
    asm("" : "+r"(ep_lin));
    int ep_tm = 0, ep_tn = 0;
    i8_kgrp_cta_tile_origin(ep_lin, ep_gm, ep_gn, T32, N32, ep_tm, ep_tn);
    const int ep_m0 = ep_tm * BM;
    const int ep_n0 = ep_tn * BN;
    const int64_t eff_ldy = (ldy > 0) ? ldy : N;

    // Half-pass SMEM-staged coalesced float4 STG.128 epilogue inside existing mainloop SMEM (0 extra SMEM).
    // EP_STRIDE = BN + 8 (multiple of 4 floats = 16 B) makes BOTH STS.64 (2-phase 16-lane) AND LDS.128 conflict-free.
    if constexpr (!HAS_BETA) {
        constexpr int EP_HALF_M = BM / 2;
        constexpr int EP_STRIDE = BN + 8;
        static_assert(BM % 2 == 0 && WM == 2 && EP_HALF_M == WARP_M,
                      "Half-pass STG.128 epilogue requires WM == 2 and BM/2 == WARP_M");
        static_assert(static_cast<size_t>(EP_HALF_M) * static_cast<size_t>(EP_STRIDE) * sizeof(float) <=
                          static_cast<size_t>(STAGES) * static_cast<size_t>(STAGE_BYTES),
                      "Half-pass STG.128 staging buffer must fit inside mainloop SMEM");
        const bool use_stg128 =
            ((N32 & 3) == 0) &&
            ((eff_ldy & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        if (use_stg128) {
            float* const s_f32 = reinterpret_cast<float*>(smem_raw);
            constexpr int kVecCols = BN / 4;
            constexpr int kHalfVecs = EP_HALF_M * kVecCols;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int half_m0 = p * EP_HALF_M;
                if (ep_wm0 == half_m0) {
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        const int lr0 = mi * 16 + ep_g2;
                        const int lr1 = lr0 + 8;
#pragma unroll
                        for (int ni = 0; ni < WN_TILES; ++ni) {
                            const int lc = ep_wn0 + ni * 8 + ep_t2 * 2;
                            *reinterpret_cast<float2*>(&s_f32[lr0 * EP_STRIDE + lc]) =
                                make_float2(facc[mi][ni][0], facc[mi][ni][1]);
                            *reinterpret_cast<float2*>(&s_f32[lr1 * EP_STRIDE + lc]) =
                                make_float2(facc[mi][ni][2], facc[mi][ni][3]);
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int idx = ep_tid; idx < kHalfVecs; idx += NT) {
                    const int lr = idx / kVecCols;
                    const int lc = (idx - lr * kVecCols) << 2;
                    const int gm = ep_m0 + half_m0 + lr;
                    const int gn = ep_n0 + lc;
                    if (gm < T32 && gn + 3 < N32) {
                        *reinterpret_cast<float4*>(Y + static_cast<size_t>(gm) * eff_ldy + gn) =
                            *reinterpret_cast<const float4*>(&s_f32[lr * EP_STRIDE + lc]);
                    }
                }
                if (p == 0) __syncthreads();
            }
            return;
        }
    }

    const bool can_f2 = ((eff_ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0u);
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = ep_m0 + ep_wm0 + mi * 16 + ep_g2;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int c0 = ep_n0 + ep_wn0 + ni * 8 + ep_t2 * 2;
            if (c0 < N32) {
                auto store_pair = [&](int r, float v0, float v1) {
                    if (r >= T32) return;
                    float* dst = Y + static_cast<size_t>(r) * eff_ldy + c0;
                    if (can_f2 && c0 + 1 < N32) {
                        if constexpr (HAS_BETA) {
                            const float2 prev = *reinterpret_cast<const float2*>(dst);
                            *reinterpret_cast<float2*>(dst) = make_float2(
                                fmaf(beta, prev.x, v0),
                                fmaf(beta, prev.y, v1));
                        } else {
                            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                        }
                    } else {
                        if constexpr (HAS_BETA) {
                            dst[0] = fmaf(beta, dst[0], v0);
                            if (c0 + 1 < N32) dst[1] = fmaf(beta, dst[1], v1);
                        } else {
                            dst[0] = v0;
                            if (c0 + 1 < N32) dst[1] = v1;
                        }
                    }
                };
                store_pair(r0, facc[mi][ni][0], facc[mi][ni][1]);
                store_pair(r1, facc[mi][ni][2], facc[mi][ni][3]);
            }
        }
    }
#else
    (void) X; (void) W; (void) d_sx_grp; (void) d_sw_grp; (void) Y;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

// Dynamic l2CacheSize-adaptive W8I8 K_GRP=32 IMMA.16832 GEMM kernel (`STRATA_PREFILL_KGRP32_L2_ADAPTIVE=1`):
// Identical inner loop (`cp.async` + `ldmatrix` + `sx_r` hoist + `mma.m16n8k32` + `kMagicI` + `fmaf`)
// and half-pass `&15u`-guarded `float4` STG.128 epilogue as `i8_gemm_kgrp_fused_kernel<..., 32, HAS_BETA>`
// (strict 0-ULP), parameterized by host-derived `group_n >= 1` with epilogue `ep_lin` recompute to keep
// REG <= 128 and 0 B ptxas reg-spills across sm_86 & sm_89.
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
dense_gemm_w8i8_kgrp32_l2groupn_kernel(const int8_t* __restrict__ X, const int8_t* __restrict__ W,
                                       const float* __restrict__ d_sx_grp, const float* __restrict__ d_sw_grp,
                                       float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                                       float beta, int group_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr int S_PER_STAGE = 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = static_cast<uint32_t>(S_PER_STAGE * BM * sizeof(float));
    constexpr uint32_t STAGE_SW_BYTES = static_cast<uint32_t>(S_PER_STAGE * BN * sizeof(float));
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    int tile_m = 0, tile_n = 0;
    i8_kgrp_cta_tile_origin_groupn(linear_id, grid_m, grid_n, group_n, tile_m, tile_n);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;

    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;

    const int kbt = K32 / BK;

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
        const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0 + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * K32 + gk) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0 + r;
            const bool ok = gr < N32;
            const int8_t* src = ok ? (W + static_cast<size_t>(gr) * K32 + gk) : W;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
        if constexpr (2 * BM <= NT) {
            if (tid < 2 * BM) {
                const int ks = tid / BM;
                const int r = tid - ks * BM;
                const int gr = m0 + r;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 2 * BM; idx += NT) {
                const int ks = idx / BM;
                const int r = idx - ks * BM;
                const int gr = m0 + r;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
        if constexpr (2 * BN <= NT) {
            if (tid < 2 * BN) {
                const int ks = tid / BN;
                const int r = tid - ks * BN;
                const int gr = n0 + r;
                const bool ok = gr < N32;
                const float* src = ok ? (d_sw_grp + static_cast<size_t>(kb * 2 + ks) * N32 + gr) : d_sw_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 2 * BN; idx += NT) {
                const int ks = idx / BN;
                const int r = idx - ks * BN;
                const int gr = n0 + r;
                const bool ok = gr < N32;
                const float* src = ok ? (d_sw_grp + static_cast<size_t>(kb * 2 + ks) * N32 + gr) : d_sw_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < kbt) issue_stage(st, st);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_lane_c = (lane >> 3) & 1;
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_off = static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_a = smem_base + stage_off;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t sx_base_f = (stage_off + STAGE_A_BYTES + STAGE_B_BYTES) >> 2;
        const uint32_t sw_base_f = sx_base_f + (STAGE_SX_BYTES >> 2);
        const float* smem_f = reinterpret_cast<const float*>(smem_raw);

        auto run_ks = [&](int ks) {
            const uint32_t sx_off = sx_base_f + static_cast<uint32_t>(ks * BM);
            const uint32_t sw_off = sw_base_f + static_cast<uint32_t>(ks * BN);
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
            float sx_r[WM_TILES][2];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int sr0 = warp_m0 + mi * 16 + ep_g;
                sx_r[mi][0] = smem_f[sx_off + sr0];
                sx_r[mi][1] = smem_f[sx_off + sr0 + 8];
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
                const float2 sw0 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni0 * 8 + ep_t * 2);
                const float2 sw1 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni1 * 8 + ep_t * 2);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const float sx0 = sx_r[mi][0];
                    const float sx1 = sx_r[mi][1];
                    {
                        int32_t d0[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d0[0]), "=r"(d0[1]), "=r"(d0[2]), "=r"(d0[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[0]), "r"(b_frag[1]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni0][0] = fmaf(dotf_magic(d0[0]), sx0 * sw0.x, facc[mi][ni0][0]);
                        facc[mi][ni0][1] = fmaf(dotf_magic(d0[1]), sx0 * sw0.y, facc[mi][ni0][1]);
                        facc[mi][ni0][2] = fmaf(dotf_magic(d0[2]), sx1 * sw0.x, facc[mi][ni0][2]);
                        facc[mi][ni0][3] = fmaf(dotf_magic(d0[3]), sx1 * sw0.y, facc[mi][ni0][3]);
                    }
                    {
                        int32_t d1[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d1[0]), "=r"(d1[1]), "=r"(d1[2]), "=r"(d1[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[2]), "r"(b_frag[3]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni1][0] = fmaf(dotf_magic(d1[0]), sx0 * sw1.x, facc[mi][ni1][0]);
                        facc[mi][ni1][1] = fmaf(dotf_magic(d1[1]), sx0 * sw1.y, facc[mi][ni1][1]);
                        facc[mi][ni1][2] = fmaf(dotf_magic(d1[2]), sx1 * sw1.x, facc[mi][ni1][2]);
                        facc[mi][ni1][3] = fmaf(dotf_magic(d1[3]), sx1 * sw1.y, facc[mi][ni1][3]);
                    }
                }
            }
        };
        if constexpr (MIN_CTA >= 4 && BM == 64 && BN == 64) {
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    int ep_tid = threadIdx.x;
    asm("" : "+r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm0 = (ep_warp / WN) * WARP_M;
    const int ep_wn0 = (ep_warp % WN) * WARP_N;
    const int ep_g2 = ep_lane >> 2;
    const int ep_t2 = ep_lane & 3;
    const int ep_gm = static_cast<int>((T + BM - 1) / BM);
    const int ep_gn = static_cast<int>((N + BN - 1) / BN);
    int ep_lin = static_cast<int>(blockIdx.x);
    asm("" : "+r"(ep_lin));
    int ep_tm = 0, ep_tn = 0;
    i8_kgrp_cta_tile_origin_groupn(ep_lin, ep_gm, ep_gn, group_n, ep_tm, ep_tn);
    const int ep_m0 = ep_tm * BM;
    const int ep_n0 = ep_tn * BN;
    const int64_t eff_ldy = (ldy > 0) ? ldy : N;

    if constexpr (!HAS_BETA) {
        constexpr int EP_HALF_M = BM / 2;
        constexpr int EP_STRIDE = BN + 8;
        static_assert(BM % 2 == 0 && WM == 2 && EP_HALF_M == WARP_M,
                      "Half-pass STG.128 epilogue requires WM == 2 and BM/2 == WARP_M");
        static_assert(static_cast<size_t>(EP_HALF_M) * static_cast<size_t>(EP_STRIDE) * sizeof(float) <=
                          static_cast<size_t>(STAGES) * static_cast<size_t>(STAGE_BYTES),
                      "Half-pass STG.128 staging buffer must fit inside mainloop SMEM");
        const bool use_stg128 =
            ((N32 & 3) == 0) &&
            ((eff_ldy & 3) == 0) &&
            ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        if (use_stg128) {
            float* const s_f32 = reinterpret_cast<float*>(smem_raw);
            constexpr int kVecCols = BN / 4;
            constexpr int kHalfVecs = EP_HALF_M * kVecCols;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int half_m0 = p * EP_HALF_M;
                if (ep_wm0 == half_m0) {
#pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        const int lr0 = mi * 16 + ep_g2;
                        const int lr1 = lr0 + 8;
#pragma unroll
                        for (int ni = 0; ni < WN_TILES; ++ni) {
                            const int lc = ep_wn0 + ni * 8 + ep_t2 * 2;
                            *reinterpret_cast<float2*>(&s_f32[lr0 * EP_STRIDE + lc]) =
                                make_float2(facc[mi][ni][0], facc[mi][ni][1]);
                            *reinterpret_cast<float2*>(&s_f32[lr1 * EP_STRIDE + lc]) =
                                make_float2(facc[mi][ni][2], facc[mi][ni][3]);
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int idx = ep_tid; idx < kHalfVecs; idx += NT) {
                    const int lr = idx / kVecCols;
                    const int lc = (idx - lr * kVecCols) << 2;
                    const int gm = ep_m0 + half_m0 + lr;
                    const int gn = ep_n0 + lc;
                    if (gm < T32 && gn + 3 < N32) {
                        *reinterpret_cast<float4*>(Y + static_cast<size_t>(gm) * eff_ldy + gn) =
                            *reinterpret_cast<const float4*>(&s_f32[lr * EP_STRIDE + lc]);
                    }
                }
                if (p == 0) __syncthreads();
            }
            return;
        }
    }

    const bool can_f2 = ((eff_ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0u);
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = ep_m0 + ep_wm0 + mi * 16 + ep_g2;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int c0 = ep_n0 + ep_wn0 + ni * 8 + ep_t2 * 2;
            if (c0 < N32) {
                auto store_pair = [&](int r, float v0, float v1) {
                    if (r >= T32) return;
                    float* dst = Y + static_cast<size_t>(r) * eff_ldy + c0;
                    if (can_f2 && c0 + 1 < N32) {
                        if constexpr (HAS_BETA) {
                            const float2 prev = *reinterpret_cast<const float2*>(dst);
                            *reinterpret_cast<float2*>(dst) = make_float2(
                                fmaf(beta, prev.x, v0),
                                fmaf(beta, prev.y, v1));
                        } else {
                            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                        }
                    } else {
                        if constexpr (HAS_BETA) {
                            dst[0] = fmaf(beta, dst[0], v0);
                            if (c0 + 1 < N32) dst[1] = fmaf(beta, dst[1], v1);
                        } else {
                            dst[0] = v0;
                            if (c0 + 1 < N32) dst[1] = v1;
                        }
                    }
                };
                store_pair(r0, facc[mi][ni][0], facc[mi][ni][1]);
                store_pair(r1, facc[mi][ni][2], facc[mi][ni][3]);
            }
        }
    }
#else
    (void) X; (void) W; (void) d_sx_grp; (void) d_sw_grp; (void) Y;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) group_n;
#endif
}

// Software FP8 E4M3 reference GEMM kernel (scalar decode_e4m3_sw + FP32 FMA on all arches; 0 B ptxas reg-spills).
__device__ __forceinline__ float decode_e4m3_sw(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int man  = b & 0x7;
    if (exp == 15 && man == 7) return 0.0f;
    float val = (exp == 0) ? (static_cast<float>(man) * 0.001953125f)
                           : ((1.0f + static_cast<float>(man) * 0.125f) * ldexpf(1.0f, exp - 7));
    return sign ? -val : val;
}

template <bool OUT_BF16>
__global__ void __launch_bounds__(256, 2)
gemm_fp8_e4m3_ref_kernel(const uint8_t* __restrict__ A, const float* __restrict__ a_scale,
                         const uint8_t* __restrict__ B, const float* __restrict__ b_scale,
                         void* __restrict__ C_raw, int M, int N, int K) {
    const int row = static_cast<int>(blockIdx.y) * 16 + (threadIdx.x >> 4);
    const int col = static_cast<int>(blockIdx.x) * 16 + (threadIdx.x & 15);
    if (row >= M || col >= N) return;
    const uint8_t* ar = A + static_cast<size_t>(row) * K;
    const uint8_t* br = B + static_cast<size_t>(col) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(decode_e4m3_sw(ar[k]), decode_e4m3_sw(br[k]), acc);
    }
    const float sc = (a_scale ? a_scale[row] : 1.0f) * (b_scale ? b_scale[col] : 1.0f);
    const float out = acc * sc;
    if constexpr (OUT_BF16) {
        const __nv_bfloat16 bv = __float2bfloat16_rn(out);
        uint16_t bits = 0;
        memcpy(&bits, &bv, 2);
        static_cast<uint16_t*>(C_raw)[static_cast<size_t>(row) * N + col] = bits;
    } else {
        static_cast<float*>(C_raw)[static_cast<size_t>(row) * N + col] = out;
    }
}

bool stream_is_capturing_fail_closed(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never cudaMalloc/cudaFree/cudaFuncSetAttribute on capture query error
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, int K_GRP, bool HAS_BETA>
bool launch_kgrp_tile(const int8_t* X, const int8_t* W, const float* sx, const float* sw,
                      float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s) {
    constexpr int S_PER = (K_GRP == 32) ? 2 : 1;
    constexpr size_t smem = static_cast<size_t>(STAGES) *
                            (static_cast<size_t>(BM + BN) * 64u +
                             static_cast<size_t>(S_PER) * static_cast<size_t>(BM + BN) * sizeof(float));
    auto* fn = i8_gemm_kgrp_fused_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, K_GRP, HAS_BETA>;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u || (MIN_CTA >= 4 && smem >= 16384u) || smem > 49152u) {
        static std::atomic<uint64_t> carve_dev_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((carve_dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (stream_is_capturing_fail_closed(s)) {
                    return false;
                }
                bool attr_ok = true;
                if constexpr (smem > 49152u) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem)) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (attr_ok && (smem * static_cast<size_t>(MIN_CTA) > 65536u || (MIN_CTA >= 4 && smem >= 16384u))) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (!attr_ok) (void) cudaGetLastError();
                if (attr_ok) {
                    carve_dev_mask.fetch_or(bit, std::memory_order_release);
                } else if constexpr (smem > 49152u) {
                    return false;
                }
            }
        } else if constexpr (smem > 49152u) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const unsigned grid = static_cast<unsigned>(((T + BM - 1) / BM) * ((N + BN - 1) / BN));
    fn<<<grid, WM * WN * 32, smem, s>>>(X, W, sx, sw, Y, T, N, K, ldy, beta);
    return cudaGetLastError() == cudaSuccess;
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA>
bool launch_kgrp32_l2groupn_tile(const int8_t* X, const int8_t* W, const float* sx, const float* sw,
                                 float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                 int group_n, cudaStream_t s) {
    constexpr size_t smem = static_cast<size_t>(STAGES) *
                            (static_cast<size_t>(BM + BN) * 64u +
                             2u * static_cast<size_t>(BM + BN) * sizeof(float));
    auto* fn = dense_gemm_w8i8_kgrp32_l2groupn_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA>;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u || (MIN_CTA >= 4 && smem >= 16384u) || smem > 49152u) {
        static std::atomic<uint64_t> carve_dev_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((carve_dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (stream_is_capturing_fail_closed(s)) {
                    return false;
                }
                bool attr_ok = true;
                if constexpr (smem > 49152u) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem)) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (attr_ok &&
                    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                    attr_ok = false;
                }
                if (!attr_ok) (void) cudaGetLastError();
                if (attr_ok) {
                    carve_dev_mask.fetch_or(bit, std::memory_order_release);
                } else if constexpr (smem > 49152u) {
                    return false;
                }
            }
        } else if constexpr (smem > 49152u) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const unsigned grid = static_cast<unsigned>(((T + BM - 1) / BM) * ((N + BN - 1) / BN));
    fn<<<grid, WM * WN * 32, smem, s>>>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n);
    return cudaGetLastError() == cudaSuccess;
}

template <int K_GRP>
bool dispatch_kgrp_gemm(const int8_t* X, const int8_t* W, const float* sx, const float* sw,
                        float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s,
                        bool sm86_4cta = false, int l2_adaptive_dev = -1) {
    const bool has_beta = (beta != 0.0f);
    const bool use_l2_groupn = (l2_adaptive_dev >= 0) && (T >= 2048) && (N > T);
    // Tuned sm_86/sm_89 tile selection:
    //   - Opt-in sm_86 82-SM wave alignment (`STRATA_SM86_TILE_SPEC=1`): for N <= 512 (attn_k, attn_v,
    //     ffn_gate/up_shexp), 64x64 2-stage 4-CTA/SM packs 328 CTAs/wave on 82 SMs (1.0 wave for 256 CTAs
    //     at C=2048 vs 2.0 waves / 52% wave efficiency at 3-CTA/SM 246 CTAs/wave).
    //   - Default N <= 512: 64x64 3-stage 3-CTA/SM tile.
    //   - N > 512 (attn_qkv, attn_q, attn_output, ssm_out, ffn_down_shexp): 64x128 2-CTA/SM high-reuse tile.
    //   - Small T < 64: 32x64 4-CTA/SM low-latency tile.
    if constexpr (K_GRP == 32) {
        if (sm86_4cta && T >= 64 && N >= 128 && N <= 512) {
            if (use_l2_groupn) {
                const int group_n = compute_kgrp32_l2_group_n(l2_adaptive_dev, 64, K);
                if (group_n > 0) {
                    note_kgrp32_l2_adaptive_hit(l2_adaptive_dev, group_n, true);
                    return has_beta
                        ? launch_kgrp32_l2groupn_tile<64, 64, 2, 2, 2, 4, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n, s)
                        : launch_kgrp32_l2groupn_tile<64, 64, 2, 2, 2, 4, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n, s);
                }
            }
            return has_beta
                ? launch_kgrp_tile<64, 64, 2, 2, 2, 4, K_GRP, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, s)
                : launch_kgrp_tile<64, 64, 2, 2, 2, 4, K_GRP, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, s);
        }
    }
    if (T >= 64 && N >= 128 && N <= 512) {
        if constexpr (K_GRP == 32) {
            if (use_l2_groupn) {
                const int group_n = compute_kgrp32_l2_group_n(l2_adaptive_dev, 64, K);
                if (group_n > 0) {
                    note_kgrp32_l2_adaptive_hit(l2_adaptive_dev, group_n, true);
                    return has_beta
                        ? launch_kgrp32_l2groupn_tile<64, 64, 2, 2, 3, 3, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n, s)
                        : launch_kgrp32_l2groupn_tile<64, 64, 2, 2, 3, 3, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n, s);
                }
            }
        }
        return has_beta
            ? launch_kgrp_tile<64, 64, 2, 2, 3, 3, K_GRP, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, s)
            : launch_kgrp_tile<64, 64, 2, 2, 3, 3, K_GRP, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, s);
    }
    if (T >= 64 && N > 512) {
        if constexpr (K_GRP == 32) {
            if (use_l2_groupn) {
                const int group_n = compute_kgrp32_l2_group_n(l2_adaptive_dev, 128, K);
                if (group_n > 0) {
                    note_kgrp32_l2_adaptive_hit(l2_adaptive_dev, group_n, true);
                    return has_beta
                        ? launch_kgrp32_l2groupn_tile<64, 128, 2, 4, 3, 2, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n, s)
                        : launch_kgrp32_l2groupn_tile<64, 128, 2, 4, 3, 2, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, group_n, s);
                }
            }
        }
        return has_beta
            ? launch_kgrp_tile<64, 128, 2, 4, 3, 2, K_GRP, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, s)
            : launch_kgrp_tile<64, 128, 2, 4, 3, 2, K_GRP, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, s);
    }
    return has_beta
        ? launch_kgrp_tile<32, 64, 2, 2, 3, 4, K_GRP, true>(X, W, sx, sw, Y, T, N, K, ldy, beta, s)
        : launch_kgrp_tile<32, 64, 2, 2, 3, 4, K_GRP, false>(X, W, sx, sw, Y, T, N, K, ldy, beta, s);
}

// Dual-output zero-extra-VRAM K_GRP=32 fused IMMA.16832 kernel (`attn_qkv` + `attn_gate`):
// Identical inner loop (`mma.m16n8k32` + `kMagicI` + `fmaf`) as `i8_gemm_kgrp_fused_kernel<..., 32, false>`,
// sweeping `tile_n = 0 .. grid_n1 + grid_n2 - 1` across each `kGroupM=8` strip of `T` to keep `X_i8` hot in L2
// on both sm_86 (6 MiB L2) and sm_89 (72 MiB L2). Strict 0-ULP vs two separate `try_gemm_w8i8_kgrp_agx` calls.
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp32_cat2_fused_kernel(
    const int8_t* __restrict__ X,
    const float* __restrict__ d_sx_grp,
    const int8_t* __restrict__ W1,
    const float* __restrict__ d_sw1_grp,
    const int8_t* __restrict__ W2,
    const float* __restrict__ d_sw2_grp,
    float* __restrict__ Y1,
    float* __restrict__ Y2,
    int64_t T, int64_t N1, int64_t N2, int64_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr int S_PER_STAGE = 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = static_cast<uint32_t>(S_PER_STAGE * BM * sizeof(float));
    constexpr uint32_t STAGE_SW_BYTES = static_cast<uint32_t>(S_PER_STAGE * BN * sizeof(float));
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n1 = static_cast<int>(N1 / BN);
    const int grid_n2 = static_cast<int>((N2 + BN - 1) / BN);
    const int grid_n = grid_n1 + grid_n2;
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;

    const bool is_w2 = (tile_n >= grid_n1);
    const int n0_init = (is_w2 ? (tile_n - grid_n1) : tile_n) * BN;
    const int T32 = static_cast<int>(T);
    const int K32 = static_cast<int>(K);

    // Keep CTA-uniform dual-matrix routing in 32 B of static SMEM so W_cur/d_sw_cur/N_cur/m0/n0
    // do not occupy 7 per-thread GPRs across the K-loop (eliminates sm_86/sm_89 STACK spill on 64x128).
    struct Cat2CtaMeta {
        const int8_t* W;
        const float* sw;
        int m0;
        int n0;
        int N;
    };
    __shared__ Cat2CtaMeta cta;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    if (tid == 0) {
        cta.W = is_w2 ? W2 : W1;
        cta.sw = is_w2 ? d_sw2_grp : d_sw1_grp;
        cta.m0 = m0;
        cta.n0 = n0_init;
        cta.N = static_cast<int>(is_w2 ? N2 : N1);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;

    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;

    const int kbt = K32 / BK;

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
        const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
        const int8_t* const W_cur = cta.W;
        const float* const d_sw_cur = cta.sw;
        const int m0_cur = cta.m0;
        const int n0_cur = cta.n0;
        const int N_cur = cta.N;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0_cur + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * K32 + gk) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0_cur + r;
            const bool ok = gr < N_cur;
            const int8_t* src = ok ? (W_cur + static_cast<size_t>(gr) * K32 + gk) : W_cur;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
        if constexpr (2 * BM <= NT) {
            if (tid < 2 * BM) {
                const int ks = tid / BM;
                const int r = tid - ks * BM;
                const int gr = m0_cur + r;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 2 * BM; idx += NT) {
                const int ks = idx / BM;
                const int r = idx - ks * BM;
                const int gr = m0_cur + r;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
        if constexpr (2 * BN <= NT) {
            if (tid < 2 * BN) {
                const int ks = tid / BN;
                const int r = tid - ks * BN;
                const int gr = n0_cur + r;
                const bool ok = gr < N_cur;
                const float* src = ok ? (d_sw_cur + static_cast<size_t>(kb * 2 + ks) * N_cur + gr) : d_sw_cur;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 2 * BN; idx += NT) {
                const int ks = idx / BN;
                const int r = idx - ks * BN;
                const int gr = n0_cur + r;
                const bool ok = gr < N_cur;
                const float* src = ok ? (d_sw_cur + static_cast<size_t>(kb * 2 + ks) * N_cur + gr) : d_sw_cur;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < kbt) issue_stage(st, st);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_lane_c = (lane >> 3) & 1;
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_off = static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_a = smem_base + stage_off;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t sx_base_f = (stage_off + STAGE_A_BYTES + STAGE_B_BYTES) >> 2;
        const uint32_t sw_base_f = sx_base_f + (STAGE_SX_BYTES >> 2);
        const float* smem_f = reinterpret_cast<const float*>(smem_raw);

        auto run_ks = [&](int ks) {
            const uint32_t sx_off = sx_base_f + static_cast<uint32_t>(ks * BM);
            const uint32_t sw_off = sw_base_f + static_cast<uint32_t>(ks * BN);
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
                const float2 sw0 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni0 * 8 + ep_t * 2);
                const float2 sw1 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni1 * 8 + ep_t * 2);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int sr0 = warp_m0 + mi * 16 + ep_g;
                    const float sx0 = smem_f[sx_off + sr0];
                    const float sx1 = smem_f[sx_off + sr0 + 8];
                    {
                        int32_t d0[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d0[0]), "=r"(d0[1]), "=r"(d0[2]), "=r"(d0[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[0]), "r"(b_frag[1]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni0][0] = fmaf(dotf_magic(d0[0]), sx0 * sw0.x, facc[mi][ni0][0]);
                        facc[mi][ni0][1] = fmaf(dotf_magic(d0[1]), sx0 * sw0.y, facc[mi][ni0][1]);
                        facc[mi][ni0][2] = fmaf(dotf_magic(d0[2]), sx1 * sw0.x, facc[mi][ni0][2]);
                        facc[mi][ni0][3] = fmaf(dotf_magic(d0[3]), sx1 * sw0.y, facc[mi][ni0][3]);
                    }
                    {
                        int32_t d1[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d1[0]), "=r"(d1[1]), "=r"(d1[2]), "=r"(d1[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[2]), "r"(b_frag[3]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni1][0] = fmaf(dotf_magic(d1[0]), sx0 * sw1.x, facc[mi][ni1][0]);
                        facc[mi][ni1][1] = fmaf(dotf_magic(d1[1]), sx0 * sw1.y, facc[mi][ni1][1]);
                        facc[mi][ni1][2] = fmaf(dotf_magic(d1[2]), sx1 * sw1.x, facc[mi][ni1][2]);
                        facc[mi][ni1][3] = fmaf(dotf_magic(d1[3]), sx1 * sw1.y, facc[mi][ni1][3]);
                    }
                }
            }
        };
        if constexpr (MIN_CTA >= 4 && BM == 64 && BN == 64) {
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    int ep_tid = threadIdx.x;
    asm("" : "+r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm0 = (ep_warp / WN) * WARP_M;
    const int ep_wn0 = (ep_warp % WN) * WARP_N;
    const int ep_g2 = ep_lane >> 2;
    const int ep_t2 = ep_lane & 3;
    const int ep_gm = static_cast<int>((T + BM - 1) / BM);
    const int ep_gn1 = static_cast<int>(N1 / BN);
    const int ep_gn = ep_gn1 + static_cast<int>((N2 + BN - 1) / BN);
    int ep_lin = static_cast<int>(blockIdx.x);
    asm("" : "+r"(ep_lin));
    const int ep_gt = kGroupM * ep_gn;
    const int ep_gid = ep_lin / ep_gt;
    const int ep_fm = ep_gid * kGroupM;
    const int ep_rm = ep_gm - ep_fm;
    const int ep_gms = ep_rm < kGroupM ? ep_rm : kGroupM;
    const int ep_rem = ep_lin - ep_gid * ep_gt;
    const int ep_tn = ep_rem / ep_gms;
    const int ep_m0 = (ep_fm + (ep_rem - ep_tn * ep_gms)) * BM;
    const bool ep_is_w2 = (ep_tn >= ep_gn1);
    const int ep_n0 = (ep_is_w2 ? (ep_tn - ep_gn1) : ep_tn) * BN;
    const int ep_N = static_cast<int>(ep_is_w2 ? N2 : N1);
    float* const ep_Y = ep_is_w2 ? Y2 : Y1;
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = ep_m0 + ep_wm0 + mi * 16 + ep_g2;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int c0 = ep_n0 + ep_wn0 + ni * 8 + ep_t2 * 2;
            if (c0 + 1 < ep_N) {
                if (r0 < T32) {
                    *reinterpret_cast<float2*>(ep_Y + static_cast<size_t>(r0) * ep_N + c0) =
                        make_float2(facc[mi][ni][0], facc[mi][ni][1]);
                }
                if (r1 < T32) {
                    *reinterpret_cast<float2*>(ep_Y + static_cast<size_t>(r1) * ep_N + c0) =
                        make_float2(facc[mi][ni][2], facc[mi][ni][3]);
                }
            }
        }
    }
#else
    (void) X; (void) d_sx_grp; (void) W1; (void) d_sw1_grp; (void) W2; (void) d_sw2_grp;
    (void) Y1; (void) Y2; (void) T; (void) N1; (void) N2; (void) K;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA>
bool launch_kgrp32_cat2_tile(
    const int8_t* X, const float* sx,
    const int8_t* W1, const float* sw1,
    const int8_t* W2, const float* sw2,
    float* Y1, float* Y2,
    int64_t T, int64_t N1, int64_t N2, int64_t K, cudaStream_t s) {
    constexpr size_t smem = static_cast<size_t>(STAGES) *
                            (static_cast<size_t>(BM + BN) * 64u +
                             2u * static_cast<size_t>(BM + BN) * sizeof(float));
    auto* fn = i8_gemm_kgrp32_cat2_fused_kernel<BM, BN, WM, WN, STAGES, MIN_CTA>;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u || (MIN_CTA >= 4 && smem >= 16384u) || smem > 49152u) {
        static std::atomic<uint64_t> carve_dev_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((carve_dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (stream_is_capturing_fail_closed(s)) {
                    return false;
                }
                bool attr_ok = true;
                if constexpr (smem > 49152u) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem)) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (attr_ok &&
                    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                    attr_ok = false;
                }
                if (!attr_ok) (void) cudaGetLastError();
                if (attr_ok) {
                    carve_dev_mask.fetch_or(bit, std::memory_order_release);
                } else if constexpr (smem > 49152u) {
                    return false;
                }
            }
        } else if constexpr (smem > 49152u) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N1 / BN) + ((N2 + BN - 1) / BN);
    const unsigned grid = static_cast<unsigned>(grid_m * grid_n);
    fn<<<grid, WM * WN * 32, smem, s>>>(X, sx, W1, sw1, W2, sw2, Y1, Y2, T, N1, N2, K);
    return cudaGetLastError() == cudaSuccess;
}

// Triple-output zero-extra-VRAM K_GRP=32 fused IMMA.16832 kernel (QSA `attn_k + attn_v + attn_q`):
// Identical inner loop (`mma.m16n8k32` + `kMagicI` + `fmaf`) as `i8_gemm_kgrp_fused_kernel<..., 32, false>`,
// explicitly handling mixed `N1=512 + N2=512 + N3=8192` tiles in a single launch at strict 0-ULP vs separate
// `k64x64` (`attn_k`, `attn_v`) + `k64x128` (`attn_q`) launches while keeping `X_i8` L2-hot across all 3 matrices.
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp32_cat3_fused_kernel(
    const int8_t* __restrict__ X,
    const float* __restrict__ d_sx_grp,
    const int8_t* __restrict__ W1, const float* __restrict__ d_sw1_grp,
    const int8_t* __restrict__ W2, const float* __restrict__ d_sw2_grp,
    const int8_t* __restrict__ W3, const float* __restrict__ d_sw3_grp,
    float* __restrict__ Y1, float* __restrict__ Y2, float* __restrict__ Y3,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr int S_PER_STAGE = 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = static_cast<uint32_t>(S_PER_STAGE * BM * sizeof(float));
    constexpr uint32_t STAGE_SW_BYTES = static_cast<uint32_t>(S_PER_STAGE * BN * sizeof(float));
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n1 = static_cast<int>(N1 / BN);
    const int grid_n2 = static_cast<int>(N2 / BN);
    const int grid_n3 = static_cast<int>((N3 + BN - 1) / BN);
    const int grid_n = grid_n1 + grid_n2 + grid_n3;
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;

    const int T32 = static_cast<int>(T);
    const int K32 = static_cast<int>(K);

    // Keep CTA-uniform triple-matrix routing in 32 B of static SMEM so pointers/dims
    // do not occupy per-thread GPRs across the K-loop (0 B ptxas reg-spills on sm_86 & sm_89).
    struct Cat3CtaMeta {
        const int8_t* W;
        const float* sw;
        int m0;
        int n0;
        int N;
    };
    __shared__ Cat3CtaMeta cta;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = threadIdx.x;
    if (tid == 0) {
        if (tile_n >= grid_n1 + grid_n2) {
            cta.W = W3;
            cta.sw = d_sw3_grp;
            cta.n0 = (tile_n - grid_n1 - grid_n2) * BN;
            cta.N = static_cast<int>(N3);
        } else if (tile_n >= grid_n1) {
            cta.W = W2;
            cta.sw = d_sw2_grp;
            cta.n0 = (tile_n - grid_n1) * BN;
            cta.N = static_cast<int>(N2);
        } else {
            cta.W = W1;
            cta.sw = d_sw1_grp;
            cta.n0 = tile_n * BN;
            cta.N = static_cast<int>(N1);
        }
        cta.m0 = m0;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;

    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
            facc[mi][ni][0] = facc[mi][ni][1] = facc[mi][ni][2] = facc[mi][ni][3] = 0.0f;

    const int kbt = K32 / BK;

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
        const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
        const int8_t* const W_cur = cta.W;
        const float* const d_sw_cur = cta.sw;
        const int m0_cur = cta.m0;
        const int n0_cur = cta.n0;
        const int N_cur = cta.N;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = m0_cur + r;
            const bool ok = gr < T32;
            const int8_t* src = ok ? (X + static_cast<size_t>(gr) * K32 + gk) : X;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(stage_a + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gr = n0_cur + r;
            const bool ok = gr < N_cur;
            const int8_t* src = ok ? (W_cur + static_cast<size_t>(gr) * K32 + gk) : W_cur;
            const unsigned sz = ok ? 16u : 0u;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(stage_b + i8_smem_swizzle_off(r, ld_chunk)), "l"(src), "r"(sz) : "memory");
        }
        if constexpr (2 * BM <= NT) {
            if (tid < 2 * BM) {
                const int ks = tid / BM;
                const int r = tid - ks * BM;
                const int gr = m0_cur + r;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 2 * BM; idx += NT) {
                const int ks = idx / BM;
                const int r = idx - ks * BM;
                const int gr = m0_cur + r;
                const bool ok = gr < T32;
                const float* src = ok ? (d_sx_grp + static_cast<size_t>(kb * 2 + ks) * T32 + gr) : d_sx_grp;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sx + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
        if constexpr (2 * BN <= NT) {
            if (tid < 2 * BN) {
                const int ks = tid / BN;
                const int r = tid - ks * BN;
                const int gr = n0_cur + r;
                const bool ok = gr < N_cur;
                const float* src = ok ? (d_sw_cur + static_cast<size_t>(kb * 2 + ks) * N_cur + gr) : d_sw_cur;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(tid * 4)), "l"(src), "r"(sz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 2 * BN; idx += NT) {
                const int ks = idx / BN;
                const int r = idx - ks * BN;
                const int gr = n0_cur + r;
                const bool ok = gr < N_cur;
                const float* src = ok ? (d_sw_cur + static_cast<size_t>(kb * 2 + ks) * N_cur + gr) : d_sw_cur;
                const unsigned sz = ok ? 4u : 0u;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                             :: "r"(stage_sw + static_cast<uint32_t>(idx * 4)), "l"(src), "r"(sz) : "memory");
            }
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < kbt) issue_stage(st, st);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    const int b_lane_row = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int b_lane_c = (lane >> 3) & 1;
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;

#pragma unroll 1
    for (int kb = 0; kb < kbt; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
        __syncthreads();

        const int cur_stage = kb % STAGES;
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        const uint32_t stage_off = static_cast<uint32_t>(cur_stage) * STAGE_BYTES;
        const uint32_t stage_a = smem_base + stage_off;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const uint32_t sx_base_f = (stage_off + STAGE_A_BYTES + STAGE_B_BYTES) >> 2;
        const uint32_t sw_base_f = sx_base_f + (STAGE_SX_BYTES >> 2);
        const float* smem_f = reinterpret_cast<const float*>(smem_raw);

        auto run_ks = [&](int ks) {
            const uint32_t sx_off = sx_base_f + static_cast<uint32_t>(ks * BM);
            const uint32_t sw_off = sw_base_f + static_cast<uint32_t>(ks * BN);
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
                const float2 sw0 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni0 * 8 + ep_t * 2);
                const float2 sw1 = *reinterpret_cast<const float2*>(smem_f + sw_off + warp_n0 + ni1 * 8 + ep_t * 2);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int sr0 = warp_m0 + mi * 16 + ep_g;
                    const float sx0 = smem_f[sx_off + sr0];
                    const float sx1 = smem_f[sx_off + sr0 + 8];
                    {
                        int32_t d0[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d0[0]), "=r"(d0[1]), "=r"(d0[2]), "=r"(d0[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[0]), "r"(b_frag[1]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni0][0] = fmaf(dotf_magic(d0[0]), sx0 * sw0.x, facc[mi][ni0][0]);
                        facc[mi][ni0][1] = fmaf(dotf_magic(d0[1]), sx0 * sw0.y, facc[mi][ni0][1]);
                        facc[mi][ni0][2] = fmaf(dotf_magic(d0[2]), sx1 * sw0.x, facc[mi][ni0][2]);
                        facc[mi][ni0][3] = fmaf(dotf_magic(d0[3]), sx1 * sw0.y, facc[mi][ni0][3]);
                    }
                    {
                        int32_t d1[4];
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(d1[0]), "=r"(d1[1]), "=r"(d1[2]), "=r"(d1[3])
                            : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                              "r"(b_frag[2]), "r"(b_frag[3]), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
                        facc[mi][ni1][0] = fmaf(dotf_magic(d1[0]), sx0 * sw1.x, facc[mi][ni1][0]);
                        facc[mi][ni1][1] = fmaf(dotf_magic(d1[1]), sx0 * sw1.y, facc[mi][ni1][1]);
                        facc[mi][ni1][2] = fmaf(dotf_magic(d1[2]), sx1 * sw1.x, facc[mi][ni1][2]);
                        facc[mi][ni1][3] = fmaf(dotf_magic(d1[3]), sx1 * sw1.y, facc[mi][ni1][3]);
                    }
                }
            }
        };
        if constexpr (MIN_CTA >= 4 && BM == 64 && BN == 64) {
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) run_ks(ks);
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");

    int ep_tid = threadIdx.x;
    asm("" : "+r"(ep_tid));
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm0 = (ep_warp / WN) * WARP_M;
    const int ep_wn0 = (ep_warp % WN) * WARP_N;
    const int ep_g2 = ep_lane >> 2;
    const int ep_t2 = ep_lane & 3;
    const int ep_gm = static_cast<int>((T + BM - 1) / BM);
    const int ep_gn1 = static_cast<int>(N1 / BN);
    const int ep_gn2 = static_cast<int>(N2 / BN);
    const int ep_gn = ep_gn1 + ep_gn2 + static_cast<int>((N3 + BN - 1) / BN);
    int ep_lin = static_cast<int>(blockIdx.x);
    asm("" : "+r"(ep_lin));
    const int ep_gt = kGroupM * ep_gn;
    const int ep_gid = ep_lin / ep_gt;
    const int ep_fm = ep_gid * kGroupM;
    const int ep_rm = ep_gm - ep_fm;
    const int ep_gms = ep_rm < kGroupM ? ep_rm : kGroupM;
    const int ep_rem = ep_lin - ep_gid * ep_gt;
    const int ep_tn = ep_rem / ep_gms;
    const int ep_m0 = (ep_fm + (ep_rem - ep_tn * ep_gms)) * BM;
    int ep_n0 = ep_tn * BN;
    int ep_N = static_cast<int>(N1);
    float* ep_Y = Y1;
    if (ep_tn >= ep_gn1 + ep_gn2) {
        ep_n0 = (ep_tn - ep_gn1 - ep_gn2) * BN;
        ep_N = static_cast<int>(N3);
        ep_Y = Y3;
    } else if (ep_tn >= ep_gn1) {
        ep_n0 = (ep_tn - ep_gn1) * BN;
        ep_N = static_cast<int>(N2);
        ep_Y = Y2;
    }
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = ep_m0 + ep_wm0 + mi * 16 + ep_g2;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int c0 = ep_n0 + ep_wn0 + ni * 8 + ep_t2 * 2;
            if (c0 + 1 < ep_N) {
                if (r0 < T32) {
                    *reinterpret_cast<float2*>(ep_Y + static_cast<size_t>(r0) * ep_N + c0) =
                        make_float2(facc[mi][ni][0], facc[mi][ni][1]);
                }
                if (r1 < T32) {
                    *reinterpret_cast<float2*>(ep_Y + static_cast<size_t>(r1) * ep_N + c0) =
                        make_float2(facc[mi][ni][2], facc[mi][ni][3]);
                }
            }
        }
    }
#else
    (void) X; (void) d_sx_grp; (void) W1; (void) d_sw1_grp; (void) W2; (void) d_sw2_grp;
    (void) W3; (void) d_sw3_grp; (void) Y1; (void) Y2; (void) Y3;
    (void) T; (void) N1; (void) N2; (void) N3; (void) K;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA>
bool launch_kgrp32_cat3_tile(
    const int8_t* X, const float* sx,
    const int8_t* W1, const float* sw1,
    const int8_t* W2, const float* sw2,
    const int8_t* W3, const float* sw3,
    float* Y1, float* Y2, float* Y3,
    int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K, cudaStream_t s) {
    constexpr size_t smem = static_cast<size_t>(STAGES) *
                            (static_cast<size_t>(BM + BN) * 64u +
                             2u * static_cast<size_t>(BM + BN) * sizeof(float));
    auto* fn = i8_gemm_kgrp32_cat3_fused_kernel<BM, BN, WM, WN, STAGES, MIN_CTA>;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u || (MIN_CTA >= 4 && smem >= 16384u) || smem > 49152u) {
        static std::atomic<uint64_t> carve_dev_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((carve_dev_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (stream_is_capturing_fail_closed(s)) {
                    return false;
                }
                bool attr_ok = true;
                if constexpr (smem > 49152u) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(smem)) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (attr_ok &&
                    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                    attr_ok = false;
                }
                if (!attr_ok) (void) cudaGetLastError();
                if (attr_ok) {
                    carve_dev_mask.fetch_or(bit, std::memory_order_release);
                } else if constexpr (smem > 49152u) {
                    return false;
                }
            }
        } else if constexpr (smem > 49152u) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const int64_t grid_m = (T + BM - 1) / BM;
    const int64_t grid_n = (N1 / BN) + (N2 / BN) + ((N3 + BN - 1) / BN);
    const unsigned grid = static_cast<unsigned>(grid_m * grid_n);
    fn<<<grid, WM * WN * 32, smem, s>>>(X, sx, W1, sw1, W2, sw2, W3, sw3, Y1, Y2, Y3, T, N1, N2, N3, K);
    return cudaGetLastError() == cudaSuccess;
}

// =================================================================================================
// Opt-In Per-Device Persistent W8I8 K_GRP=32 Dense Weight Cache & Writer-Stamped X_i8 Reuse
// =================================================================================================

struct W8I8WeightEntry {
    const void* w_blocks = nullptr;
    int ggml_type = kTypeQ8_0;
    int64_t N = 0;
    int64_t K = 0;
    int kgrp = 32;
    uint8_t* dev_buf = nullptr;   // single allocation: [w_i8 (align256(N*K)) | sw (align256((K/kgrp)*N*4))]
    size_t wi8_off_sw = 0;
    size_t total_bytes = 0;
    uint64_t epoch = 0;
};

struct W8I8DevCache {
    std::mutex mu;
    std::vector<W8I8WeightEntry> weights;
    size_t bytes_used = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t x_hits = 0;
    bool logged = false;

    // Writer-stamped X_i8 activation cache (strictly active only when args.x_epoch != 0).
    uint8_t* x_buf = nullptr;
    size_t x_cap_bytes = 0;
    size_t x_sx_off = 0;
    const uint16_t* x_ptr = nullptr;
    int64_t x_T = 0;
    int64_t x_K = 0;
    int64_t x_ldx = 0;
    uint64_t x_epoch = 0;
    cudaStream_t x_stream = nullptr;
    bool x_has_stream = false;
    cudaEvent_t x_done_ev = nullptr;
    bool x_done_ev_valid = false;

    void clear_unlocked(int dev) noexcept {
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (cudaSetDevice(dev) == cudaSuccess) {
            (void) cudaDeviceSynchronize();
            for (auto& e : weights) {
                if (e.dev_buf != nullptr) (void) cudaFree(e.dev_buf);
            }
            if (x_buf != nullptr) {
                (void) cudaFree(x_buf);
                x_buf = nullptr;
                x_cap_bytes = 0;
            }
            if (x_done_ev != nullptr) {
                (void) cudaEventDestroy(x_done_ev);
                x_done_ev = nullptr;
            }
        }
        weights.clear();
        bytes_used = 0;
        x_ptr = nullptr;
        x_T = 0;
        x_K = 0;
        x_ldx = 0;
        x_epoch = 0;
        x_stream = nullptr;
        x_has_stream = false;
        x_done_ev_valid = false;
        if (had_dev && prev_dev >= 0 && prev_dev != dev) (void) cudaSetDevice(prev_dev);
        (void) cudaGetLastError();
    }
};

bool w8i8_sync_and_free_xbuf_locked(W8I8DevCache& dc, cudaStream_t s) noexcept {
    if (dc.x_buf == nullptr) return true;
    // Never pass a cached dc.x_stream back into CUDA (caller may have destroyed it); use
    // cudaDeviceSynchronize() on cross-stream resize and cudaStreamSynchronize(s) on same-stream.
    const cudaError_t se = (dc.x_has_stream && dc.x_stream != s)
        ? cudaDeviceSynchronize()
        : cudaStreamSynchronize(s);
    if (se != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    (void) cudaFree(dc.x_buf);
    (void) cudaGetLastError();
    dc.x_buf = nullptr;
    dc.x_cap_bytes = 0;
    dc.x_epoch = 0;
    dc.x_stream = nullptr;
    dc.x_has_stream = false;
    dc.x_done_ev_valid = false;
    return true;
}

bool w8i8_prepare_xbuf_overwrite_locked(W8I8DevCache& dc, cudaStream_t s, bool capturing) noexcept {
    if (dc.x_buf == nullptr) return false;
    if (dc.x_has_stream && dc.x_stream != s) {
        if (capturing) return false;
        // Prefer owned cudaEvent_t + cudaStreamWaitEvent (zero host stall, zero dangling-stream UAF).
        if (dc.x_done_ev != nullptr && dc.x_done_ev_valid) {
            if (cudaStreamWaitEvent(s, dc.x_done_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            return true;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

void w8i8_record_xbuf_stream_locked(W8I8DevCache& dc, cudaStream_t s, bool capturing) noexcept {
    dc.x_stream = s;
    dc.x_has_stream = true;
    if (capturing) {
        dc.x_done_ev_valid = false;
        return;
    }
    if (dc.x_done_ev == nullptr) {
        if (cudaEventCreateWithFlags(&dc.x_done_ev, cudaEventDisableTiming) != cudaSuccess) {
            dc.x_done_ev = nullptr;
            dc.x_done_ev_valid = false;
            (void) cudaGetLastError();
            return;
        }
    }
    if (cudaEventRecord(dc.x_done_ev, s) == cudaSuccess) {
        dc.x_done_ev_valid = true;
    } else {
        dc.x_done_ev_valid = false;
        (void) cudaGetLastError();
    }
}

struct ScopedW8I8XBufEvent {
    W8I8DevCache* dc = nullptr;
    cudaStream_t s = nullptr;
    bool capturing = false;
    bool active = false;

    ~ScopedW8I8XBufEvent() noexcept {
        if (active && dc != nullptr) {
            w8i8_record_xbuf_stream_locked(*dc, s, capturing);
        }
    }
};

W8I8DevCache& dev_cache_for(int dev) noexcept {
    static W8I8DevCache caches[kMaxDevs];
    return caches[dev];
}

int cached_device_cc(int dev) noexcept {
    static std::atomic<int> cc_by_dev[kMaxDevs]{};
    if (dev < 0 || dev >= kMaxDevs) return -1;
    int cc = cc_by_dev[dev].load(std::memory_order_acquire);
    if (cc <= 0) {
        int maj = 0, minr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cc = maj * 10 + minr;
            cc_by_dev[dev].store(cc, std::memory_order_release);
        } else {
            return -1;
        }
    }
    return cc;
}

}  // namespace

void gemm_w8i8_kgrp_cache_note_weight_mutation_agx() noexcept {
    strata::agx::bump_w8i8_kgrp_weight_epoch();
}

void gemm_w8i8_kgrp_cache_clear_agx() noexcept {
    for (int d = 0; d < kMaxDevs; ++d) {
        auto& dc = dev_cache_for(d);
        std::lock_guard<std::mutex> lk(dc.mu);
        if (!dc.weights.empty() || dc.x_buf != nullptr) {
            dc.clear_unlocked(d);
        }
    }
}

AgxW8I8KgrpCacheStats gemm_w8i8_kgrp_cache_stats_agx(int dev) noexcept {
    AgxW8I8KgrpCacheStats out{};
    if (dev >= 0 && dev < kMaxDevs) {
        auto& dc = dev_cache_for(dev);
        std::lock_guard<std::mutex> lk(dc.mu);
        out.entries = dc.weights.size();
        out.bytes_used = dc.bytes_used;
        out.weight_hits = dc.hits;
        out.weight_misses = dc.misses;
        out.x_hits = dc.x_hits;
    } else if (dev < 0) {
        for (int d = 0; d < kMaxDevs; ++d) {
            auto& dc = dev_cache_for(d);
            std::lock_guard<std::mutex> lk(dc.mu);
            out.entries += dc.weights.size();
            out.bytes_used += dc.bytes_used;
            out.weight_hits += dc.hits;
            out.weight_misses += dc.misses;
            out.x_hits += dc.x_hits;
        }
    }
    return out;
}

bool gemm_q8_0_kgrp32_f16x_agx(const uint16_t* x_f16, const void* w_q8_0, float* y_f32,
                               int64_t T, int64_t N, int64_t K, float beta,
                               void* scratch, size_t scratch_bytes, void* stream) noexcept {
    if (x_f16 == nullptr || w_q8_0 == nullptr || y_f32 == nullptr || scratch == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(y_f32) & 7u) != 0u) return false;
    if (strata::kernels::native_q8_0_is_inplace(w_q8_0)) return false;
    if (T <= 0 || N <= 0 || K <= 0 || (K & 63) != 0 || (N & 1) != 0) return false;
    const size_t xi8_b = align256(static_cast<size_t>(T) * K);
    const size_t wi8_b = align256(static_cast<size_t>(N) * K);
    const size_t sx_b  = align256(static_cast<size_t>(K / 32) * T * sizeof(float));
    const size_t sw_b  = align256(static_cast<size_t>(K / 32) * N * sizeof(float));
    if (scratch_bytes < xi8_b + wi8_b + sx_b + sw_b) return false;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    int8_t* x_i8 = reinterpret_cast<int8_t*>(p);
    int8_t* w_i8 = reinterpret_cast<int8_t*>(p + xi8_b);
    float* sx = reinterpret_cast<float*>(p + xi8_b + wi8_b);
    float* sw = reinterpret_cast<float*>(p + xi8_b + wi8_b + sx_b);

    int dev = -1;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs);
    const bool sm86_4cta = got_dev && strata::agx::prefill_env().sm86_tile_spec && (cached_device_cc(dev) == 86);
    const bool l2_adaptive = pf_kgrp32_l2_adaptive_enabled();
    const bool coalesced_quant = pf_kgrp32_coalesced_quant_enabled();
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned wb = static_cast<unsigned>((N * (K >> 5) + 63) / 64);
    launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(x_f16), x_i8, sx, T, K, K,
                                  coalesced_quant, got_dev ? dev : -1, s);
    q8_0_unpack_kgrp32_kernel<<<wb, 256, 0, s>>>(static_cast<const uint8_t*>(w_q8_0), w_i8, sw, N, K);
    return dispatch_kgrp_gemm<32>(x_i8, w_i8, sx, sw, y_f32, T, N, K, N, beta, s, sm86_4cta,
                                  (l2_adaptive && got_dev) ? dev : -1);
}

bool gemm_f16_kgrp128_agx(const uint16_t* x_f16, const uint16_t* w_f16, float* y_f32,
                          int64_t T, int64_t N, int64_t K, float beta,
                          void* scratch, size_t scratch_bytes, void* stream) noexcept {
    if (x_f16 == nullptr || w_f16 == nullptr || y_f32 == nullptr || scratch == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(y_f32) & 7u) != 0u) return false;
    if (T <= 0 || N <= 0 || K <= 0 || (K & 127) != 0 || (N & 1) != 0) return false;
    const size_t xi8_b = align256(static_cast<size_t>(T) * K);
    const size_t wi8_b = align256(static_cast<size_t>(N) * K);
    const size_t sx_b  = align256(static_cast<size_t>(K / 128) * T * sizeof(float));
    const size_t sw_b  = align256(static_cast<size_t>(K / 128) * N * sizeof(float));
    if (scratch_bytes < xi8_b + wi8_b + sx_b + sw_b) return false;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    int8_t* x_i8 = reinterpret_cast<int8_t*>(p);
    int8_t* w_i8 = reinterpret_cast<int8_t*>(p + xi8_b);
    float* sx = reinterpret_cast<float*>(p + xi8_b + wi8_b);
    float* sw = reinterpret_cast<float*>(p + xi8_b + wi8_b + sx_b);

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned xb = static_cast<unsigned>((T * (K >> 7) + 15) / 16);
    const unsigned wb = static_cast<unsigned>((N * (K >> 7) + 15) / 16);
    f16_per_kgrp128_quantize_i8_kernel<<<xb, 256, 0, s>>>(reinterpret_cast<const half*>(x_f16), x_i8, sx, T, K, K);
    f16_per_kgrp128_quantize_i8_kernel<<<wb, 256, 0, s>>>(reinterpret_cast<const half*>(w_f16), w_i8, sw, N, K, K);
    return dispatch_kgrp_gemm<128>(x_i8, w_i8, sx, sw, y_f32, T, N, K, N, beta, s);
}

// =================================================================================================
// prefill-opt Part B: Fused Per-Row W8A8 -> BF16 IMMA.16832 GEMM (0 Inner Rescales, Coalesced STG.128)
// Kills 25.38 GB/L CUDA R_32I round-trip on m.qkv / m.z while writing directly into lower half.
//   sm_89: 128x128x64, WM=2, WN=4, STAGES=3 -> 49,152 B (48 KiB) -> 2 CTAs/SM, ~104 GPRs, 0 B ptxas reg-spills.
//   sm_86:  64x128x64, WM=2, WN=4, STAGES=3 -> 36,864 B (36 KiB) -> 2 CTAs/SM,  ~72 GPRs, 0 B ptxas reg-spills.
// =================================================================================================
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_perrow_bf16_out_agx_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ x_sc,
    const float* __restrict__ w_sc,
    uint16_t* __restrict__ Y_bf16,
    int64_t T, int64_t N, int64_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;
    constexpr int EP_STRIDE = BN + 8;  // bank-conflict-free BF16 staging stride

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;
    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    int32_t acc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
        }
    }

    const int kbt = K32 / BK;
    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gm = m0 + r;
            const uint32_t dst = stage_a + i8_smem_swizzle_off(r, ld_chunk);
            const int sb = (gm < T32) ? 16 : 0;
            const int8_t* src = X + static_cast<int64_t>(gm < T32 ? gm : 0) * K + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb));
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gn = n0 + r;
            const uint32_t dst = stage_b + i8_smem_swizzle_off(r, ld_chunk);
            const int sb = (gn < N32) ? 16 : 0;
            const int8_t* src = W + static_cast<int64_t>(gn < N32 ? gn : 0) * K + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int preload = (kbt < (STAGES - 1)) ? kbt : (STAGES - 1);
    for (int s = 0; s < preload; ++s) issue_stage(s, s);

    const int a_lane_row = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_row = (lane & 7) | ((lane & 16) >> 1);
    const int b_lane_c = (lane >> 3) & 1;
    const int group_id_lane = lane >> 2;
    const int thread_in_grp = lane & 3;

    for (int kb = 0; kb < kbt; ++kb) {
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);

        const int pending = (next_kb < kbt) ? (STAGES - 1) : ((kbt - 1) - kb);
        if (pending == 0) asm volatile("cp.async.wait_group 0;\n");
        else if (pending == 1) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 2;\n");
        __syncthreads();

        const int stage = kb % STAGES;
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + i8_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + i8_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(acc[mi][ni0][0]), "+r"(acc[mi][ni0][1]),
                          "+r"(acc[mi][ni0][2]), "+r"(acc[mi][ni0][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[0]), "r"(b_frag[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(acc[mi][ni1][0]), "+r"(acc[mi][ni1][1]),
                          "+r"(acc[mi][ni1][2]), "+r"(acc[mi][ni1][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[2]), "r"(b_frag[3]));
                }
            }
        }
        __syncthreads();
    }

    // Coalesced STG.128 BF16 epilogue via SMEM staging (reuse smem_raw: BM * (BN+8) * 2 <= STAGES*(BM+BN)*64).
    uint16_t* s_out = reinterpret_cast<uint16_t*>(smem_raw);
    float xs0[WM_TILES], xs1[WM_TILES];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = m0 + warp_m0 + mi * 16 + group_id_lane;
        const int r1 = r0 + 8;
        xs0[mi] = (r0 < T32) ? __ldg(&x_sc[r0]) : 0.0f;
        xs1[mi] = (r1 < T32) ? __ldg(&x_sc[r1]) : 0.0f;
    }
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int lc = warp_n0 + ni * 8 + thread_in_grp * 2;
        const int gc = n0 + lc;
        const float ws0 = (gc < N32) ? __ldg(&w_sc[gc]) : 0.0f;
        const float ws1 = (gc + 1 < N32) ? __ldg(&w_sc[gc + 1]) : 0.0f;
#pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int lr0 = warp_m0 + mi * 16 + group_id_lane;
            const int lr1 = lr0 + 8;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                static_cast<float>(acc[mi][ni][0]) * ws0 * xs0[mi],
                static_cast<float>(acc[mi][ni][1]) * ws1 * xs0[mi]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                static_cast<float>(acc[mi][ni][2]) * ws0 * xs1[mi],
                static_cast<float>(acc[mi][ni][3]) * ws1 * xs1[mi]);
            *reinterpret_cast<uint32_t*>(&s_out[lr0 * EP_STRIDE + lc]) = *reinterpret_cast<const uint32_t*>(&b0);
            *reinterpret_cast<uint32_t*>(&s_out[lr1 * EP_STRIDE + lc]) = *reinterpret_cast<const uint32_t*>(&b1);
        }
    }
    __syncthreads();

    constexpr int kVecCols = BN / 8;  // 16 for BN=128, 8 for BN=64
    constexpr int kTotalVecs = BM * kVecCols;
#pragma unroll
    for (int idx = tid; idx < kTotalVecs; idx += NT) {
        const int lr = idx / kVecCols;
        const int lc = (idx - lr * kVecCols) << 3;
        const int gm = m0 + lr;
        const int gn = n0 + lc;
        if (gm < T32 && gn < N32) {
            *reinterpret_cast<uint4*>(Y_bf16 + static_cast<int64_t>(gm) * N + gn) =
                *reinterpret_cast<const uint4*>(&s_out[lr * EP_STRIDE + lc]);
        }
    }
#else
    (void) X; (void) W; (void) x_sc; (void) w_sc; (void) Y_bf16; (void) T; (void) N; (void) K;
#endif
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA>
bool launch_perrow_bf16_tile(const int8_t* X, const int8_t* W, const float* x_sc, const float* w_sc,
                             uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K, cudaStream_t s) {
    constexpr size_t smem = static_cast<size_t>(STAGES) * static_cast<size_t>(BM + BN) * 64u;
    auto* fn = i8_gemm_perrow_bf16_out_agx_kernel<BM, BN, WM, WN, STAGES, MIN_CTA>;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u) {
        static std::atomic<uint64_t> carve_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((carve_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (stream_is_capturing_fail_closed(s)) {
                    return false;
                }
                const bool carve_ok = (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                            cudaSharedmemCarveoutMaxShared) == cudaSuccess);
                if (!carve_ok) (void) cudaGetLastError();
                if (carve_ok) carve_mask.fetch_or(bit, std::memory_order_release);
            }
        }
    }
    const unsigned grid = static_cast<unsigned>(((T + BM - 1) / BM) * ((N + BN - 1) / BN));
    fn<<<grid, WM * WN * 32, smem, s>>>(X, W, x_sc, w_sc, Y_bf16, T, N, K);
    return cudaGetLastError() == cudaSuccess;
}

bool try_gemm_w8a8_bf16_out_agx(const int8_t* x_i8, const float* x_sc,
                                const int8_t* w_i8, const float* w_sc,
                                uint16_t* y_bf16, int64_t T, int64_t N, int64_t K,
                                void* stream) noexcept {
    if (!x_i8 || !x_sc || !w_i8 || !w_sc || !y_bf16) return false;
    if (T < 16 || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) != 0u) return false;
    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs);
    const int cc = got_dev ? cached_device_cc(dev) : 80;
    if (cc < 80) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (cc >= 89 && T >= 128 && N >= 128) {
        return launch_perrow_bf16_tile<128, 128, 2, 4, 3, 2>(x_i8, w_i8, x_sc, w_sc, y_bf16, T, N, K, s);
    }
    if (T >= 64 && N >= 128) {
        return launch_perrow_bf16_tile<64, 128, 2, 4, 3, 2>(x_i8, w_i8, x_sc, w_sc, y_bf16, T, N, K, s);
    }
    return launch_perrow_bf16_tile<32, 64, 2, 2, 3, 4>(x_i8, w_i8, x_sc, w_sc, y_bf16, T, N, K, s);
}

bool try_gemm_w8i8_kgrp_agx(const AgxW8I8KgrpArgs& args) noexcept {
    const auto& e = strata::agx::env();
    const int kgrp = e.pf_w8i8_kgrp;
    const bool kgrp128 = e.gdn_kgrp128 || kgrp == 2 || kgrp == 128;
    const bool shexp = e.pf_shexp_imma;
    const auto& penv = strata::agx::prefill_env();
    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess) && (dev >= 0) && (dev < kMaxDevs);
    const int dev_cc = got_dev ? cached_device_cc(dev) : 80;
    const bool k128_out_sm89 = (dev_cc >= 89) && penv.pf_kgrp128_out_sm89 && args.K == 4096 && args.N == 2048 && args.T >= 16;
    if (kgrp <= 0 && !shexp && !kgrp128 && penv.pf_w8i8_kgrp_cache_mib <= 0 && !k128_out_sm89) return false;

    // prefill-opt Part C: Boot-time pre-quantized K_GRP=128 ssm_out/attn_output on sm_89 (4096 -> 2048)
    // with 128x128 48 KiB 3-stage IMMA and optional pre-quantized GDN Last-Tile-Wins X_i8 hit.
    if (k128_out_sm89 && got_dev && args.w_blocks != nullptr && args.y_f32 != nullptr) {
        const int8_t* w_i8_boot = nullptr;
        const float* sw_boot = nullptr;
        if (pf_hc_k256_lookup_k128_out_agx(dev, args.w_blocks, args.ggml_type, args.N, args.K, w_i8_boot, sw_boot)) {
            const int8_t* x_i8_pre = nullptr;
            const float* sx_pre = nullptr;
            if (args.x_f16 != nullptr &&
                pf_gdn_kgrp128_consume_x_slot_agx(dev, args.x_f16, args.T, args.K, args.stream, x_i8_pre, sx_pre)) {
                if (gdn_kgrp128_imma_x_w_prequant_agx(x_i8_pre, sx_pre, w_i8_boot, sw_boot, args.y_f32,
                                                      args.T, args.N, args.K, args.ldy, args.beta, args.stream)) {
                    return true;
                }
            }
            if (args.scratch != nullptr &&
                try_gdn_ssm_out_kgrp128_imma_prequant_agx(
                    args.x_f16, args.x_bf16, w_i8_boot, sw_boot, args.y_f32,
                    args.T, args.N, args.K, args.ldx, args.ldy, args.beta,
                    args.scratch, args.scratch_bytes, args.stream)) {
                return true;
            }
        }
    }
    // Distinguish BF16-only activation buffers (`x_bf16 == x_f16`, e.g. GDN/QSA BF16OUT) from
    // dual-view HC buffers (`x_f16 = m.mixed_h`, `x_bf16 = m.mixed_bf`, distinct valid FP16).
    const bool x_is_bf16_only = (args.x_bf16 != nullptr && args.x_bf16 == args.x_f16);
    // On Ada sm_89+, upstream STRATA_PF_GEMM_W8A8=1 uses cuBLASLt INT8 TC with persistent weight cache
    // + shared X_i8. Yield cleanly whenever upstream W8A8 will accept the call (FP16 x, beta == 0,
    // unpadded ldx == K, aligned dims/pointers), BEFORE checking K_GRP=128 or K_GRP=32 so Ada W8A8
    // is never stolen while Ampere sm_86, BF16-only x, padded ldx (ssm_out/attn_output), beta != 0,
    // or STRATA_PF_W8I8_KGRP_FORCE_SM89=1 proceed.
    if (!x_is_bf16_only && !penv.pf_w8i8_kgrp_force_sm89 && penv.pf_gemm_w8a8_on && got_dev) {
        const bool w8a8_eligible =
            args.beta == 0.0f &&
            args.T >= 16 && args.N > 0 && args.K > 0 &&
            (args.N & 3) == 0 && (args.K & 3) == 0 &&
            (args.ldx == 0 || args.ldx == args.K) &&
            (args.ldy <= 0 || (args.ldy & 3) == 0) &&
            args.scratch != nullptr &&
            (((reinterpret_cast<uintptr_t>(args.x_f16) |
               reinterpret_cast<uintptr_t>(args.y_f32) |
               reinterpret_cast<uintptr_t>(args.scratch)) & 15u) == 0u);
        if (w8a8_eligible && cached_device_cc(dev) >= 89) return false;
    }

    // K_GRP=128 single-head INT8 TC for GDN ssm_out / QSA attn_output (exact 1 GDN head S=128),
    // with persistent per-device (W_i8 + sw) caching in dev_cache_for(dev) for Ampere sm_86.
    if (kgrp128 && args.K >= 128 && args.K >= args.N && (args.K & 127) == 0 && (args.N & 1) == 0 &&
        args.T >= 16 && args.w_blocks != nullptr && args.y_f32 != nullptr && args.scratch != nullptr) {
        const size_t cache_budget_bytes =
            (penv.pf_w8i8_kgrp_cache_mib > 0) ? (static_cast<size_t>(penv.pf_w8i8_kgrp_cache_mib) << 20) : 0u;
        if (cache_budget_bytes > 0u && got_dev) {
            const size_t reserve_bytes = static_cast<size_t>(std::max<int64_t>(600, penv.pf_w8i8_kgrp_reserve_mib)) << 20;
            const size_t wf16_b = align256(static_cast<size_t>(args.N) * static_cast<size_t>(args.K) * sizeof(uint16_t));
            const size_t wi8_b  = align256(static_cast<size_t>(args.N) * static_cast<size_t>(args.K));
            const size_t sw_b   = align256(static_cast<size_t>(args.K >> 7) * static_cast<size_t>(args.N) * sizeof(float));
            const uint64_t cur_w_epoch = strata::agx::w8i8_kgrp_weight_epoch();
            auto& dc = dev_cache_for(dev);
            std::lock_guard<std::mutex> lk(dc.mu);
            int8_t* w_i8 = nullptr;
            float* sw = nullptr;
            size_t ent_idx = dc.weights.size();
            bool need_quant = false;
            constexpr uint64_t kInvalidEpoch = ~uint64_t(0);
            for (size_t i = 0; i < dc.weights.size(); ++i) {
                auto& ent = dc.weights[i];
                if (ent.w_blocks == args.w_blocks && ent.ggml_type == args.ggml_type &&
                    ent.N == args.N && ent.K == args.K && ent.kgrp == 128) {
                    ent_idx = i;
                    w_i8 = reinterpret_cast<int8_t*>(ent.dev_buf);
                    sw   = reinterpret_cast<float*>(ent.dev_buf + ent.wi8_off_sw);
                    if (ent.epoch != kInvalidEpoch && ent.epoch == cur_w_epoch) {
                        ++dc.hits;
                    } else {
                        need_quant = true;
                        ++dc.misses;
                    }
                    break;
                }
            }
            const bool capturing = stream_is_capturing_fail_closed(static_cast<cudaStream_t>(args.stream));
            if (w_i8 == nullptr && !capturing && args.scratch_bytes >= wf16_b) {
                const size_t entry_bytes = wi8_b + sw_b;
                if (dc.bytes_used + entry_bytes <= cache_budget_bytes) {
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= entry_bytes + reserve_bytes) {
                        uint8_t* buf = nullptr;
                        if (cudaMalloc(&buf, entry_bytes) == cudaSuccess && buf != nullptr) {
                            W8I8WeightEntry ne{};
                            ne.w_blocks    = args.w_blocks;
                            ne.ggml_type   = args.ggml_type;
                            ne.N           = args.N;
                            ne.K           = args.K;
                            ne.kgrp        = 128;
                            ne.dev_buf     = buf;
                            ne.wi8_off_sw  = wi8_b;
                            ne.total_bytes = entry_bytes;
                            ne.epoch       = kInvalidEpoch;  // stamped only after quant succeeds
                            ent_idx = dc.weights.size();
                            dc.weights.push_back(ne);
                            dc.bytes_used += entry_bytes;
                            w_i8 = reinterpret_cast<int8_t*>(buf);
                            sw   = reinterpret_cast<float*>(buf + wi8_b);
                            need_quant = true;
                            ++dc.misses;
                        } else {
                            (void) cudaGetLastError();
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
            if (w_i8 != nullptr && sw != nullptr && ent_idx < dc.weights.size()) {
                bool quant_ok = true;
                if (need_quant) {
                    if (args.scratch_bytes < wf16_b) {
                        quant_ok = false;
                    } else {
                        uint16_t* w_f16 = reinterpret_cast<uint16_t*>(args.scratch);
                        strata::kernels::dequant_f16(args.ggml_type, args.w_blocks, 0, args.N, args.K, w_f16, args.stream);
                        if (cudaGetLastError() != cudaSuccess) {
                            quant_ok = false;
                        } else {
                            quant_ok = gdn_kgrp128_quantize_w_f16_agx(w_f16, w_i8, sw, args.N, args.K, args.stream);
                            if (quant_ok) {
                                dc.weights[ent_idx].epoch = cur_w_epoch;
                            }
                        }
                    }
                }
                if (quant_ok && try_gdn_ssm_out_kgrp128_imma_prequant_agx(
                        args.x_f16, args.x_bf16, w_i8, sw, args.y_f32,
                        args.T, args.N, args.K, args.ldx, args.ldy, args.beta,
                        args.scratch, args.scratch_bytes, args.stream)) {
                    return true;
                }
            }
        }
        if (try_gdn_ssm_out_kgrp128_imma_agx(
                args.ggml_type, args.x_f16, args.x_bf16, args.w_blocks, args.y_f32,
                args.T, args.N, args.K, args.ldx, args.ldy, args.beta,
                args.scratch, args.scratch_bytes, args.stream)) {
            return true;
        }
    }
    if (x_is_bf16_only) return false;
    if (kgrp <= 0 && !shexp && penv.pf_w8i8_kgrp_cache_mib <= 0) return false;

    const bool is_q8_0 = (args.ggml_type == kTypeQ8_0);
    const bool allow_cached_dequant = !is_q8_0 && (penv.pf_w8i8_kgrp_cache_mib > 0) &&
                                      strata::kernels::dequant_bf16_supported(args.ggml_type);
    if (!is_q8_0 && !allow_cached_dequant) return false;
    if (args.x_f16 == nullptr || args.w_blocks == nullptr || args.y_f32 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(args.y_f32) & 7u) != 0u) return false;
    if (is_q8_0 && strata::kernels::native_q8_0_is_inplace(args.w_blocks)) return false;
    if (args.T < 16 || args.N <= 0 || args.K <= 0 || (args.K & 63) != 0 || (args.N & 1) != 0) return false;
    const int64_t eff_ldx = (args.ldx > 0) ? args.ldx : args.K;
    const int64_t eff_ldy = (args.ldy > 0) ? args.ldy : args.N;
    if (eff_ldx < args.K || eff_ldy < args.N || (eff_ldy & 1) != 0) return false;

    const size_t xi8_b = align256(static_cast<size_t>(args.T) * args.K);
    const size_t sx_b  = align256(static_cast<size_t>(args.K / 32) * args.T * sizeof(float));
    const size_t wi8_b = align256(static_cast<size_t>(args.N) * args.K);
    const size_t sw_b  = align256(static_cast<size_t>(args.K / 32) * args.N * sizeof(float));
    const size_t wf16_b = align256(static_cast<size_t>(args.N) * static_cast<size_t>(args.K) * sizeof(uint16_t));
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);

    // Persistent unpacked W8I8 K_GRP=32 dense weight cache (explicit STRATA_PF_W8I8_KGRP_CACHE_MIB,
    // reserve floor >=600 MiB) + writer-stamped X_i8 reuse (active whenever args.x_epoch != 0).
    const int64_t eff_cache_mib = penv.pf_w8i8_kgrp_cache_mib;
    const size_t cache_budget_bytes =
        (eff_cache_mib > 0) ? (static_cast<size_t>(eff_cache_mib) << 20) : 0u;
    if (got_dev && (cache_budget_bytes > 0u || args.x_epoch != 0u)) {
        const int64_t eff_rsv_mib = std::max<int64_t>(600, penv.pf_w8i8_kgrp_reserve_mib);
        const size_t reserve_bytes = static_cast<size_t>(eff_rsv_mib) << 20;
        const uint64_t cur_w_epoch = strata::agx::w8i8_kgrp_weight_epoch();
        constexpr uint64_t kInvalidEpoch = ~uint64_t(0);
        const bool capturing = stream_is_capturing_fail_closed(s);
        auto& dc = dev_cache_for(dev);
        std::lock_guard<std::mutex> lk(dc.mu);

        if (!dc.logged && cache_budget_bytes > 0u) {
            dc.logged = true;
            std::fprintf(stderr,
                         "strata-agx prefill: persistent W8I8 K_GRP=32 dense weight cache + X_i8 reuse active "
                         "(dev=%d, budget=%lld MiB, reserve=%lld MiB)\n",
                         dev, static_cast<long long>(eff_cache_mib),
                         static_cast<long long>(eff_rsv_mib));
        }

        // 1. Resolve W (persistent cache hit, LoRA-epoch in-place refresh, new cache alloc, or scratch unpack).
        int8_t* w_i8 = nullptr;
        float* sw = nullptr;
        size_t ent_idx = dc.weights.size();
        bool need_w_unpack = false;
        if (cache_budget_bytes > 0u) {
            for (size_t i = 0; i < dc.weights.size(); ++i) {
                auto& e = dc.weights[i];
                if (e.w_blocks == args.w_blocks && e.ggml_type == args.ggml_type &&
                    e.N == args.N && e.K == args.K && e.kgrp == 32) {
                    ent_idx = i;
                    w_i8 = reinterpret_cast<int8_t*>(e.dev_buf);
                    sw = reinterpret_cast<float*>(e.dev_buf + e.wi8_off_sw);
                    if (e.epoch != kInvalidEpoch && e.epoch == cur_w_epoch) {
                        ++dc.hits;
                    } else {
                        need_w_unpack = true;
                        ++dc.misses;
                    }
                    break;
                }
            }
            if (w_i8 == nullptr && !capturing) {
                const size_t entry_bytes = wi8_b + sw_b;
                if (dc.bytes_used + entry_bytes <= cache_budget_bytes) {
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                        free_b >= entry_bytes + reserve_bytes) {
                        uint8_t* buf = nullptr;
                        if (cudaMalloc(&buf, entry_bytes) == cudaSuccess && buf != nullptr) {
                            W8I8WeightEntry ne{};
                            ne.w_blocks = args.w_blocks;
                            ne.ggml_type = args.ggml_type;
                            ne.N = args.N;
                            ne.K = args.K;
                            ne.kgrp = 32;
                            ne.dev_buf = buf;
                            ne.wi8_off_sw = wi8_b;
                            ne.total_bytes = entry_bytes;
                            ne.epoch = kInvalidEpoch;  // stamped only after unpack/quant succeeds
                            ent_idx = dc.weights.size();
                            dc.weights.push_back(ne);
                            dc.bytes_used += entry_bytes;
                            w_i8 = reinterpret_cast<int8_t*>(buf);
                            sw = reinterpret_cast<float*>(buf + wi8_b);
                            need_w_unpack = true;
                            ++dc.misses;
                        } else {
                            (void) cudaGetLastError();
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }

        // Non-Q8_0 weights require persistent W_i8 cache + caller scratch for one-time dequant->K_GRP=32 quantize.
        const bool l2_adaptive = pf_kgrp32_l2_adaptive_enabled();
        const bool coalesced_quant = pf_kgrp32_coalesced_quant_enabled();
        if (!is_q8_0) {
            if (w_i8 == nullptr || sw == nullptr || ent_idx >= dc.weights.size()) return false;
            if (need_w_unpack) {
                if (args.scratch == nullptr || args.scratch_bytes < wf16_b) return false;
                uint16_t* w_f16 = reinterpret_cast<uint16_t*>(args.scratch);
                strata::kernels::dequant_f16(args.ggml_type, args.w_blocks, 0, args.N, args.K, w_f16, args.stream);
                if (cudaGetLastError() != cudaSuccess) return false;
                launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(w_f16), w_i8, sw,
                                              args.N, args.K, args.K, coalesced_quant, dev, s);
                if (cudaGetLastError() != cudaSuccess) return false;
                dc.weights[ent_idx].epoch = cur_w_epoch;
                need_w_unpack = false;
            }
        }

        // 2. Resolve X_i8 (writer-stamped reuse when args.x_epoch != 0, else scratch quantize).
        int8_t* x_i8 = nullptr;
        float* sx = nullptr;
        bool need_x_quant = true;
        bool stamp_x_cache = false;
        const size_t x_need = xi8_b + sx_b;
        constexpr size_t kMaxXCacheBytes = size_t(48) << 20;
        if (args.x_epoch != 0u && x_need <= kMaxXCacheBytes) {
            const bool x_hit = (dc.x_buf != nullptr && dc.x_epoch == args.x_epoch &&
                                dc.x_ptr == args.x_f16 && dc.x_T == args.T &&
                                dc.x_K == args.K && dc.x_ldx == eff_ldx &&
                                dc.x_has_stream && dc.x_stream == s);
            if (x_hit) {
                x_i8 = reinterpret_cast<int8_t*>(dc.x_buf);
                sx = reinterpret_cast<float*>(dc.x_buf + dc.x_sx_off);
                need_x_quant = false;
                ++dc.x_hits;
            } else {
                if (x_need > dc.x_cap_bytes && !capturing) {
                    size_t free_b = 0, total_b = 0;
                    const size_t alloc = (x_need + 65535u) & ~size_t(65535u);
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                        free_b + dc.x_cap_bytes >= alloc + reserve_bytes) {
                        if (w8i8_sync_and_free_xbuf_locked(dc, s)) {
                            if (cudaMalloc(&dc.x_buf, alloc) == cudaSuccess) {
                                dc.x_cap_bytes = alloc;
                            } else {
                                (void) cudaGetLastError();
                            }
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (dc.x_buf != nullptr && dc.x_cap_bytes >= x_need &&
                    w8i8_prepare_xbuf_overwrite_locked(dc, s, capturing)) {
                    x_i8 = reinterpret_cast<int8_t*>(dc.x_buf);
                    sx = reinterpret_cast<float*>(dc.x_buf + xi8_b);
                    stamp_x_cache = true;  // stamp dc.x_* only after quantize launches cleanly
                }
            }
        }

        // 3. Fall back to caller scratch for any uncached buffer (X and/or Q8_0 W).
        uint8_t* scr_p = static_cast<uint8_t*>(args.scratch);
        size_t scr_rem = args.scratch_bytes;
        if (x_i8 == nullptr) {
            if (scr_p == nullptr || scr_rem < x_need) return false;
            x_i8 = reinterpret_cast<int8_t*>(scr_p);
            sx = reinterpret_cast<float*>(scr_p + xi8_b);
            scr_p += x_need;
            scr_rem -= x_need;
        }
        if (w_i8 == nullptr) {
            if (!is_q8_0 || scr_p == nullptr || scr_rem < wi8_b + sw_b) return false;
            w_i8 = reinterpret_cast<int8_t*>(scr_p);
            sw = reinterpret_cast<float*>(scr_p + wi8_b);
            need_w_unpack = true;
            ++dc.misses;
        }

        ScopedW8I8XBufEvent xbuf_ev_guard{&dc, s, capturing, (!need_x_quant)};
        if (need_x_quant) {
            if (stamp_x_cache) {
                dc.x_epoch = 0;  // invalidate prior contents before overwriting dc.x_buf
                xbuf_ev_guard.active = true;
            }
            launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(args.x_f16), x_i8, sx,
                                          args.T, args.K, eff_ldx, coalesced_quant, dev, s);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (stamp_x_cache) {
                dc.x_sx_off = xi8_b;
                dc.x_ptr = args.x_f16;
                dc.x_T = args.T;
                dc.x_K = args.K;
                dc.x_ldx = eff_ldx;
                dc.x_epoch = args.x_epoch;
                dc.x_stream = s;
                dc.x_has_stream = true;
            }
        }
        if (need_w_unpack) {
            const unsigned wb = static_cast<unsigned>((args.N * (args.K >> 5) + 63) / 64);
            q8_0_unpack_kgrp32_kernel<<<wb, 256, 0, s>>>(
                static_cast<const uint8_t*>(args.w_blocks), w_i8, sw, args.N, args.K);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (ent_idx < dc.weights.size()) {
                dc.weights[ent_idx].epoch = cur_w_epoch;
            }
        }
        const bool sm86_4cta = penv.sm86_tile_spec && (cached_device_cc(dev) == 86);
        return dispatch_kgrp_gemm<32>(x_i8, w_i8, sx, sw, args.y_f32, args.T, args.N, args.K,
                                      eff_ldy, args.beta, s, sm86_4cta, l2_adaptive ? dev : -1);
    }

    if (!is_q8_0 || eff_ldx != args.K || eff_ldy != args.N) return false;
    return gemm_q8_0_kgrp32_f16x_agx(args.x_f16, args.w_blocks, args.y_f32,
                                     args.T, args.N, args.K, args.beta,
                                     args.scratch, args.scratch_bytes, args.stream);
}

bool try_gemm_w8i8_kgrp32_cat2_agx(const AgxW8I8KgrpCat2Args& args) noexcept {
    const auto& e = strata::agx::env();
    const auto& penv = strata::agx::prefill_env();
    if (e.pf_w8i8_kgrp <= 0 && !e.pf_shexp_imma && penv.pf_w8i8_kgrp_cache_mib <= 0) return false;

    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess) && (dev >= 0) && (dev < kMaxDevs);
    if (!got_dev) return false;
    const int dev_cc = cached_device_cc(dev);
    if (dev_cc < 80) return false;

    // Match try_gemm_w8i8_kgrp_agx Ada yield rule: on sm_89 with W8A8 enabled (and not forced to K_GRP),
    // yield to W8A8 cat2 cleanly.
    const bool ada_w8a8_yield = (!penv.pf_w8i8_kgrp_force_sm89 && penv.pf_gemm_w8a8_on && dev_cc >= 89);
    if (ada_w8a8_yield) {
        const bool w8a8_ok =
            args.T >= 16 && args.N1 > 0 && args.N2 > 0 && args.K > 0 &&
            (args.N1 & 3) == 0 && (args.N2 & 3) == 0 && (args.K & 3) == 0 &&
            args.scratch != nullptr &&
            (((reinterpret_cast<uintptr_t>(args.x_f16) |
               reinterpret_cast<uintptr_t>(args.y1_f32) |
               reinterpret_cast<uintptr_t>(args.y2_f32) |
               reinterpret_cast<uintptr_t>(args.scratch)) & 15u) == 0u);
        if (w8a8_ok) return false;
    }

    auto note_kgrp_bp = [&](const char* reason) {
        if (penv.pf_gdn_qkvz_cat2 && !ada_w8a8_yield) {
            pf_gdn_qkvz_cat2_note_bypass_agx(reason);
        }
    };

    if (args.x_f16 == nullptr || args.w1_blocks == nullptr || args.w2_blocks == nullptr ||
        args.y1_f32 == nullptr || args.y2_f32 == nullptr) {
        note_kgrp_bp("kgrp32_null_ptrs");
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(args.y1_f32) | reinterpret_cast<uintptr_t>(args.y2_f32)) & 7u) != 0u) {
        note_kgrp_bp("kgrp32_unaligned_y");
        return false;
    }
    const bool is_q8_1 = (args.t1 == kTypeQ8_0);
    const bool is_q8_2 = (args.t2 == kTypeQ8_0);
    const bool allow_dq1 = !is_q8_1 && (penv.pf_w8i8_kgrp_cache_mib > 0) &&
                           strata::kernels::dequant_bf16_supported(args.t1);
    const bool allow_dq2 = !is_q8_2 && (penv.pf_w8i8_kgrp_cache_mib > 0) &&
                           strata::kernels::dequant_bf16_supported(args.t2);
    if ((!is_q8_1 && !allow_dq1) || (!is_q8_2 && !allow_dq2)) {
        note_kgrp_bp("kgrp32_unsupported_weight_type");
        return false;
    }
    if ((is_q8_1 && strata::kernels::native_q8_0_is_inplace(args.w1_blocks)) ||
        (is_q8_2 && strata::kernels::native_q8_0_is_inplace(args.w2_blocks))) {
        note_kgrp_bp("kgrp32_q8_0_inplace");
        return false;
    }
    if (args.T < 128) {
        note_kgrp_bp("T_lt_128");
        return false;
    }
    if (args.N1 <= 0 || args.N2 <= 0 || args.K <= 0 ||
        (args.K & 63) != 0 || (args.N1 & 63) != 0 || (args.N2 & 1) != 0) {
        note_kgrp_bp("kgrp32_invalid_dims");
        return false;
    }

    // Match dispatch_kgrp_gemm<32> tile buckets exactly so separate vs fused K_GRP=32 is 0-ULP bit-exact.
    enum class TileKind { kNone, k64x128, k64x64, k32x64 };
    TileKind tk = TileKind::kNone;
    if (args.T >= 64 && args.N1 > 512 && args.N2 > 512 && (args.N1 & 127) == 0) {
        tk = TileKind::k64x128;
    } else if (args.T >= 64 && args.N1 >= 128 && args.N1 <= 512 && args.N2 >= 128 && args.N2 <= 512) {
        tk = TileKind::k64x64;
    } else if (args.T < 64) {
        tk = TileKind::k32x64;
    } else {
        note_kgrp_bp("kgrp32_tile_bucket_mismatch");
        return false;
    }

    const size_t xi8_b = align256(static_cast<size_t>(args.T) * args.K);
    const size_t sx_b  = align256(static_cast<size_t>(args.K / 32) * args.T * sizeof(float));
    const size_t wi8_1_b = align256(static_cast<size_t>(args.N1) * args.K);
    const size_t sw_1_b  = align256(static_cast<size_t>(args.K / 32) * args.N1 * sizeof(float));
    const size_t wi8_2_b = align256(static_cast<size_t>(args.N2) * args.K);
    const size_t sw_2_b  = align256(static_cast<size_t>(args.K / 32) * args.N2 * sizeof(float));
    const size_t wf16_1_b = align256(static_cast<size_t>(args.N1) * static_cast<size_t>(args.K) * sizeof(uint16_t));
    const size_t wf16_2_b = align256(static_cast<size_t>(args.N2) * static_cast<size_t>(args.K) * sizeof(uint16_t));

    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    const size_t cache_budget_bytes =
        (penv.pf_w8i8_kgrp_cache_mib > 0) ? (static_cast<size_t>(penv.pf_w8i8_kgrp_cache_mib) << 20) : 0u;
    const int64_t eff_rsv_mib = std::max<int64_t>(600, penv.pf_w8i8_kgrp_reserve_mib);
    const size_t reserve_bytes = static_cast<size_t>(eff_rsv_mib) << 20;
    const uint64_t cur_w_epoch = strata::agx::w8i8_kgrp_weight_epoch().load(std::memory_order_acquire);
    constexpr uint64_t kInvalidEpoch = ~uint64_t(0);

    const bool capturing = stream_is_capturing_fail_closed(s);

    auto& dc = dev_cache_for(dev);
    std::lock_guard<std::mutex> lk(dc.mu);

    if (!dc.logged && cache_budget_bytes > 0u) {
        dc.logged = true;
        std::fprintf(stderr,
                     "strata-agx prefill: persistent W8I8 K_GRP=32 dense weight cache + X_i8 reuse active "
                     "(dev=%d, budget=%lld MiB, reserve=%lld MiB)\n",
                     dev, static_cast<long long>(penv.pf_w8i8_kgrp_cache_mib),
                     static_cast<long long>(eff_rsv_mib));
    }

    struct ResolvedW {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        size_t ent_idx = 0;
        bool need_unpack = false;
        bool is_cached = false;
    };

    auto lookup_or_alloc_w = [&](const void* w_blocks, int ggml_type, int64_t nw,
                                 size_t wi8_b, size_t sw_b) -> ResolvedW {
        ResolvedW rw{};
        rw.ent_idx = dc.weights.size();
        if (cache_budget_bytes == 0u) return rw;
        for (size_t i = 0; i < dc.weights.size(); ++i) {
            auto& ent = dc.weights[i];
            if (ent.w_blocks == w_blocks && ent.ggml_type == ggml_type &&
                ent.N == nw && ent.K == args.K && ent.kgrp == 32) {
                rw.ent_idx = i;
                rw.wi8 = reinterpret_cast<int8_t*>(ent.dev_buf);
                rw.sw = reinterpret_cast<float*>(ent.dev_buf + ent.wi8_off_sw);
                rw.is_cached = true;
                if (ent.epoch != kInvalidEpoch && ent.epoch == cur_w_epoch) {
                    ++dc.hits;
                } else {
                    rw.need_unpack = true;
                    ++dc.misses;
                }
                return rw;
            }
        }
        if (capturing) return rw;
        const size_t entry_bytes = wi8_b + sw_b;
        if (dc.bytes_used + entry_bytes <= cache_budget_bytes) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                free_b >= entry_bytes + reserve_bytes) {
                uint8_t* buf = nullptr;
                if (cudaMalloc(&buf, entry_bytes) == cudaSuccess && buf != nullptr) {
                    W8I8WeightEntry ne{};
                    ne.w_blocks = w_blocks;
                    ne.ggml_type = ggml_type;
                    ne.N = nw;
                    ne.K = args.K;
                    ne.kgrp = 32;
                    ne.dev_buf = buf;
                    ne.wi8_off_sw = wi8_b;
                    ne.total_bytes = entry_bytes;
                    ne.epoch = kInvalidEpoch;
                    rw.ent_idx = dc.weights.size();
                    dc.weights.push_back(ne);
                    dc.bytes_used += entry_bytes;
                    rw.wi8 = reinterpret_cast<int8_t*>(buf);
                    rw.sw = reinterpret_cast<float*>(buf + wi8_b);
                    rw.need_unpack = true;
                    rw.is_cached = true;
                    ++dc.misses;
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        return rw;
    };

    ResolvedW rw1 = lookup_or_alloc_w(args.w1_blocks, args.t1, args.N1, wi8_1_b, sw_1_b);
    ResolvedW rw2 = lookup_or_alloc_w(args.w2_blocks, args.t2, args.N2, wi8_2_b, sw_2_b);

    const bool coalesced_quant = pf_kgrp32_coalesced_quant_enabled();
    auto materialize_non_q8 = [&](ResolvedW& rw, const void* w_blocks, int ggml_type,
                                  int64_t nw, size_t wf16_b) -> bool {
        if (!rw.is_cached || rw.wi8 == nullptr || rw.sw == nullptr || rw.ent_idx >= dc.weights.size()) return false;
        if (!rw.need_unpack) return true;
        if (capturing || args.scratch == nullptr || args.scratch_bytes < wf16_b) return false;
        uint16_t* w_f16 = reinterpret_cast<uint16_t*>(args.scratch);
        strata::kernels::dequant_f16(ggml_type, w_blocks, 0, nw, args.K, w_f16, args.stream);
        if (cudaGetLastError() != cudaSuccess) return false;
        launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(w_f16), rw.wi8, rw.sw,
                                      nw, args.K, args.K, coalesced_quant, dev, s);
        if (cudaGetLastError() != cudaSuccess) return false;
        dc.weights[rw.ent_idx].epoch = cur_w_epoch;
        rw.need_unpack = false;
        return true;
    };
    if (!is_q8_1 && !materialize_non_q8(rw1, args.w1_blocks, args.t1, args.N1, wf16_1_b)) {
        note_kgrp_bp("kgrp32_materialize_w1_failed");
        return false;
    }
    if (!is_q8_2 && !materialize_non_q8(rw2, args.w2_blocks, args.t2, args.N2, wf16_2_b)) {
        note_kgrp_bp("kgrp32_materialize_w2_failed");
        return false;
    }
    if (capturing && (rw1.need_unpack || rw2.need_unpack)) {
        note_kgrp_bp("kgrp32_capturing_uncached_weight");
        return false;
    }

    // Resolve X_i8 (shared writer-stamped cache when x_epoch != 0, else caller scratch).
    int8_t* x_i8 = nullptr;
    float* sx = nullptr;
    bool need_x_quant = true;
    bool stamp_x_cache = false;
    const size_t x_need = xi8_b + sx_b;
    constexpr size_t kMaxXCacheBytes = size_t(48) << 20;
    if (args.x_epoch != 0u && x_need <= kMaxXCacheBytes) {
        const bool x_hit = (dc.x_buf != nullptr && dc.x_epoch == args.x_epoch &&
                            dc.x_ptr == args.x_f16 && dc.x_T == args.T &&
                            dc.x_K == args.K && dc.x_ldx == args.K &&
                            dc.x_has_stream && dc.x_stream == s);
        if (x_hit) {
            x_i8 = reinterpret_cast<int8_t*>(dc.x_buf);
            sx = reinterpret_cast<float*>(dc.x_buf + dc.x_sx_off);
            need_x_quant = false;
            ++dc.x_hits;
        } else {
            if (x_need > dc.x_cap_bytes && !capturing) {
                size_t free_b = 0, total_b = 0;
                const size_t alloc = (x_need + 65535u) & ~size_t(65535u);
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    free_b + dc.x_cap_bytes >= alloc + reserve_bytes) {
                    if (w8i8_sync_and_free_xbuf_locked(dc, s)) {
                        if (cudaMalloc(&dc.x_buf, alloc) == cudaSuccess) {
                            dc.x_cap_bytes = alloc;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (dc.x_buf != nullptr && dc.x_cap_bytes >= x_need &&
                w8i8_prepare_xbuf_overwrite_locked(dc, s, capturing)) {
                x_i8 = reinterpret_cast<int8_t*>(dc.x_buf);
                sx = reinterpret_cast<float*>(dc.x_buf + xi8_b);
                stamp_x_cache = true;
            }
        }
    }

    uint8_t* scr_p = static_cast<uint8_t*>(args.scratch);
    size_t scr_rem = args.scratch_bytes;
    if (x_i8 == nullptr) {
        if (scr_p == nullptr || scr_rem < x_need) { note_kgrp_bp("kgrp32_x_scratch_too_small"); return false; }
        x_i8 = reinterpret_cast<int8_t*>(scr_p);
        sx = reinterpret_cast<float*>(scr_p + xi8_b);
        scr_p += x_need;
        scr_rem -= x_need;
    }
    if (rw1.wi8 == nullptr) {
        if (!is_q8_1 || scr_p == nullptr || scr_rem < wi8_1_b + sw_1_b) {
            note_kgrp_bp("kgrp32_w1_scratch_too_small");
            return false;
        }
        rw1.wi8 = reinterpret_cast<int8_t*>(scr_p);
        rw1.sw = reinterpret_cast<float*>(scr_p + wi8_1_b);
        rw1.need_unpack = true;
        scr_p += wi8_1_b + sw_1_b;
        scr_rem -= wi8_1_b + sw_1_b;
        ++dc.misses;
    }
    if (rw2.wi8 == nullptr) {
        if (!is_q8_2 || scr_p == nullptr || scr_rem < wi8_2_b + sw_2_b) {
            note_kgrp_bp("kgrp32_w2_scratch_too_small");
            return false;
        }
        rw2.wi8 = reinterpret_cast<int8_t*>(scr_p);
        rw2.sw = reinterpret_cast<float*>(scr_p + wi8_2_b);
        rw2.need_unpack = true;
        ++dc.misses;
    }

    ScopedW8I8XBufEvent xbuf_ev_guard{&dc, s, capturing, (!need_x_quant)};
    if (need_x_quant) {
        if (stamp_x_cache) {
            dc.x_epoch = 0;
            xbuf_ev_guard.active = true;
        }
        launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(args.x_f16), x_i8, sx,
                                      args.T, args.K, args.K, coalesced_quant, dev, s);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (stamp_x_cache) {
            dc.x_sx_off = xi8_b;
            dc.x_ptr = args.x_f16;
            dc.x_T = args.T;
            dc.x_K = args.K;
            dc.x_ldx = args.K;
            dc.x_epoch = args.x_epoch;
            dc.x_stream = s;
            dc.x_has_stream = true;
        }
    }
    if (rw1.need_unpack) {
        const unsigned wb1 = static_cast<unsigned>((args.N1 * (args.K >> 5) + 63) / 64);
        q8_0_unpack_kgrp32_kernel<<<wb1, 256, 0, s>>>(
            static_cast<const uint8_t*>(args.w1_blocks), rw1.wi8, rw1.sw, args.N1, args.K);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (rw1.is_cached && rw1.ent_idx < dc.weights.size()) {
            dc.weights[rw1.ent_idx].epoch = cur_w_epoch;
        }
    }
    if (rw2.need_unpack) {
        const unsigned wb2 = static_cast<unsigned>((args.N2 * (args.K >> 5) + 63) / 64);
        q8_0_unpack_kgrp32_kernel<<<wb2, 256, 0, s>>>(
            static_cast<const uint8_t*>(args.w2_blocks), rw2.wi8, rw2.sw, args.N2, args.K);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (rw2.is_cached && rw2.ent_idx < dc.weights.size()) {
            dc.weights[rw2.ent_idx].epoch = cur_w_epoch;
        }
    }

    const bool sm86_4cta = penv.sm86_tile_spec && (dev_cc == 86);
    bool launched = false;
    if (tk == TileKind::k64x128) {
        launched = launch_kgrp32_cat2_tile<64, 128, 2, 4, 3, 2>(
            x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, args.y1_f32, args.y2_f32,
            args.T, args.N1, args.N2, args.K, s);
    } else if (tk == TileKind::k64x64) {
        launched = sm86_4cta
            ? launch_kgrp32_cat2_tile<64, 64, 2, 2, 2, 4>(
                  x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, args.y1_f32, args.y2_f32,
                  args.T, args.N1, args.N2, args.K, s)
            : launch_kgrp32_cat2_tile<64, 64, 2, 2, 3, 3>(
                  x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, args.y1_f32, args.y2_f32,
                  args.T, args.N1, args.N2, args.K, s);
    } else {
        launched = launch_kgrp32_cat2_tile<32, 64, 2, 2, 3, 4>(
            x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, args.y1_f32, args.y2_f32,
            args.T, args.N1, args.N2, args.K, s);
    }
    if (launched) pf_gdn_cat2_note_kgrp32_hit_agx();
    return launched;
}

bool try_gemm_w8i8_kgrp32_cat3_agx(const AgxW8I8KgrpCat3Args& args) noexcept {
    const auto& e = strata::agx::env();
    const auto& penv = strata::agx::prefill_env();
    if (!penv.pf_qsa_qkv_cat3_kgrp32) return false;
    if (e.pf_w8i8_kgrp <= 0 && !e.pf_shexp_imma && penv.pf_w8i8_kgrp_cache_mib <= 0) return false;

    int dev = 0;
    const bool got_dev = (cudaGetDevice(&dev) == cudaSuccess) && (dev >= 0) && (dev < kMaxDevs);
    if (!got_dev) return false;
    const int dev_cc = cached_device_cc(dev);
    if (dev_cc < 80) return false;

    // Match try_gemm_w8i8_kgrp_agx Ada yield rule: on sm_89 with W8A8 active (and not forced to K_GRP),
    // yield cleanly to W8A8 Cat3.
    const bool ada_w8a8_yield = (!penv.pf_w8i8_kgrp_force_sm89 && penv.pf_gemm_w8a8_on && dev_cc >= 89);
    if (ada_w8a8_yield) {
        const bool w8a8_ok =
            args.T >= 128 && args.N1 > 0 && args.N2 > 0 && args.N3 > 0 && args.K > 0 &&
            (args.N1 & 3) == 0 && (args.N2 & 3) == 0 && (args.N3 & 3) == 0 && (args.K & 3) == 0 &&
            args.scratch != nullptr &&
            (((reinterpret_cast<uintptr_t>(args.x_f16) |
               reinterpret_cast<uintptr_t>(args.y1_f32) |
               reinterpret_cast<uintptr_t>(args.y2_f32) |
               reinterpret_cast<uintptr_t>(args.y3_f32) |
               reinterpret_cast<uintptr_t>(args.scratch)) & 15u) == 0u);
        if (w8a8_ok) return false;
    }

    auto note_kgrp_bp = [&](const char* reason) {
        if (penv.pf_qsa_qkv_cat3_kgrp32 && !ada_w8a8_yield) {
            pf_qsa_qkv_cat3_note_bypass_agx(reason);
        }
    };

    if (args.x_f16 == nullptr || args.w1_blocks == nullptr || args.w2_blocks == nullptr ||
        args.w3_blocks == nullptr || args.y1_f32 == nullptr || args.y2_f32 == nullptr ||
        args.y3_f32 == nullptr) {
        note_kgrp_bp("kgrp32_null_ptrs");
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(args.y1_f32) |
          reinterpret_cast<uintptr_t>(args.y2_f32) |
          reinterpret_cast<uintptr_t>(args.y3_f32)) & 7u) != 0u) {
        note_kgrp_bp("kgrp32_unaligned_y");
        return false;
    }
    const bool is_q8_1 = (args.t1 == kTypeQ8_0);
    const bool is_q8_2 = (args.t2 == kTypeQ8_0);
    const bool is_q8_3 = (args.t3 == kTypeQ8_0);
    const bool allow_dq1 = !is_q8_1 && (penv.pf_w8i8_kgrp_cache_mib > 0) &&
                           strata::kernels::dequant_bf16_supported(args.t1);
    const bool allow_dq2 = !is_q8_2 && (penv.pf_w8i8_kgrp_cache_mib > 0) &&
                           strata::kernels::dequant_bf16_supported(args.t2);
    const bool allow_dq3 = !is_q8_3 && (penv.pf_w8i8_kgrp_cache_mib > 0) &&
                           strata::kernels::dequant_bf16_supported(args.t3);
    if ((!is_q8_1 && !allow_dq1) || (!is_q8_2 && !allow_dq2) || (!is_q8_3 && !allow_dq3)) {
        note_kgrp_bp("kgrp32_unsupported_weight_type");
        return false;
    }
    if ((is_q8_1 && strata::kernels::native_q8_0_is_inplace(args.w1_blocks)) ||
        (is_q8_2 && strata::kernels::native_q8_0_is_inplace(args.w2_blocks)) ||
        (is_q8_3 && strata::kernels::native_q8_0_is_inplace(args.w3_blocks))) {
        note_kgrp_bp("kgrp32_q8_0_inplace");
        return false;
    }
    if (args.T < 128) {
        note_kgrp_bp("T_lt_128");
        return false;
    }
    if (args.N1 <= 0 || args.N2 <= 0 || args.N3 <= 0 || args.K <= 0 ||
        (args.K & 63) != 0 || (args.N1 & 63) != 0 || (args.N2 & 63) != 0 || (args.N3 & 1) != 0) {
        note_kgrp_bp("kgrp32_invalid_dims");
        return false;
    }

    // Explicitly handle mixed N=512 + N=512 + N=8192 (QSA wk + wv + wq):
    // Both k64x64 and k64x128 execute the exact same per-K_GRP=32 sequential FMA order
    // (`fmaf(dotf_magic(mma), sx * sw, facc)` for g = 0..K/32-1), so unifying mixed
    // N1=512 + N2=512 + N3=8192 under k64x128 (when N1,N2 are multiples of 128 and max N > 512)
    // stays strictly 0-ULP bit-exact vs separate k64x64 (wk, wv) + k64x128 (wq).
    const bool use_k64x128 =
        ((args.N1 & 127) == 0) && ((args.N2 & 127) == 0) &&
        (args.N1 > 512 || args.N2 > 512 || args.N3 > 512);

    const size_t xi8_b = align256(static_cast<size_t>(args.T) * args.K);
    const size_t sx_b  = align256(static_cast<size_t>(args.K / 32) * args.T * sizeof(float));
    const size_t wi8_1_b = align256(static_cast<size_t>(args.N1) * args.K);
    const size_t sw_1_b  = align256(static_cast<size_t>(args.K / 32) * args.N1 * sizeof(float));
    const size_t wi8_2_b = align256(static_cast<size_t>(args.N2) * args.K);
    const size_t sw_2_b  = align256(static_cast<size_t>(args.K / 32) * args.N2 * sizeof(float));
    const size_t wi8_3_b = align256(static_cast<size_t>(args.N3) * args.K);
    const size_t sw_3_b  = align256(static_cast<size_t>(args.K / 32) * args.N3 * sizeof(float));
    const size_t wf16_1_b = align256(static_cast<size_t>(args.N1) * static_cast<size_t>(args.K) * sizeof(uint16_t));
    const size_t wf16_2_b = align256(static_cast<size_t>(args.N2) * static_cast<size_t>(args.K) * sizeof(uint16_t));
    const size_t wf16_3_b = align256(static_cast<size_t>(args.N3) * static_cast<size_t>(args.K) * sizeof(uint16_t));

    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    const size_t cache_budget_bytes =
        (penv.pf_w8i8_kgrp_cache_mib > 0) ? (static_cast<size_t>(penv.pf_w8i8_kgrp_cache_mib) << 20) : 0u;
    const int64_t eff_rsv_mib = std::max<int64_t>(600, penv.pf_w8i8_kgrp_reserve_mib);
    const size_t reserve_bytes = static_cast<size_t>(eff_rsv_mib) << 20;
    const uint64_t cur_w_epoch = strata::agx::w8i8_kgrp_weight_epoch().load(std::memory_order_acquire);
    constexpr uint64_t kInvalidEpoch = ~uint64_t(0);

    const bool capturing = stream_is_capturing_fail_closed(s);

    auto& dc = dev_cache_for(dev);
    std::lock_guard<std::mutex> lk(dc.mu);

    if (!dc.logged && cache_budget_bytes > 0u) {
        dc.logged = true;
        std::fprintf(stderr,
                     "strata-agx prefill: persistent W8I8 K_GRP=32 dense weight cache + X_i8 reuse active "
                     "(dev=%d, budget=%lld MiB, reserve=%lld MiB)\n",
                     dev, static_cast<long long>(penv.pf_w8i8_kgrp_cache_mib),
                     static_cast<long long>(eff_rsv_mib));
    }

    struct ResolvedW3 {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        size_t ent_idx = 0;
        bool need_unpack = false;
        bool is_cached = false;
    };

    auto lookup_or_alloc_w = [&](const void* w_blocks, int ggml_type, int64_t nw,
                                 size_t wi8_b, size_t sw_b) -> ResolvedW3 {
        ResolvedW3 rw{};
        rw.ent_idx = dc.weights.size();
        if (cache_budget_bytes == 0u) return rw;
        for (size_t i = 0; i < dc.weights.size(); ++i) {
            auto& ent = dc.weights[i];
            if (ent.w_blocks == w_blocks && ent.ggml_type == ggml_type &&
                ent.N == nw && ent.K == args.K && ent.kgrp == 32) {
                rw.ent_idx = i;
                rw.wi8 = reinterpret_cast<int8_t*>(ent.dev_buf);
                rw.sw = reinterpret_cast<float*>(ent.dev_buf + ent.wi8_off_sw);
                rw.is_cached = true;
                if (ent.epoch != kInvalidEpoch && ent.epoch == cur_w_epoch) {
                    ++dc.hits;
                } else {
                    rw.need_unpack = true;
                    ++dc.misses;
                }
                return rw;
            }
        }
        if (capturing) return rw;
        const size_t entry_bytes = wi8_b + sw_b;
        if (dc.bytes_used + entry_bytes <= cache_budget_bytes) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                free_b >= entry_bytes + reserve_bytes) {
                uint8_t* buf = nullptr;
                if (cudaMalloc(&buf, entry_bytes) == cudaSuccess && buf != nullptr) {
                    W8I8WeightEntry ne{};
                    ne.w_blocks = w_blocks;
                    ne.ggml_type = ggml_type;
                    ne.N = nw;
                    ne.K = args.K;
                    ne.kgrp = 32;
                    ne.dev_buf = buf;
                    ne.wi8_off_sw = wi8_b;
                    ne.total_bytes = entry_bytes;
                    ne.epoch = kInvalidEpoch;
                    rw.ent_idx = dc.weights.size();
                    dc.weights.push_back(ne);
                    dc.bytes_used += entry_bytes;
                    rw.wi8 = reinterpret_cast<int8_t*>(buf);
                    rw.sw = reinterpret_cast<float*>(buf + wi8_b);
                    rw.need_unpack = true;
                    rw.is_cached = true;
                    ++dc.misses;
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        return rw;
    };

    ResolvedW3 rw1 = lookup_or_alloc_w(args.w1_blocks, args.t1, args.N1, wi8_1_b, sw_1_b);
    ResolvedW3 rw2 = lookup_or_alloc_w(args.w2_blocks, args.t2, args.N2, wi8_2_b, sw_2_b);
    ResolvedW3 rw3 = lookup_or_alloc_w(args.w3_blocks, args.t3, args.N3, wi8_3_b, sw_3_b);

    const bool coalesced_quant = pf_kgrp32_coalesced_quant_enabled();
    auto materialize_non_q8 = [&](ResolvedW3& rw, const void* w_blocks, int ggml_type,
                                  int64_t nw, size_t wf16_b) -> bool {
        if (!rw.is_cached || rw.wi8 == nullptr || rw.sw == nullptr || rw.ent_idx >= dc.weights.size()) return false;
        if (!rw.need_unpack) return true;
        if (capturing || args.scratch == nullptr || args.scratch_bytes < wf16_b) return false;
        uint16_t* w_f16 = reinterpret_cast<uint16_t*>(args.scratch);
        strata::kernels::dequant_f16(ggml_type, w_blocks, 0, nw, args.K, w_f16, args.stream);
        if (cudaGetLastError() != cudaSuccess) return false;
        launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(w_f16), rw.wi8, rw.sw,
                                      nw, args.K, args.K, coalesced_quant, dev, s);
        if (cudaGetLastError() != cudaSuccess) return false;
        dc.weights[rw.ent_idx].epoch = cur_w_epoch;
        rw.need_unpack = false;
        return true;
    };
    if (!is_q8_1 && !materialize_non_q8(rw1, args.w1_blocks, args.t1, args.N1, wf16_1_b)) {
        note_kgrp_bp("kgrp32_materialize_w1_failed");
        return false;
    }
    if (!is_q8_2 && !materialize_non_q8(rw2, args.w2_blocks, args.t2, args.N2, wf16_2_b)) {
        note_kgrp_bp("kgrp32_materialize_w2_failed");
        return false;
    }
    if (!is_q8_3 && !materialize_non_q8(rw3, args.w3_blocks, args.t3, args.N3, wf16_3_b)) {
        note_kgrp_bp("kgrp32_materialize_w3_failed");
        return false;
    }
    if (capturing && (rw1.need_unpack || rw2.need_unpack || rw3.need_unpack)) {
        note_kgrp_bp("kgrp32_capturing_uncached_weight");
        return false;
    }

    // Resolve X_i8 (shared writer-stamped cache when x_epoch != 0, else caller scratch).
    int8_t* x_i8 = nullptr;
    float* sx = nullptr;
    bool need_x_quant = true;
    bool stamp_x_cache = false;
    const size_t x_need = xi8_b + sx_b;
    constexpr size_t kMaxXCacheBytes = size_t(48) << 20;
    if (args.x_epoch != 0u && x_need <= kMaxXCacheBytes) {
        const bool x_hit = (dc.x_buf != nullptr && dc.x_epoch == args.x_epoch &&
                            dc.x_ptr == args.x_f16 && dc.x_T == args.T &&
                            dc.x_K == args.K && dc.x_ldx == args.K &&
                            dc.x_has_stream && dc.x_stream == s);
        if (x_hit) {
            x_i8 = reinterpret_cast<int8_t*>(dc.x_buf);
            sx = reinterpret_cast<float*>(dc.x_buf + dc.x_sx_off);
            need_x_quant = false;
            ++dc.x_hits;
        } else {
            if (x_need > dc.x_cap_bytes && !capturing) {
                size_t free_b = 0, total_b = 0;
                const size_t alloc = (x_need + 65535u) & ~size_t(65535u);
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    free_b + dc.x_cap_bytes >= alloc + reserve_bytes) {
                    if (w8i8_sync_and_free_xbuf_locked(dc, s)) {
                        if (cudaMalloc(&dc.x_buf, alloc) == cudaSuccess) {
                            dc.x_cap_bytes = alloc;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (dc.x_buf != nullptr && dc.x_cap_bytes >= x_need &&
                w8i8_prepare_xbuf_overwrite_locked(dc, s, capturing)) {
                x_i8 = reinterpret_cast<int8_t*>(dc.x_buf);
                sx = reinterpret_cast<float*>(dc.x_buf + xi8_b);
                stamp_x_cache = true;
            }
        }
    }

    uint8_t* scr_p = static_cast<uint8_t*>(args.scratch);
    size_t scr_rem = args.scratch_bytes;
    if (x_i8 == nullptr) {
        if (scr_p == nullptr || scr_rem < x_need) { note_kgrp_bp("kgrp32_x_scratch_too_small"); return false; }
        x_i8 = reinterpret_cast<int8_t*>(scr_p);
        sx = reinterpret_cast<float*>(scr_p + xi8_b);
        scr_p += x_need;
        scr_rem -= x_need;
    }
    auto scratch_fallback_w = [&](ResolvedW3& rw, bool is_q8, size_t wi8_b, size_t sw_b, const char* tag) -> bool {
        if (rw.wi8 != nullptr) return true;
        if (!is_q8 || scr_p == nullptr || scr_rem < wi8_b + sw_b) {
            note_kgrp_bp(tag);
            return false;
        }
        rw.wi8 = reinterpret_cast<int8_t*>(scr_p);
        rw.sw = reinterpret_cast<float*>(scr_p + wi8_b);
        rw.need_unpack = true;
        scr_p += wi8_b + sw_b;
        scr_rem -= wi8_b + sw_b;
        ++dc.misses;
        return true;
    };
    if (!scratch_fallback_w(rw1, is_q8_1, wi8_1_b, sw_1_b, "kgrp32_w1_scratch_too_small") ||
        !scratch_fallback_w(rw2, is_q8_2, wi8_2_b, sw_2_b, "kgrp32_w2_scratch_too_small") ||
        !scratch_fallback_w(rw3, is_q8_3, wi8_3_b, sw_3_b, "kgrp32_w3_scratch_too_small")) {
        return false;
    }

    ScopedW8I8XBufEvent xbuf_ev_guard{&dc, s, capturing, (!need_x_quant)};
    if (need_x_quant) {
        if (stamp_x_cache) {
            dc.x_epoch = 0;
            xbuf_ev_guard.active = true;
        }
        launch_quant_f16_to_i8_kgrp32(reinterpret_cast<const half*>(args.x_f16), x_i8, sx,
                                      args.T, args.K, args.K, coalesced_quant, dev, s);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (stamp_x_cache) {
            dc.x_sx_off = xi8_b;
            dc.x_ptr = args.x_f16;
            dc.x_T = args.T;
            dc.x_K = args.K;
            dc.x_ldx = args.K;
            dc.x_epoch = args.x_epoch;
            dc.x_stream = s;
            dc.x_has_stream = true;
        }
    }
    auto unpack_if_needed = [&](ResolvedW3& rw, const void* w_blocks, int64_t nw) -> bool {
        if (!rw.need_unpack) return true;
        const unsigned wb = static_cast<unsigned>((nw * (args.K >> 5) + 63) / 64);
        q8_0_unpack_kgrp32_kernel<<<wb, 256, 0, s>>>(
            static_cast<const uint8_t*>(w_blocks), rw.wi8, rw.sw, nw, args.K);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (rw.is_cached && rw.ent_idx < dc.weights.size()) {
            dc.weights[rw.ent_idx].epoch = cur_w_epoch;
        }
        return true;
    };
    if (!unpack_if_needed(rw1, args.w1_blocks, args.N1) ||
        !unpack_if_needed(rw2, args.w2_blocks, args.N2) ||
        !unpack_if_needed(rw3, args.w3_blocks, args.N3)) {
        return false;
    }

    const bool sm86_4cta = penv.sm86_tile_spec && (dev_cc == 86);
    bool launched = false;
    if (use_k64x128) {
        launched = launch_kgrp32_cat3_tile<64, 128, 2, 4, 3, 2>(
            x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, rw3.wi8, rw3.sw,
            args.y1_f32, args.y2_f32, args.y3_f32, args.T, args.N1, args.N2, args.N3, args.K, s);
    } else {
        launched = sm86_4cta
            ? launch_kgrp32_cat3_tile<64, 64, 2, 2, 2, 4>(
                  x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, rw3.wi8, rw3.sw,
                  args.y1_f32, args.y2_f32, args.y3_f32, args.T, args.N1, args.N2, args.N3, args.K, s)
            : launch_kgrp32_cat3_tile<64, 64, 2, 2, 3, 3>(
                  x_i8, sx, rw1.wi8, rw1.sw, rw2.wi8, rw2.sw, rw3.wi8, rw3.sw,
                  args.y1_f32, args.y2_f32, args.y3_f32, args.T, args.N1, args.N2, args.N3, args.K, s);
    }
    if (launched) pf_qsa_cat3_note_kgrp32_hit_agx();
    return launched;
}

bool try_gemm_fp8_e4m3_dm16(const void* a_fp8, const float* a_scale,
                            const void* b_fp8, const float* b_scale,
                            void* c_bf16_or_fp32, int m, int n, int k,
                            bool out_bf16, void* stream) noexcept {
    if (a_fp8 == nullptr || b_fp8 == nullptr || c_bf16_or_fp32 == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return false;
    }
    const int64_t gx = (static_cast<int64_t>(n) + 15) / 16;
    const int64_t gy = (static_cast<int64_t>(m) + 15) / 16;
    if (gy > 65535) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (out_bf16) {
        gemm_fp8_e4m3_ref_kernel<true><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(a_fp8), a_scale,
            static_cast<const uint8_t*>(b_fp8), b_scale, c_bf16_or_fp32, m, n, k);
    } else {
        gemm_fp8_e4m3_ref_kernel<false><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(a_fp8), a_scale,
            static_cast<const uint8_t*>(b_fp8), b_scale, c_bf16_or_fp32, m, n, k);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
