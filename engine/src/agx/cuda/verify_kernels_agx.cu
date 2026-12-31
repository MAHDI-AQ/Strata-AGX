// src/agx/cuda/verify_kernels_agx.cu - Distributed Per-GPU BF16 PLE Hot VRAM + Host-UVA Gather,
// Promoter Install, and legacy PLE Postops compatibility stub.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (WITHOUT -use_fast_math).
// 0-ULP 24-CTA `ple_postops_slot_batch_24cta_sm89_kernel` lives in `ple_postops_fast_agx.cu`
// compiled with `--use_fast_math` matching upstream `native_ple_postops.cu`.
// Zero ptxas reg-spills across sm_86 and sm_89.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/ext_prefill.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

constexpr uint32_t kPleMissRingMask = 65535u;  // 65536-entry ring (power of 2)

// Constant-index 64-entry byte lookup (avoids dynamic indexing into kernel-param array -> 0 B ptxas reg-spills).
__device__ __forceinline__ uint8_t ple_lut64_at(const uint8_t (&t)[kPleVramBuckets], uint32_t idx) {
    const uint32_t hi = (idx >> 2) & 15u;
    const uint32_t sh = (idx & 3u) << 3;
    uint32_t w = 0u;
    switch (hi) {
        case  0: w = static_cast<uint32_t>(t[ 0]) | (static_cast<uint32_t>(t[ 1]) << 8) | (static_cast<uint32_t>(t[ 2]) << 16) | (static_cast<uint32_t>(t[ 3]) << 24); break;
        case  1: w = static_cast<uint32_t>(t[ 4]) | (static_cast<uint32_t>(t[ 5]) << 8) | (static_cast<uint32_t>(t[ 6]) << 16) | (static_cast<uint32_t>(t[ 7]) << 24); break;
        case  2: w = static_cast<uint32_t>(t[ 8]) | (static_cast<uint32_t>(t[ 9]) << 8) | (static_cast<uint32_t>(t[10]) << 16) | (static_cast<uint32_t>(t[11]) << 24); break;
        case  3: w = static_cast<uint32_t>(t[12]) | (static_cast<uint32_t>(t[13]) << 8) | (static_cast<uint32_t>(t[14]) << 16) | (static_cast<uint32_t>(t[15]) << 24); break;
        case  4: w = static_cast<uint32_t>(t[16]) | (static_cast<uint32_t>(t[17]) << 8) | (static_cast<uint32_t>(t[18]) << 16) | (static_cast<uint32_t>(t[19]) << 24); break;
        case  5: w = static_cast<uint32_t>(t[20]) | (static_cast<uint32_t>(t[21]) << 8) | (static_cast<uint32_t>(t[22]) << 16) | (static_cast<uint32_t>(t[23]) << 24); break;
        case  6: w = static_cast<uint32_t>(t[24]) | (static_cast<uint32_t>(t[25]) << 8) | (static_cast<uint32_t>(t[26]) << 16) | (static_cast<uint32_t>(t[27]) << 24); break;
        case  7: w = static_cast<uint32_t>(t[28]) | (static_cast<uint32_t>(t[29]) << 8) | (static_cast<uint32_t>(t[30]) << 16) | (static_cast<uint32_t>(t[31]) << 24); break;
        case  8: w = static_cast<uint32_t>(t[32]) | (static_cast<uint32_t>(t[33]) << 8) | (static_cast<uint32_t>(t[34]) << 16) | (static_cast<uint32_t>(t[35]) << 24); break;
        case  9: w = static_cast<uint32_t>(t[36]) | (static_cast<uint32_t>(t[37]) << 8) | (static_cast<uint32_t>(t[38]) << 16) | (static_cast<uint32_t>(t[39]) << 24); break;
        case 10: w = static_cast<uint32_t>(t[40]) | (static_cast<uint32_t>(t[41]) << 8) | (static_cast<uint32_t>(t[42]) << 16) | (static_cast<uint32_t>(t[43]) << 24); break;
        case 11: w = static_cast<uint32_t>(t[44]) | (static_cast<uint32_t>(t[45]) << 8) | (static_cast<uint32_t>(t[46]) << 16) | (static_cast<uint32_t>(t[47]) << 24); break;
        case 12: w = static_cast<uint32_t>(t[48]) | (static_cast<uint32_t>(t[49]) << 8) | (static_cast<uint32_t>(t[50]) << 16) | (static_cast<uint32_t>(t[51]) << 24); break;
        case 13: w = static_cast<uint32_t>(t[52]) | (static_cast<uint32_t>(t[53]) << 8) | (static_cast<uint32_t>(t[54]) << 16) | (static_cast<uint32_t>(t[55]) << 24); break;
        case 14: w = static_cast<uint32_t>(t[56]) | (static_cast<uint32_t>(t[57]) << 8) | (static_cast<uint32_t>(t[58]) << 16) | (static_cast<uint32_t>(t[59]) << 24); break;
        default: w = static_cast<uint32_t>(t[60]) | (static_cast<uint32_t>(t[61]) << 8) | (static_cast<uint32_t>(t[62]) << 16) | (static_cast<uint32_t>(t[63]) << 24); break;
    }
    return static_cast<uint8_t>((w >> sh) & 0xFFu);
}

__device__ __forceinline__ uint32_t ple_weight8_at(const uint8_t (&w)[kPleVramMaxShards], uint32_t s) {
    switch (s & 7u) {
        case 0: return static_cast<uint32_t>(w[0]);
        case 1: return static_cast<uint32_t>(w[1]);
        case 2: return static_cast<uint32_t>(w[2]);
        case 3: return static_cast<uint32_t>(w[3]);
        case 4: return static_cast<uint32_t>(w[4]);
        case 5: return static_cast<uint32_t>(w[5]);
        case 6: return static_cast<uint32_t>(w[6]);
        default: return static_cast<uint32_t>(w[7]);
    }
}

// Constant-index shard selector (avoids dynamic indexing into kernel-param array -> 0 B ptxas reg-spills).
__device__ __forceinline__ void select_ple_shard(const PleVramDevDesc& c, uint32_t shard,
                                                 const uint32_t*& out_tag4, const uint8_t*& out_pool,
                                                 uint32_t& out_mask, uint32_t& out_log2,
                                                 uint32_t& out_n_sets, uint32_t& out_div_m,
                                                 uint32_t& out_div_sh, uint8_t& out_is_pow2,
                                                 uint8_t& out_p2p) {
    switch (shard) {
        case 0: out_tag4 = c.shards[0].tag4; out_pool = c.shards[0].vram_pool; out_mask = c.shards[0].set_mask; out_log2 = c.shards[0].log2_sets; out_n_sets = c.shards[0].n_sets; out_div_m = c.shards[0].div_m; out_div_sh = c.shards[0].div_sh; out_is_pow2 = c.shards[0].is_pow2; out_p2p = c.shards[0].p2p_readable; break;
        case 1: out_tag4 = c.shards[1].tag4; out_pool = c.shards[1].vram_pool; out_mask = c.shards[1].set_mask; out_log2 = c.shards[1].log2_sets; out_n_sets = c.shards[1].n_sets; out_div_m = c.shards[1].div_m; out_div_sh = c.shards[1].div_sh; out_is_pow2 = c.shards[1].is_pow2; out_p2p = c.shards[1].p2p_readable; break;
        case 2: out_tag4 = c.shards[2].tag4; out_pool = c.shards[2].vram_pool; out_mask = c.shards[2].set_mask; out_log2 = c.shards[2].log2_sets; out_n_sets = c.shards[2].n_sets; out_div_m = c.shards[2].div_m; out_div_sh = c.shards[2].div_sh; out_is_pow2 = c.shards[2].is_pow2; out_p2p = c.shards[2].p2p_readable; break;
        case 3: out_tag4 = c.shards[3].tag4; out_pool = c.shards[3].vram_pool; out_mask = c.shards[3].set_mask; out_log2 = c.shards[3].log2_sets; out_n_sets = c.shards[3].n_sets; out_div_m = c.shards[3].div_m; out_div_sh = c.shards[3].div_sh; out_is_pow2 = c.shards[3].is_pow2; out_p2p = c.shards[3].p2p_readable; break;
        case 4: out_tag4 = c.shards[4].tag4; out_pool = c.shards[4].vram_pool; out_mask = c.shards[4].set_mask; out_log2 = c.shards[4].log2_sets; out_n_sets = c.shards[4].n_sets; out_div_m = c.shards[4].div_m; out_div_sh = c.shards[4].div_sh; out_is_pow2 = c.shards[4].is_pow2; out_p2p = c.shards[4].p2p_readable; break;
        case 5: out_tag4 = c.shards[5].tag4; out_pool = c.shards[5].vram_pool; out_mask = c.shards[5].set_mask; out_log2 = c.shards[5].log2_sets; out_n_sets = c.shards[5].n_sets; out_div_m = c.shards[5].div_m; out_div_sh = c.shards[5].div_sh; out_is_pow2 = c.shards[5].is_pow2; out_p2p = c.shards[5].p2p_readable; break;
        case 6: out_tag4 = c.shards[6].tag4; out_pool = c.shards[6].vram_pool; out_mask = c.shards[6].set_mask; out_log2 = c.shards[6].log2_sets; out_n_sets = c.shards[6].n_sets; out_div_m = c.shards[6].div_m; out_div_sh = c.shards[6].div_sh; out_is_pow2 = c.shards[6].is_pow2; out_p2p = c.shards[6].p2p_readable; break;
        default: out_tag4 = c.shards[7].tag4; out_pool = c.shards[7].vram_pool; out_mask = c.shards[7].set_mask; out_log2 = c.shards[7].log2_sets; out_n_sets = c.shards[7].n_sets; out_div_m = c.shards[7].div_m; out_div_sh = c.shards[7].div_sh; out_is_pow2 = c.shards[7].is_pow2; out_p2p = c.shards[7].p2p_readable; break;
    }
}

__device__ __forceinline__ uint4 ple_ld_global_cs_v4(const void* ptr16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr16));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr16);
#endif
}

// Coherent loads for mutable host-mapped `row_ids` and dynamically promoted peer/local `tag4`
// (NEVER __ldg / LDG.*CONSTANT on mutable buffers).
__device__ __forceinline__ uint32_t ple_ld_global_cv_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ple_ld_acquire_sys_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ple_ld_global_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 ple_ld_global_cg_v2(const void* ptr8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr8));
    return v;
#else
    return *reinterpret_cast<const uint2*>(ptr8);
#endif
}

__device__ __forceinline__ uint4 ple_ld_global_cg_v4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t ple_ld_global_cg_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

// Template Format: 0 = BF16 (2 B/val), 1 = Q8_0 (34 B/32 vals).
// 2 warps (64T, __launch_bounds__(64, 8)) per CTA -> 4x CTA saturation across SMs/L2 slices.
// 1 warp (32 lanes) per PLE row -> O(1) 4-way SWAR quotient-tag lookup (single-GPU or asymmetric
// distributed per-GPU sharded VRAM, supporting BOTH power-of-two AND non-power-of-two set counts
// via Granlund-Montgomery fast divmod) with streaming 128-bit ld.global.cs.v4.u32 loads (zero L2
// thrash on remote BAR1/UVA reads), coherent ld.global.cv/cg loads on mutable row_ids & tag4
// (ZERO LDG.*CONSTANT), host-guarded uint32_t dst/Q8_0 inner-loop offsets (strictly keeping
// size_t for multi-GiB r * rb_host & slot * rb_dev), and GPU-VRAM atomic miss log.
template <int FMT>
__launch_bounds__(64, 8)
__global__ void ple_gather_hybrid_vram_uva_agx_kernel(
    const uint32_t* row_ids,
    int64_t n_total_rows,
    PleVramDevDesc c,
    float* __restrict__ out_fp32,
    bool u32_dst_ok) {
    const int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_total_rows) return;

    const uint32_t hd = c.head_dim;
    const uint32_t r = ple_ld_global_cv_u32(row_ids + warp_global);
    float* dst = u32_dst_ok
        ? (out_fp32 + static_cast<uint32_t>(warp_global) * hd)
        : (out_fp32 + static_cast<size_t>(warp_global) * static_cast<size_t>(hd));
    if (static_cast<uint64_t>(r) >= c.n_rows) {
        if (((hd & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            const uint32_t hd4 = hd >> 2;
            for (uint32_t i = lane; i < hd4; i += 32u) {
                reinterpret_cast<float4*>(dst)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            for (uint32_t i = lane; i < hd; i += 32u) {
                dst[i] = 0.0f;
            }
        }
        return;
    }

    uintptr_t tag4_addr = 0;
    uintptr_t pool_addr = 0;
    uint32_t set_val = 0u;
    uint32_t tag_val = 0u;
    if (lane == 0) {
        const uint32_t* tag4_ptr = c.tag4;
        const uint8_t* pool_ptr = c.vram_pool;
        uint32_t mask = c.set_mask;
        uint32_t log2s = c.log2_sets;
        uint32_t n_sets = c.n_sets;
        uint32_t div_m = c.div_m;
        uint32_t div_sh = c.div_sh;
        uint8_t is_pow2 = c.is_pow2;
        uint32_t local_r = r;
        bool can_vram = (tag4_ptr != nullptr && pool_ptr != nullptr);

        if (c.n_shards > 1u) {
            uint32_t shard = 0u;
            if (c.weighted_sharding != 0u) {
                const uint32_t bucket = r & 63u;
                const uint32_t group  = r >> 6;
                shard = static_cast<uint32_t>(ple_lut64_at(c.bucket_shard, bucket));
                const uint32_t rank = static_cast<uint32_t>(ple_lut64_at(c.bucket_rank, bucket));
                local_r = group * ple_weight8_at(c.shard_weight, shard) + rank;
            } else if (c.shard_pow2 > 0u) {
                shard = r & ((1u << c.shard_pow2) - 1u);
                local_r = r >> c.shard_pow2;
            } else {
                shard = r % c.n_shards;
                local_r = r / c.n_shards;
            }
            uint8_t p2p = 0u;
            select_ple_shard(c, shard, tag4_ptr, pool_ptr, mask, log2s,
                             n_sets, div_m, div_sh, is_pow2, p2p);
            can_vram = (p2p != 0u && tag4_ptr != nullptr && pool_ptr != nullptr);
        }

        if (can_vram) {
            if (is_pow2 != 0u) {
                set_val = local_r & mask;
                tag_val = (local_r >> log2s) & 0xFFu;
            } else if (n_sets > 1u) {
                const uint32_t t = __umulhi(div_m, local_r);
                const uint32_t q = (t + ((local_r - t) >> 1u)) >> div_sh;
                set_val = local_r - q * n_sets;
                tag_val = q & 0xFFu;
            } else {
                set_val = 0u;
                tag_val = local_r & 0xFFu;
            }
            tag4_addr = reinterpret_cast<uintptr_t>(tag4_ptr + set_val);
            pool_addr = reinterpret_cast<uintptr_t>(pool_ptr);
        }
    }
    // Warp-wide ld.acquire.sys on tag4[set] so all 32 lanes establish a .sys acquire ordering edge
    // before reading VRAM-pool row payloads (coalesced single 4B transaction across the warp).
    const uint32_t t4_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tag4_addr & 0xFFFFFFFFull), 0);
    const uint32_t t4_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tag4_addr >> 32), 0);
    const uintptr_t t4_addr_w = (static_cast<uintptr_t>(t4_hi) << 32) | static_cast<uintptr_t>(t4_lo);
    uint32_t t4 = 0u;
    if (t4_addr_w != 0u) {
        t4 = ple_ld_acquire_sys_u32(reinterpret_cast<const uint32_t*>(t4_addr_w));
    }

    uintptr_t src_addr = 0;
    uint32_t hit_u = 0u;
    if (lane == 0) {
        if (tag4_addr != 0) {
            const uint32_t x = t4 ^ (tag_val * 0x01010101u);
            const uint32_t nz = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
            const uint32_t eq = ~nz & 0x80808080u;
            if (eq != 0u) {
                const uint32_t way = static_cast<uint32_t>(__ffs(static_cast<int>(eq)) - 1) >> 3;
                const size_t slot = (static_cast<size_t>(set_val) << 2) | static_cast<size_t>(way);
                src_addr = reinterpret_cast<uintptr_t>(
                    reinterpret_cast<const uint8_t*>(pool_addr) + slot * static_cast<size_t>(c.rb_dev));
                hit_u = 1u;
            }
        }
        if (hit_u == 0u) {
            src_addr = reinterpret_cast<uintptr_t>(c.host_uva_ple + static_cast<size_t>(r) * static_cast<size_t>(c.rb_host));
            if (c.miss_head != nullptr && c.miss_ring != nullptr) {
                const uint32_t pos = atomicAdd(c.miss_head, 1u) & kPleMissRingMask;
                c.miss_ring[pos] = r;
            }
        }
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(src_addr & 0xFFFFFFFFull), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(src_addr >> 32), 0);
    const bool is_vram_hit = (__shfl_sync(0xFFFFFFFFu, hit_u, 0) != 0u);
    const uint8_t* src = reinterpret_cast<const uint8_t*>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));

    if constexpr (FMT == 0) {
        if (((hd & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            const uint32_t hd8 = hd >> 3;
            const uint4* src16 = reinterpret_cast<const uint4*>(src);
            float4* dst4 = reinterpret_cast<float4*>(dst);
            for (uint32_t i = lane; i < hd8; i += 32u) {
                // Coherent L1-bypassing ld.global.cg on mutable VRAM hits (prevents stale L1 after eviction);
                // streaming ld.global.cs on immutable host-UVA misses (zero L2 thrash).
                const uint4 v = is_vram_hit ? ple_ld_global_cg_v4(src16 + i) : ple_ld_global_cs_v4(src16 + i);
                dst4[i * 2u] = make_float4(
                    __uint_as_float((v.x & 0xFFFFu) << 16),
                    __uint_as_float(v.x & 0xFFFF0000u),
                    __uint_as_float((v.y & 0xFFFFu) << 16),
                    __uint_as_float(v.y & 0xFFFF0000u));
                dst4[i * 2u + 1u] = make_float4(
                    __uint_as_float((v.z & 0xFFFFu) << 16),
                    __uint_as_float(v.z & 0xFFFF0000u),
                    __uint_as_float((v.w & 0xFFFFu) << 16),
                    __uint_as_float(v.w & 0xFFFF0000u));
            }
        } else if (((hd & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            const uint32_t hd4 = hd >> 2;
            for (uint32_t i = lane; i < hd4; i += 32u) {
                const uint2 v = is_vram_hit ? ple_ld_global_cg_v2(reinterpret_cast<const uint2*>(src) + i)
                                            : reinterpret_cast<const uint2*>(src)[i];
                const float f0 = __uint_as_float((v.x & 0xFFFFu) << 16);
                const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
                const float f2 = __uint_as_float((v.y & 0xFFFFu) << 16);
                const float f3 = __uint_as_float(v.y & 0xFFFF0000u);
                reinterpret_cast<float4*>(dst)[i] = make_float4(f0, f1, f2, f3);
            }
        } else {
            for (uint32_t i = lane; i < hd; i += 32u) {
                const uint8_t b0 = is_vram_hit ? ple_ld_global_cg_u8(src + i * 2u) : src[i * 2u];
                const uint8_t b1 = is_vram_hit ? ple_ld_global_cg_u8(src + i * 2u + 1u) : src[i * 2u + 1u];
                const uint32_t bits = (static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)) << 16;
                dst[i] = __uint_as_float(bits);
            }
        }
    } else {
        const uint32_t nblk = hd >> 5;
        for (uint32_t b = 0; b < nblk; ++b) {
            const uint8_t* blk = src + (b * 34u);
            unsigned int d_bits = 0u;
            if (lane == 0) {
                const uint8_t b0 = is_vram_hit ? ple_ld_global_cg_u8(blk) : blk[0];
                const uint8_t b1 = is_vram_hit ? ple_ld_global_cg_u8(blk + 1) : blk[1];
                d_bits = static_cast<unsigned int>(b0) | (static_cast<unsigned int>(b1) << 8);
            }
            const unsigned int d_shfl = __shfl_sync(0xFFFFFFFFu, d_bits, 0);
            const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d_shfl)));
            const int8_t q = static_cast<int8_t>(
                is_vram_hit ? ple_ld_global_cg_u8(blk + 2u + static_cast<uint32_t>(lane))
                            : blk[2u + static_cast<uint32_t>(lane)]);
            dst[b * 32u + static_cast<uint32_t>(lane)] = static_cast<float>(q) * d;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void ple_install_promoted_agx_kernel(
    const uint8_t* prom_rows,
    const uint32_t* prom_set,
    const uint8_t* prom_way,
    const uint32_t* prom_tag4,
    uint8_t* vram_pool,
    uint32_t* tag4,
    uint32_t rb_dev,
    uint32_t count) {
    const uint32_t idx = (static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (idx >= count) return;
    const uint32_t set = ple_ld_global_cg_u32(prom_set + idx);
    const uint32_t way = static_cast<uint32_t>(ple_ld_global_cg_u8(prom_way + idx));
    const size_t slot = (static_cast<size_t>(set) << 2) | static_cast<size_t>(way);
    const uint32_t n_u4 = rb_dev >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(prom_rows + static_cast<size_t>(idx) * static_cast<size_t>(rb_dev));
    uint4* d4 = reinterpret_cast<uint4*>(vram_pool + slot * static_cast<size_t>(rb_dev));
    for (uint32_t i = lane; i < n_u4; i += 32u) d4[i] = ple_ld_global_cg_v4(s4 + i);
    // All writing lanes must fence their payload stores to system scope BEFORE __syncwarp() + lane-0 st.release.sys.
    __threadfence_system();
    __syncwarp();
    if (lane == 0u) {
        const uint32_t new_t4 = ple_ld_global_cg_u32(prom_tag4 + idx);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(tag4 + set), "r"(new_t4) : "memory");
#else
        tag4[set] = new_t4;
#endif
    }
}

// Legacy compatibility kernel retained for existing agx_cuda_parity_test.cu coverage.
__launch_bounds__(256, 4)
__global__ void ple_postops_24cta_sm89_kernel(
    const float* ple_in,
    const float* gate_w,
    const float* up_w,
    float* residual_io,
    int n_tokens, int dim) {
    const int64_t total = static_cast<int64_t>(n_tokens) * static_cast<int64_t>(dim);
    const int64_t gid0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = gid0; idx < total; idx += stride) {
        const int64_t c = idx % dim;
        const float x = ple_in[idx];
        const float gv = x * gate_w[c];
        const float uv = x * up_w[c];
        const float act = __fdiv_rn(gv, 1.0f + expf(-gv)) * uv;
        residual_io[idx] = __fadd_rn(residual_io[idx], act);
    }
}

}  // namespace

void ple_gather_hybrid_vram_uva_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                    const PleVramDevDesc& cache, float* out_fp32, void* stream) noexcept {
    if (n_total_rows <= 0 || row_ids == nullptr || out_fp32 == nullptr || cache.host_uva_ple == nullptr ||
        cache.head_dim == 0u) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((n_total_rows + 1) / 2);
    const uint64_t dst_elems = static_cast<uint64_t>(n_total_rows) * static_cast<uint64_t>(cache.head_dim);
    const bool u32_dst_ok = (dst_elems < (1ull << 31));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (cache.fmt == 0u) {
        ple_gather_hybrid_vram_uva_agx_kernel<0><<<blocks, 64, 0, s>>>(
            row_ids, n_total_rows, cache, out_fp32, u32_dst_ok);
    } else {
        ple_gather_hybrid_vram_uva_agx_kernel<1><<<blocks, 64, 0, s>>>(
            row_ids, n_total_rows, cache, out_fp32, u32_dst_ok);
    }
}

void ple_install_promoted_agx(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                              const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                              uint8_t* d_vram_pool, uint32_t* d_tag4,
                              uint32_t rb_dev, uint32_t count, void* stream) noexcept {
    if (count == 0u || d_prom_rows == nullptr || d_prom_set == nullptr || d_prom_way == nullptr ||
        d_prom_tag4 == nullptr || d_vram_pool == nullptr || d_tag4 == nullptr || (rb_dev & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(d_prom_rows) | reinterpret_cast<uintptr_t>(d_vram_pool)) & 15u) != 0u) {
        return;
    }
    const unsigned blocks = (count + 7u) / 8u;
    ple_install_promoted_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4, d_vram_pool, d_tag4, rb_dev, count);
}

bool try_ple_postops_24cta_sm89(const float* ple_in, const void* gate_w, const void* up_w,
                                float* residual_io, int n_tokens, int dim,
                                int cc, void* stream) noexcept {
    if (cc < 89) return false;
    if (ple_in == nullptr || gate_w == nullptr || up_w == nullptr || residual_io == nullptr) return false;
    if (n_tokens <= 0 || dim <= 0) return false;
    ple_postops_24cta_sm89_kernel<<<24u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        ple_in, static_cast<const float*>(gate_w), static_cast<const float*>(up_w),
        residual_io, n_tokens, dim);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
