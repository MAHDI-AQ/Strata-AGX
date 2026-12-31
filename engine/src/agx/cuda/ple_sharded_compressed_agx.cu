// src/agx/cuda/ple_sharded_compressed_agx.cu - 4-GPU Sharded Compressed VRAM-Resident PLE Kernels
// & Runtime Controller (`STRATA_PLE_VRAM_COMPACT=1|2`: Q8_0 1.88x / Int4-LUT 3.56x over BAR1-P2P).
//
// Self-contained -rdc=false CUDA sidecar TU compiled into `strata_kernels` (strict IEEE FP32/FP16,
// no -use_fast_math). Guarantees:
//   - 0 B ptxas reg-spills across sm_86 and sm_89 (`check_cuda_spills.py` clean).
//   - CUDA-Graph-capture safe gather kernels (`const __grid_constant__` descriptor, 0 alloc/sync).
//   - Strict fail-closed non-P2P shard guard (never dereferences non-P2P remote pointers; zero Xid 31).
//   - Strict Anti-Xid teardown (`OnDevice(d)` + `cudaDeviceSynchronize()` before every `cudaFree`).

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/ple_sharded_compressed.hpp"
#include "strata/agx/ple_vram_cache.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr uint32_t kPleCompactMissRingMask = kPleCompactMissRingCap - 1u;

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_PLE_COMPACT_GRID_CONST const __grid_constant__
#else
#define STRATA_AGX_PLE_COMPACT_GRID_CONST const
#endif

// Asymmetric Normal-4-bit (NF4) LUT in constant memory (preloaded once per warp into registers
// via `kPleInt4LutDev[lane & 15]` and queried via `__shfl_sync` -> 0 STACK, 0 LOCAL, 0 SMEM).
__constant__ float kPleInt4LutDev[16] = {
    -1.00000000f, -0.69619280f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f,  0.00000000f,
     0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
     0.44070983f,  0.56261700f,  0.72295684f,  1.00000000f,
};

// Canonical GGML IQ4_NL codebook for optional host-UVA fallback (register-file shuffle LUT).
__constant__ int8_t kPleIq4NlDev[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ void ple_fast_divmod32_dev(uint32_t x, uint32_t d, uint32_t m, uint32_t sh,
                                                      uint32_t& q_out, uint32_t& r_out) {
    if (d <= 1u) {
        q_out = x;
        r_out = 0u;
        return;
    }
    const uint32_t t = __umulhi(m, x);
    const uint32_t q = (t + ((x - t) >> 1u)) >> sh;
    q_out = q;
    r_out = x - q * d;
}

// Coherent PTX memory ops for mutable row_ids, tag4, and VRAM-pool rows across local/BAR1-P2P shards
// (NEVER __ldg / LDG.E.CONSTANT on dynamically promoted or evicted buffers).
__device__ __forceinline__ uint32_t ple_cmp_ld_global_cv_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ple_cmp_ld_acquire_sys_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t ple_cmp_ld_global_cg_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ple_cmp_ld_global_cg_u16(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint16_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ple_cmp_ld_global_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 ple_cmp_ld_global_cg_v2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void ple_cmp_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

// Constant-index shard selector: avoids dynamic indexing into the kernel-param array so ptxas
// keeps PleShardedDevDesc purely in constant bank (0 B ptxas reg-spills on sm_86 & sm_89).
__device__ __forceinline__ void select_sharded_ple_desc(
    const PleShardedDevDesc& c, uint32_t shard,
    const uint32_t*& out_tag4, const uint8_t*& out_pool,
    uint32_t& out_n_sets, uint32_t& out_div_mul, uint32_t& out_div_sh,
    uint8_t& out_p2p) {
    switch (shard) {
        case 0u:
            out_tag4 = c.shards[0].tag4; out_pool = c.shards[0].vram_pool;
            out_n_sets = c.shards[0].n_sets; out_div_mul = c.shards[0].div_mul;
            out_div_sh = c.shards[0].div_sh; out_p2p = c.shards[0].p2p_readable;
            break;
        case 1u:
            out_tag4 = c.shards[1].tag4; out_pool = c.shards[1].vram_pool;
            out_n_sets = c.shards[1].n_sets; out_div_mul = c.shards[1].div_mul;
            out_div_sh = c.shards[1].div_sh; out_p2p = c.shards[1].p2p_readable;
            break;
        case 2u:
            out_tag4 = c.shards[2].tag4; out_pool = c.shards[2].vram_pool;
            out_n_sets = c.shards[2].n_sets; out_div_mul = c.shards[2].div_mul;
            out_div_sh = c.shards[2].div_sh; out_p2p = c.shards[2].p2p_readable;
            break;
        case 3u:
            out_tag4 = c.shards[3].tag4; out_pool = c.shards[3].vram_pool;
            out_n_sets = c.shards[3].n_sets; out_div_mul = c.shards[3].div_mul;
            out_div_sh = c.shards[3].div_sh; out_p2p = c.shards[3].p2p_readable;
            break;
        case 4u:
            out_tag4 = c.shards[4].tag4; out_pool = c.shards[4].vram_pool;
            out_n_sets = c.shards[4].n_sets; out_div_mul = c.shards[4].div_mul;
            out_div_sh = c.shards[4].div_sh; out_p2p = c.shards[4].p2p_readable;
            break;
        case 5u:
            out_tag4 = c.shards[5].tag4; out_pool = c.shards[5].vram_pool;
            out_n_sets = c.shards[5].n_sets; out_div_mul = c.shards[5].div_mul;
            out_div_sh = c.shards[5].div_sh; out_p2p = c.shards[5].p2p_readable;
            break;
        case 6u:
            out_tag4 = c.shards[6].tag4; out_pool = c.shards[6].vram_pool;
            out_n_sets = c.shards[6].n_sets; out_div_mul = c.shards[6].div_mul;
            out_div_sh = c.shards[6].div_sh; out_p2p = c.shards[6].p2p_readable;
            break;
        default:
            out_tag4 = c.shards[7].tag4; out_pool = c.shards[7].vram_pool;
            out_n_sets = c.shards[7].n_sets; out_div_mul = c.shards[7].div_mul;
            out_div_sh = c.shards[7].div_sh; out_p2p = c.shards[7].p2p_readable;
            break;
    }
}

// Warp-uniform O(1) sharded VRAM lookup with fail-closed non-P2P host-UVA fallback.
// Returns `is_hit` (uniform across all 32 lanes) and `src_ptr` (VRAM compressed row on hit,
// or host UVA row on miss / non-P2P shard).
__device__ __forceinline__ const uint8_t* ple_sharded_lookup_warp(
    const PleShardedDevDesc& c, uint32_t r, int lane, bool& is_hit_out) {
    uintptr_t tag4_addr = 0u;
    uintptr_t pool_addr = 0u;
    uint32_t set_val = 0u;
    uint32_t tag_val = 0u;
    uint8_t p2p_val = 0u;
    if (lane == 0) {
        uint32_t shard = 0u;
        uint32_t local_r = r;
        if (c.n_shards > 1u) {
            if (c.shard_pow2 > 0u) {
                shard = r & ((1u << c.shard_pow2) - 1u);
                local_r = r >> c.shard_pow2;
            } else {
                ple_fast_divmod32_dev(r, static_cast<uint32_t>(c.n_shards),
                                      c.shard_div_mul, c.shard_div_sh, local_r, shard);
            }
        }
        const uint32_t* tag4_ptr = nullptr;
        const uint8_t* pool_ptr = nullptr;
        uint32_t n_sets = 0u;
        uint32_t div_mul = 0u;
        uint32_t div_sh = 0u;
        select_sharded_ple_desc(c, shard, tag4_ptr, pool_ptr, n_sets, div_mul, div_sh, p2p_val);

        if (p2p_val != 0u && tag4_ptr != nullptr && pool_ptr != nullptr && n_sets > 0u) {
            uint32_t q = 0u;
            ple_fast_divmod32_dev(local_r, n_sets, div_mul, div_sh, q, set_val);
            tag_val = q & 0xFFu;
            tag4_addr = reinterpret_cast<uintptr_t>(tag4_ptr + set_val);
            pool_addr = reinterpret_cast<uintptr_t>(pool_ptr);
        }
    }
    // Warp-wide ld.acquire.sys on tag4[set] so all 32 lanes establish a .sys acquire ordering edge
    // before reading compressed row payloads (coalesced single 4B transaction across the warp).
    const uint32_t t4_lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tag4_addr & 0xFFFFFFFFull), 0);
    const uint32_t t4_hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(tag4_addr >> 32u), 0);
    const uintptr_t t4_addr_w = (static_cast<uintptr_t>(t4_hi) << 32u) | static_cast<uintptr_t>(t4_lo);
    uint32_t t4 = 0u;
    if (t4_addr_w != 0u) {
        t4 = ple_cmp_ld_acquire_sys_u32(reinterpret_cast<const uint32_t*>(t4_addr_w));
    }

    uintptr_t src_addr = 0u;
    uint32_t hit_flag = 0u;
    if (lane == 0) {
        if (tag4_addr != 0u) {
            const uint32_t x = t4 ^ (tag_val * 0x01010101u);
            const uint32_t nz = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
            const uint32_t eq = ~nz & 0x80808080u;
            if (eq != 0u) {
                const uint32_t way = static_cast<uint32_t>(__ffs(static_cast<int>(eq)) - 1) >> 3u;
                const size_t slot = (static_cast<size_t>(set_val) << 2u) | static_cast<size_t>(way);
                src_addr = reinterpret_cast<uintptr_t>(
                    reinterpret_cast<const uint8_t*>(pool_addr) + slot * static_cast<size_t>(c.rb_dev));
                hit_flag = 1u;
            }
        }

        if (hit_flag == 0u) {
            src_addr = reinterpret_cast<uintptr_t>(
                c.host_uva_ple + static_cast<size_t>(r) * static_cast<size_t>(c.rb_host));
            // Only log promotion misses for reachable shards (avoid miss-ring storms on disabled peers).
            if (p2p_val != 0u && c.miss_head != nullptr && c.miss_ring != nullptr) {
                const uint32_t pos = atomicAdd(c.miss_head, 1u) & kPleCompactMissRingMask;
                c.miss_ring[pos] = r;
            }
        }
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(src_addr & 0xFFFFFFFFull), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(src_addr >> 32u), 0);
    is_hit_out = (__shfl_sync(0xFFFFFFFFu, hit_flag, 0) != 0u);
    return reinterpret_cast<const uint8_t*>((static_cast<uintptr_t>(hi) << 32u) | static_cast<uintptr_t>(lo));
}

// Alignment-safe float4 store helper: emits STG.E.128 when dst is 16B-aligned, scalar fallback otherwise.
__device__ __forceinline__ void ple_store_float4_safe(float* __restrict__ dst, uint32_t idx4, float4 v) {
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        reinterpret_cast<float4*>(dst)[idx4] = v;
    } else {
        const uint32_t base = idx4 << 2u;
        dst[base + 0u] = v.x;
        dst[base + 1u] = v.y;
        dst[base + 2u] = v.z;
        dst[base + 3u] = v.w;
    }
}

// Warp-convergent host-UVA miss fallback supporting BF16 (0), GGML Q8_0 (1), and GGML IQ4_NL (2).
__device__ __forceinline__ void ple_dequant_host_uva_warp(
    const uint8_t* __restrict__ src, uint32_t hd, uint8_t host_fmt,
    int lane, float* __restrict__ dst) {
    if (host_fmt == 0u) {
        // BF16: exact top-16-bit widening (uint2 -> float4, 0-ULP identical to bf16_dequant_row).
        const uint32_t hd4 = hd >> 2u;
        const bool src_aligned8 = ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u);
        for (uint32_t i = static_cast<uint32_t>(lane); i < hd4; i += 32u) {
            float f0, f1, f2, f3;
            if (src_aligned8) {
                const uint2 v = __ldg(reinterpret_cast<const uint2*>(src) + i);
                f0 = __uint_as_float((v.x & 0xFFFFu) << 16u);
                f1 = __uint_as_float(v.x & 0xFFFF0000u);
                f2 = __uint_as_float((v.y & 0xFFFFu) << 16u);
                f3 = __uint_as_float(v.y & 0xFFFF0000u);
            } else {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src) + (i << 2u);
                f0 = __uint_as_float(static_cast<uint32_t>(__ldg(s16 + 0u)) << 16u);
                f1 = __uint_as_float(static_cast<uint32_t>(__ldg(s16 + 1u)) << 16u);
                f2 = __uint_as_float(static_cast<uint32_t>(__ldg(s16 + 2u)) << 16u);
                f3 = __uint_as_float(static_cast<uint32_t>(__ldg(s16 + 3u)) << 16u);
            }
            ple_store_float4_safe(dst, i, make_float4(f0, f1, f2, f3));
        }
    } else if (host_fmt == 1u) {
        // GGML Q8_0 (34 B/32 elems: fp16 d + int8 qs[32]).
        const uint32_t nblk = hd >> 5u;
        for (uint32_t b = 0u; b < nblk; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 34u;
            unsigned int d_bits = 0u;
            if (lane == 0) {
                d_bits = static_cast<unsigned int>(__ldg(blk)) | (static_cast<unsigned int>(__ldg(blk + 1)) << 8u);
            }
            const unsigned int d_shfl = __shfl_sync(0xFFFFFFFFu, d_bits, 0);
            const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d_shfl)));
            const int8_t q = static_cast<int8_t>(__ldg(blk + 2 + lane));
            dst[b * 32u + static_cast<uint32_t>(lane)] = static_cast<float>(q) * d;
        }
    } else {
        // GGML IQ4_NL (18 B/32 elems: fp16 d + split-half 4-bit qs[16]).
        const float my_iq4 = static_cast<float>(kPleIq4NlDev[lane & 15]);
        const uint32_t nblk = hd >> 5u;
        for (uint32_t b = 0u; b < nblk; ++b) {
            const uint8_t* blk = src + static_cast<size_t>(b) * 18u;
            unsigned int d_bits = 0u;
            if (lane == 0) {
                d_bits = static_cast<unsigned int>(__ldg(blk)) | (static_cast<unsigned int>(__ldg(blk + 1)) << 8u);
            }
            const unsigned int d_shfl = __shfl_sync(0xFFFFFFFFu, d_bits, 0);
            const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(d_shfl)));
            const uint8_t qbyte = __ldg(blk + 2 + (lane & 15));
            const int code = (lane < 16) ? static_cast<int>(qbyte & 0x0Fu) : static_cast<int>(qbyte >> 4u);
            const float cv = __shfl_sync(0xFFFFFFFFu, my_iq4, code);
            dst[b * 32u + static_cast<uint32_t>(lane)] = d * cv;
        }
    }
}

// =================================================================================================
// Vectorized 0-Reg-Spill Sharded Q8_0 Gather + Dequant Kernel (1.0625 B/elem -> 1.88x capacity)
// =================================================================================================
// 1 warp (32 lanes) per PLE row -> 8 rows/CTA (256 threads).
// For head_dim=128: each lane reads 1 coalesced uint32_t (4x int8_t = 128 B across warp) +
// lanes 0..3 load 4 fp16 block scales (8 B) -> __shfl_sync broadcast -> 1x STG.E.128 (float4).
__launch_bounds__(256, 4)
__global__ void ple_gather_q8_0_sharded_agx_kernel(
    const uint32_t* __restrict__ row_ids,
    int64_t n_total_rows,
    STRATA_AGX_PLE_COMPACT_GRID_CONST PleShardedDevDesc c,
    float* __restrict__ out_fp32) {
    const int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_total_rows) return;

    const uint32_t hd = c.head_dim;
    const uint32_t r = ple_cmp_ld_global_cv_u32(row_ids + warp_global);
    float* dst = out_fp32 + static_cast<size_t>(warp_global) * static_cast<size_t>(hd);
    if (static_cast<uint64_t>(r) >= c.n_rows) {
        const uint32_t hd4 = hd >> 2u;
        for (uint32_t i = static_cast<uint32_t>(lane); i < hd4; i += 32u) {
            ple_store_float4_safe(dst, i, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    bool is_hit = false;
    const uint8_t* src = ple_sharded_lookup_warp(c, r, lane, is_hit);
    if (!is_hit) {
        ple_dequant_host_uva_warp(src, hd, c.host_fmt, lane, dst);
        return;
    }

    const uint32_t nblk = hd >> 5u;
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(src);
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(src + hd);
    for (uint32_t base = 0u; base < hd; base += 128u) {
        const uint32_t blk_base = base >> 5u;
        const uint32_t elem0 = base + (static_cast<uint32_t>(lane) << 2u);
        const bool valid = (elem0 < hd);

        unsigned int d_bits = 0u;
        if (lane < 4 && (blk_base + static_cast<uint32_t>(lane)) < nblk) {
            d_bits = static_cast<unsigned int>(ple_cmp_ld_global_cg_u16(sc16 + blk_base + static_cast<uint32_t>(lane)));
        }
        const unsigned int my_d_bits = __shfl_sync(0xFFFFFFFFu, d_bits, lane >> 3);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(my_d_bits)));

        if (valid) {
            const uint32_t p = ple_cmp_ld_global_cg_u32(qs32 + (elem0 >> 2u));
            const int8_t q0 = static_cast<int8_t>(p & 0xFFu);
            const int8_t q1 = static_cast<int8_t>((p >> 8u) & 0xFFu);
            const int8_t q2 = static_cast<int8_t>((p >> 16u) & 0xFFu);
            const int8_t q3 = static_cast<int8_t>((p >> 24u) & 0xFFu);
            ple_store_float4_safe(dst, elem0 >> 2u, make_float4(
                static_cast<float>(q0) * d,
                static_cast<float>(q1) * d,
                static_cast<float>(q2) * d,
                static_cast<float>(q3) * d));
        }
    }
}

// =================================================================================================
// Vectorized 0-Reg-Spill Sharded Int4-LUT (NF4) Gather + Dequant Kernel (0.5625 B/elem -> 3.56x capacity)
// =================================================================================================
// 1 warp (32 lanes) per PLE row -> 8 rows/CTA (256 threads).
// Uses warp-register-file LUT (`__shfl_sync(0xFFFFFFFFu, my_lut, nibble)`): 0 SMEM, 0 STACK,
// 0 B ptxas reg-spills, zero constant-bank replay serialization across divergent lanes.
// For head_dim=128: each lane reads 1 coalesced uint16_t (4 nibbles = 64 B across warp) +
// lanes 0..3 load 4 signed fp16 block scales (8 B) -> 4x SHFL.IDX -> 4x FMUL -> 1x STG.E.128.
__launch_bounds__(256, 4)
__global__ void ple_gather_int4_sharded_agx_kernel(
    const uint32_t* __restrict__ row_ids,
    int64_t n_total_rows,
    STRATA_AGX_PLE_COMPACT_GRID_CONST PleShardedDevDesc c,
    float* __restrict__ out_fp32) {
    const int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_total_rows) return;

    const uint32_t hd = c.head_dim;
    const uint32_t r = ple_cmp_ld_global_cv_u32(row_ids + warp_global);
    float* dst = out_fp32 + static_cast<size_t>(warp_global) * static_cast<size_t>(hd);
    if (static_cast<uint64_t>(r) >= c.n_rows) {
        const uint32_t hd4 = hd >> 2u;
        for (uint32_t i = static_cast<uint32_t>(lane); i < hd4; i += 32u) {
            ple_store_float4_safe(dst, i, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    bool is_hit = false;
    const uint8_t* src = ple_sharded_lookup_warp(c, r, lane, is_hit);
    if (!is_hit) {
        ple_dequant_host_uva_warp(src, hd, c.host_fmt, lane, dst);
        return;
    }

    const float my_lut = kPleInt4LutDev[lane & 15];
    const uint32_t nblk = hd >> 5u;
    const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(src);
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(src + (hd >> 1u));

    for (uint32_t base = 0u; base < hd; base += 128u) {
        const uint32_t blk_base = base >> 5u;
        const uint32_t elem0 = base + (static_cast<uint32_t>(lane) << 2u);
        const bool valid = (elem0 < hd);

        unsigned int d_bits = 0u;
        if (lane < 4 && (blk_base + static_cast<uint32_t>(lane)) < nblk) {
            d_bits = static_cast<unsigned int>(ple_cmp_ld_global_cg_u16(sc16 + blk_base + static_cast<uint32_t>(lane)));
        }
        const unsigned int my_d_bits = __shfl_sync(0xFFFFFFFFu, d_bits, lane >> 3);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(my_d_bits)));

        const uint32_t packed = valid ? static_cast<uint32_t>(ple_cmp_ld_global_cg_u16(qs16 + (elem0 >> 2u))) : 0u;
        // All 32 lanes participate unconditionally in __shfl_sync (safe for head_dim=160 tails).
        const float v0 = __shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>(packed & 0x0Fu));
        const float v1 = __shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((packed >> 4u) & 0x0Fu));
        const float v2 = __shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((packed >> 8u) & 0x0Fu));
        const float v3 = __shfl_sync(0xFFFFFFFFu, my_lut, static_cast<int>((packed >> 12u) & 0x0Fu));

        if (valid) {
            ple_store_float4_safe(dst, elem0 >> 2u, make_float4(v0 * d, v1 * d, v2 * d, v3 * d));
        }
    }
}

// =================================================================================================
// Vectorized 0-Reg-Spill Compact Row Promoter Install Kernel (136 B Q8_0, 72 B Int4-LUT, any 4B-aligned)
// =================================================================================================
// All writing lanes emit __threadfence_system() BEFORE __syncwarp() + lane-0 st.release.sys on
// `tag4[set]` so concurrent local and remote BAR1-P2P readers (`ld.acquire.sys`) never observe
// a tag before the compressed row payload has drained to owning GDDR6X.
__launch_bounds__(256, 4)
__global__ void ple_install_promoted_compact_agx_kernel(
    const uint8_t* __restrict__ prom_rows,
    const uint32_t* __restrict__ prom_set,
    const uint8_t* __restrict__ prom_way,
    const uint32_t* __restrict__ prom_tag4,
    uint8_t* __restrict__ vram_pool,
    uint32_t* __restrict__ tag4,
    uint32_t rb_dev,
    uint32_t count) {
    const uint32_t idx = (static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (idx >= count) return;

    const uint32_t set = ple_cmp_ld_global_cg_u32(prom_set + idx);
    const uint32_t way = static_cast<uint32_t>(ple_cmp_ld_global_cg_u8(prom_way + idx));
    const size_t slot = (static_cast<size_t>(set) << 2u) | static_cast<size_t>(way);
    const uint8_t* src_row = prom_rows + static_cast<size_t>(idx) * static_cast<size_t>(rb_dev);
    uint8_t* dst_row = vram_pool + slot * static_cast<size_t>(rb_dev);

    const bool aligned8 = (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 7u) == 0u);
    if ((rb_dev & 7u) == 0u && aligned8) {
        const uint32_t n_u2 = rb_dev >> 3u;
        const uint2* s2 = reinterpret_cast<const uint2*>(src_row);
        uint2* d2 = reinterpret_cast<uint2*>(dst_row);
        for (uint32_t i = lane; i < n_u2; i += 32u) d2[i] = ple_cmp_ld_global_cg_v2(s2 + i);
    } else {
        const uint32_t n_u1 = rb_dev >> 2u;
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_row);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_row);
        for (uint32_t i = lane; i < n_u1; i += 32u) d1[i] = ple_cmp_ld_global_cg_u32(s1 + i);
    }
    __threadfence_system();
    __syncwarp();
    if (lane == 0u) {
        const uint32_t new_t4 = ple_cmp_ld_global_cg_u32(prom_tag4 + idx);
        ple_cmp_st_release_sys_u32(tag4 + set, new_t4);
    }
}

}  // namespace

void ple_gather_q8_0_sharded_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                 const PleShardedDevDesc& cache, float* out_fp32, void* stream) noexcept {
    if (n_total_rows <= 0 || row_ids == nullptr || out_fp32 == nullptr || cache.host_uva_ple == nullptr ||
        cache.head_dim == 0u || (cache.head_dim & 31u) != 0u || cache.n_rows == 0ull ||
        cache.n_shards == 0u || cache.n_shards > kPleCompactMaxShards ||
        cache.rb_dev == 0u || (cache.rb_dev & 3u) != 0u || cache.rb_host == 0u) {
        return;
    }
    if (((reinterpret_cast<uintptr_t>(row_ids) | reinterpret_cast<uintptr_t>(out_fp32)) & 3u) != 0u) return;
    const int64_t blocks64 = (n_total_rows + 7) / 8;
    if (blocks64 <= 0 || blocks64 > 0x7FFFFFFFll) return;
    ple_gather_q8_0_sharded_agx_kernel<<<static_cast<unsigned>(blocks64), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        row_ids, n_total_rows, cache, out_fp32);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] ple_gather_q8_0_sharded_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

void ple_gather_int4_sharded_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                 const PleShardedDevDesc& cache, float* out_fp32, void* stream) noexcept {
    if (n_total_rows <= 0 || row_ids == nullptr || out_fp32 == nullptr || cache.host_uva_ple == nullptr ||
        cache.head_dim == 0u || (cache.head_dim & 31u) != 0u || cache.n_rows == 0ull ||
        cache.n_shards == 0u || cache.n_shards > kPleCompactMaxShards ||
        cache.rb_dev == 0u || (cache.rb_dev & 3u) != 0u || cache.rb_host == 0u) {
        return;
    }
    if (((reinterpret_cast<uintptr_t>(row_ids) | reinterpret_cast<uintptr_t>(out_fp32)) & 3u) != 0u) return;
    const int64_t blocks64 = (n_total_rows + 7) / 8;
    if (blocks64 <= 0 || blocks64 > 0x7FFFFFFFll) return;
    ple_gather_int4_sharded_agx_kernel<<<static_cast<unsigned>(blocks64), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        row_ids, n_total_rows, cache, out_fp32);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] ple_gather_int4_sharded_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

void ple_gather_sharded_compressed_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                       const PleShardedDevDesc& cache, float* out_fp32, void* stream) noexcept {
    if (cache.vram_mode == static_cast<uint8_t>(PleCompactMode::Int4Lut)) {
        ple_gather_int4_sharded_agx(row_ids, n_total_rows, cache, out_fp32, stream);
    } else {
        ple_gather_q8_0_sharded_agx(row_ids, n_total_rows, cache, out_fp32, stream);
    }
}

void ple_install_promoted_compact_agx(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                                      const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                                      uint8_t* d_vram_pool, uint32_t* d_tag4,
                                      uint32_t rb_dev, uint32_t count, void* stream) noexcept {
    if (count == 0u || d_prom_rows == nullptr || d_prom_set == nullptr || d_prom_way == nullptr ||
        d_prom_tag4 == nullptr || d_vram_pool == nullptr || d_tag4 == nullptr ||
        rb_dev == 0u || (rb_dev & 3u) != 0u) {
        return;
    }
    if (((reinterpret_cast<uintptr_t>(d_prom_rows) | reinterpret_cast<uintptr_t>(d_prom_set) |
          reinterpret_cast<uintptr_t>(d_prom_tag4) | reinterpret_cast<uintptr_t>(d_vram_pool) |
          reinterpret_cast<uintptr_t>(d_tag4)) & 3u) != 0u) {
        return;
    }
    const unsigned blocks = (count + 7u) / 8u;
    ple_install_promoted_compact_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4, d_vram_pool, d_tag4, rb_dev, count);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] ple_install_promoted_compact_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

}  // namespace strata::agx::cuda

// =================================================================================================
// Runtime 4-GPU Sharded Compressed PLE Cache Controller (Anti-Xid Clean + Capture Safe)
// =================================================================================================

namespace strata::agx {

struct ShardedCompressedPleCache::Impl {
    struct ShardAlloc {
        int          device = -1;
        bool         p2p_readable = false;
        uint32_t     n_sets = 0u;
        PleFastDiv32 set_div{};
        uint64_t     local_n_rows = 0ull;
        uint64_t     pool_bytes = 0ull;
        uint64_t     tag_bytes = 0ull;
        uint32_t*    d_tag4 = nullptr;
        uint8_t*     d_vram_pool = nullptr;
        uint8_t*     d_prom_rows = nullptr;
        uint32_t*    d_prom_set = nullptr;
        uint8_t*     d_prom_way = nullptr;
        uint32_t*    d_prom_tag4 = nullptr;
        uint8_t*     h_prom_rows = nullptr;
        uint32_t*    h_prom_set = nullptr;
        uint8_t*     h_prom_way = nullptr;
        uint32_t*    h_prom_tag4 = nullptr;
        cudaEvent_t  prom_copy_done = nullptr;
        bool         prom_copy_in_flight = false;
        cudaStream_t install_stream = nullptr;
        PleCompactShardDir dir;
    };

    bool active = false;
    int primary_dev = 0;
    const uint8_t* host_raw = nullptr;
    uint64_t n_rows = 0ull;
    uint64_t table_bytes = 0ull;
    uint32_t rb_dev = 0u;
    uint32_t rb_host = 0u;
    uint32_t head_dim = 128u;
    PleHostTableFormat host_fmt = PleHostTableFormat::BF16;
    PleCompactMode compact_mode = PleCompactMode::Off;
    PleFastDiv32 shard_div{};
    uint8_t shard_pow2 = 0u;

    std::vector<ShardAlloc> shards;
    cuda::PleShardedDevDesc dev_desc{};
    std::vector<void*> uva_reg_ptrs;

    uint32_t* d_miss_head = nullptr;
    uint32_t* h_miss_ring = nullptr;
    uint32_t* m_miss_ring = nullptr;
    uint32_t* h_miss_head = nullptr;
    cudaEvent_t primary_sync_ev = nullptr;

    std::mutex mu;
    std::mutex promo_mu;
    std::mutex dir_mu;
    std::condition_variable cv;
    bool wake_req = false;
    std::atomic<bool> stop_promoter{false};
    std::thread promoter;
    uint32_t miss_tail = 0u;
    std::vector<PleCompactPromoteItem> staged_items;
    std::atomic<bool> staged_ready{false};
    std::atomic<uint64_t> promoted_total{0ull};
    std::atomic<uint64_t> misses_total{0ull};

    bool try_register_uva_flags(uintptr_t reg_start, size_t reg_bytes, unsigned int flags,
                                void*& out_base_dev_ptr, cudaError_t& out_err) {
        out_base_dev_ptr = nullptr;
        out_err = cudaSuccess;
        auto cleanup_partial = [&] {
            for (void* p : uva_reg_ptrs) {
                if (p != nullptr) (void) cudaHostUnregister(p);
            }
            uva_reg_ptrs.clear();
            (void) cudaGetLastError();
        };

        cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(reg_start), reg_bytes, flags);
        if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered) {
            if (e == cudaSuccess) uva_reg_ptrs.push_back(reinterpret_cast<void*>(reg_start));
            else (void) cudaGetLastError();
            void* dp = nullptr;
            const cudaError_t dp_e = cudaHostGetDevicePointer(&dp, reinterpret_cast<void*>(reg_start), 0);
            if (dp_e == cudaSuccess && dp != nullptr) {
                out_base_dev_ptr = dp;
                return true;
            }
            out_err = (dp_e != cudaSuccess) ? dp_e : cudaErrorInvalidValue;
            cleanup_partial();
            return false;
        }
        out_err = e;
        (void) cudaGetLastError();

        constexpr size_t kChunkBytes = size_t(1) << 30u;
        if (reg_bytes <= kChunkBytes) return false;
        void* dp0 = nullptr;
        for (size_t off = 0; off < reg_bytes; off += kChunkBytes) {
            const size_t chunk = std::min<size_t>(kChunkBytes, reg_bytes - off);
            void* cptr = reinterpret_cast<void*>(reg_start + off);
            const cudaError_t ce = cudaHostRegister(cptr, chunk, flags);
            if (ce != cudaSuccess && ce != cudaErrorHostMemoryAlreadyRegistered) {
                out_err = ce;
                cleanup_partial();
                return false;
            }
            if (ce == cudaSuccess) uva_reg_ptrs.push_back(cptr);
            else (void) cudaGetLastError();
            void* dpi = nullptr;
            const cudaError_t dpe = cudaHostGetDevicePointer(&dpi, cptr, 0);
            if (dpe != cudaSuccess || dpi == nullptr) {
                out_err = (dpe != cudaSuccess) ? dpe : cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
            if (off == 0) {
                dp0 = dpi;
            } else if (reinterpret_cast<uintptr_t>(dpi) != reinterpret_cast<uintptr_t>(dp0) + off) {
                out_err = cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
        }
        out_base_dev_ptr = dp0;
        return dp0 != nullptr;
    }

    void promoter_loop() {
        std::vector<uint32_t> cands;
        cands.reserve(2048);
        std::vector<PleCompactPromoteItem> batch;
        batch.reserve(kPleCompactPromoteMax);
        while (!stop_promoter.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                    return stop_promoter.load(std::memory_order_acquire) || wake_req;
                });
                wake_req = false;
            }
            if (stop_promoter.load(std::memory_order_acquire)) break;
            if (staged_ready.load(std::memory_order_acquire)) continue;

            cands.clear();
            volatile uint32_t* const ring = h_miss_ring;
            if (ring == nullptr) continue;
            constexpr uint32_t kDrainMax = 2048u;
            uint32_t scanned = 0u;
            for (; scanned < kDrainMax; ++scanned) {
                const uint32_t idx = (miss_tail + scanned) & (kPleCompactMissRingCap - 1u);
                const uint32_t r = ring[idx];
                if (r == kPleCompactMissEmpty) break;
                ring[idx] = kPleCompactMissEmpty;
                cands.push_back(r);
            }
            miss_tail += scanned;
            if (cands.empty()) continue;
            misses_total.fetch_add(cands.size(), std::memory_order_relaxed);

            batch.clear();
            std::vector<uint64_t> used_keys;
            used_keys.reserve(kPleCompactPromoteMax);
            const uint32_t ns = static_cast<uint32_t>(shards.size());
            {
                std::lock_guard<std::mutex> dlk(dir_mu);
                for (uint32_t r : cands) {
                    if (batch.size() >= kPleCompactPromoteMax) break;
                    if (static_cast<uint64_t>(r) >= n_rows) continue;
                    uint32_t sh = 0u, lrow = 0u;
                    ple_sharded_route_row(r, ns, shard_pow2, shard_div, sh, lrow);
                    if (sh >= shards.size() || !shards[sh].p2p_readable) continue;
                    uint32_t set = 0u;
                    uint8_t tag = 0u;
                    shards[sh].dir.decompose(lrow, set, tag);
                    (void) tag;
                    const uint64_t key = (static_cast<uint64_t>(sh) << 32u) | static_cast<uint64_t>(set);
                    if (std::find(used_keys.begin(), used_keys.end(), key) != used_keys.end()) continue;
                    PleCompactPromoteItem item{};
                    if (shards[sh].dir.consider_miss(r, lrow, sh, item, false)) {
                        used_keys.push_back(key);
                        batch.push_back(item);
                    }
                }
            }
            if (!batch.empty()) {
                std::lock_guard<std::mutex> plk(promo_mu);
                staged_items = std::move(batch);
                staged_ready.store(true, std::memory_order_release);
            }
        }
    }

    void install_items_on_shards(const std::vector<PleCompactPromoteItem>& items,
                                 cudaStream_t primary_stream) noexcept {
        if (items.empty() || !active) return;

        // Check whether any item targets a remote BAR1-P2P shard; if so, record a completion
        // fence on primary_dev/primary_stream BEFORE overwriting any remote vram_pool[slot]
        // so in-flight GPU0 gather kernels can never observe torn half-old/half-new embeddings.
        bool has_remote = false;
        for (const auto& it : items) {
            if (it.shard < shards.size() && shards[it.shard].p2p_readable &&
                shards[it.shard].device != primary_dev) {
                has_remote = true;
                break;
            }
        }
        bool primary_ev_recorded = false;
        if (has_remote) {
            const strata::core::OnDevice on_p(primary_dev);
            if (primary_sync_ev != nullptr && cudaEventRecord(primary_sync_ev, primary_stream) == cudaSuccess) {
                primary_ev_recorded = true;
            } else {
                (void) cudaGetLastError();
                (void) cudaStreamSynchronize(primary_stream);
                (void) cudaGetLastError();
            }
        }

        for (size_t sh = 0; sh < shards.size(); ++sh) {
            ShardAlloc& sa = shards[sh];
            if (!sa.p2p_readable || sa.d_vram_pool == nullptr || sa.h_prom_rows == nullptr) continue;
            uint32_t cnt = 0u;
            for (const auto& it : items) {
                if (it.shard == sh && cnt < kPleCompactPromoteMax) ++cnt;
            }
            if (cnt == 0u) continue;

            const strata::core::OnDevice on(sa.device);
            if (sa.prom_copy_in_flight && sa.prom_copy_done != nullptr) {
                (void) cudaEventSynchronize(sa.prom_copy_done);
                sa.prom_copy_in_flight = false;
            }

            cnt = 0u;
            for (const auto& it : items) {
                if (it.shard != sh || cnt >= kPleCompactPromoteMax) continue;
                uint8_t* dst = sa.h_prom_rows + static_cast<size_t>(cnt) * static_cast<size_t>(rb_dev);
                const uint8_t* src_host = host_raw + static_cast<size_t>(it.global_row_id) * static_cast<size_t>(rb_host);
                ple_encode_host_row_to_compact(src_host, host_fmt, compact_mode, head_dim, dst);
                sa.h_prom_set[cnt] = it.set;
                sa.h_prom_way[cnt] = it.way;
                sa.h_prom_tag4[cnt] = it.new_tag4;
                ++cnt;
            }

            // On primary_dev, always use primary_stream (including stream 0 when primary_stream == nullptr)
            // so installs serialize strictly with primary_dev gathers. Remote shards use sa.install_stream
            // ordered after primary_sync_ev.
            cudaStream_t st = (sa.device == primary_dev) ? primary_stream : sa.install_stream;
            auto record_or_sync_prom = [&]() {
                if (sa.prom_copy_done != nullptr && cudaEventRecord(sa.prom_copy_done, st) == cudaSuccess) {
                    sa.prom_copy_in_flight = true;
                } else {
                    (void) cudaGetLastError();
                    (void) cudaStreamSynchronize(st);
                    (void) cudaGetLastError();
                    sa.prom_copy_in_flight = false;
                }
            };
            if (cudaMemcpyAsync(sa.d_prom_rows, sa.h_prom_rows, static_cast<size_t>(cnt) * rb_dev,
                                cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(sa.d_prom_set, sa.h_prom_set, static_cast<size_t>(cnt) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(sa.d_prom_way, sa.h_prom_way, static_cast<size_t>(cnt) * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(sa.d_prom_tag4, sa.h_prom_tag4, static_cast<size_t>(cnt) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                (void) cudaGetLastError();
                record_or_sync_prom();
                continue;
            }
            if (sa.device != primary_dev && primary_ev_recorded) {
                if (cudaStreamWaitEvent(st, primary_sync_ev, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    const strata::core::OnDevice on_p(primary_dev);
                    (void) cudaStreamSynchronize(primary_stream);
                    (void) cudaGetLastError();
                }
            }
            cuda::ple_install_promoted_compact_agx(
                sa.d_prom_rows, sa.d_prom_set, sa.d_prom_way, sa.d_prom_tag4,
                sa.d_vram_pool, sa.d_tag4, rb_dev, cnt, st);
            if (cudaGetLastError() != cudaSuccess) {
                record_or_sync_prom();
                continue;
            }
            record_or_sync_prom();
            if (sa.device != primary_dev) {
                // Ensure remote shard install is visible across BAR1-P2P before primary GPU graphs execute.
                (void) cudaStreamSynchronize(st);
                sa.prom_copy_in_flight = false;
            }
            promoted_total.fetch_add(cnt, std::memory_order_relaxed);
        }
    }

    // Strict Anti-Xid teardown: join promoter thread, sync primary_dev FIRST (even if dropped from
    // shards) so zero BAR1-P2P gather kernels read freed peer VRAM, then OnDevice(d) +
    // cudaDeviceSynchronize() before destroying streams/events or freeing any device memory.
    void cleanup() {
        active = false;
        ple_set_pre_close_hook(nullptr);
        stop_promoter.store(true, std::memory_order_release);
        cv.notify_all();
        if (promoter.joinable()) promoter.join();

        if (primary_dev >= 0) {
            const strata::core::OnDevice on_p(primary_dev);
            (void) cudaDeviceSynchronize();
            if (primary_sync_ev) {
                (void) cudaEventDestroy(primary_sync_ev);
                primary_sync_ev = nullptr;
            }
            (void) cudaGetLastError();
        }

        for (auto& sa : shards) {
            if (sa.device < 0) continue;
            const strata::core::OnDevice on(sa.device);
            (void) cudaDeviceSynchronize();
            if (sa.install_stream) {
                (void) cudaStreamSynchronize(sa.install_stream);
                (void) cudaStreamDestroy(sa.install_stream);
                sa.install_stream = nullptr;
            }
            if (sa.prom_copy_done) {
                (void) cudaEventDestroy(sa.prom_copy_done);
                sa.prom_copy_done = nullptr;
            }
            sa.prom_copy_in_flight = false;
            if (sa.d_tag4)      { (void) cudaFree(sa.d_tag4);      sa.d_tag4 = nullptr; }
            if (sa.d_vram_pool) { (void) cudaFree(sa.d_vram_pool); sa.d_vram_pool = nullptr; }
            if (sa.d_prom_rows) { (void) cudaFree(sa.d_prom_rows); sa.d_prom_rows = nullptr; }
            if (sa.d_prom_set)  { (void) cudaFree(sa.d_prom_set);  sa.d_prom_set = nullptr; }
            if (sa.d_prom_way)  { (void) cudaFree(sa.d_prom_way);  sa.d_prom_way = nullptr; }
            if (sa.d_prom_tag4) { (void) cudaFree(sa.d_prom_tag4); sa.d_prom_tag4 = nullptr; }
            if (sa.h_prom_rows) { (void) cudaFreeHost(sa.h_prom_rows); sa.h_prom_rows = nullptr; }
            if (sa.h_prom_set)  { (void) cudaFreeHost(sa.h_prom_set);  sa.h_prom_set = nullptr; }
            if (sa.h_prom_way)  { (void) cudaFreeHost(sa.h_prom_way);  sa.h_prom_way = nullptr; }
            if (sa.h_prom_tag4) { (void) cudaFreeHost(sa.h_prom_tag4); sa.h_prom_tag4 = nullptr; }
        }
        shards.clear();

        if (d_miss_head) {
            const strata::core::OnDevice on(primary_dev);
            (void) cudaDeviceSynchronize();
            (void) cudaFree(d_miss_head);
            d_miss_head = nullptr;
        }
        if (h_miss_ring) { (void) cudaFreeHost(h_miss_ring); h_miss_ring = nullptr; m_miss_ring = nullptr; }
        if (h_miss_head) { (void) cudaFreeHost(h_miss_head); h_miss_head = nullptr; }
        for (void* p : uva_reg_ptrs) {
            if (p != nullptr) (void) cudaHostUnregister(p);
        }
        uva_reg_ptrs.clear();
        (void) cudaGetLastError();
        dev_desc = {};
        active = false;
    }
};

ShardedCompressedPleCache::ShardedCompressedPleCache() : impl_(new Impl()) {}
ShardedCompressedPleCache::~ShardedCompressedPleCache() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool ShardedCompressedPleCache::init(const InitOptions& opts, std::string& err) {
    shutdown();
    if (opts.compact_mode == PleCompactMode::Off) {
        err = "ple_sharded_compressed: compact_mode is Off";
        return false;
    }
    if (opts.host_raw_table == nullptr || opts.n_rows == 0ull || opts.head_dim == 0u || (opts.head_dim & 31u) != 0u) {
        err = "ple_sharded_compressed: requires aligned host PLE table and head_dim multiple of 32";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(opts.host_raw_table) & 7u) != 0u) {
        err = "ple_sharded_compressed: host PLE table base is not 8-byte aligned";
        return false;
    }

    const EnvFlags& e = env();
    bool peer_no_p2p = false;
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && np[0] != '\0') {
        peer_no_p2p = (std::atoi(np) != 0);
    }

    // Plan topology honoring STRATA_P2P_HOP_MASK + live CUDA BAR1-P2P probe (fail-closed on non-P2P).
    const PleShardedRoutePlan prelim = plan_ple_sharded_topology(
        opts.stage_devices, opts.primary_ple_device,
        opts.total_budget_mib, opts.explicit_per_gpu_mib, opts.distributed,
        opts.compact_mode, opts.head_dim, opts.n_rows,
        e.p2p_hop_mask_set, e.p2p_hop_mask, peer_no_p2p,
        [](int primary, int peer) -> bool {
            return partial_p2p_try_enable(primary, peer, "ple-sharded-compact");
        });

    if (!prelim.bijective_ok || prelim.active_shards.empty()) {
        err = "ple_sharded_compressed: VRAM budget too small for bijective compressed directory";
        return false;
    }

    const uint64_t reserve_bytes = opts.ple_raw_dev_bytes + opts.min_free_headroom_bytes;
    const uint64_t shard_need = prelim.vram_bytes_per_shard + reserve_bytes;
    std::vector<int> fitted_devs;
    uint64_t min_avail_bytes = std::numeric_limits<uint64_t>::max();
    for (int d : prelim.active_shards) {
        const strata::core::OnDevice on(d);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        if (static_cast<uint64_t>(free_b) >= shard_need) {
            const uint64_t avail_b = static_cast<uint64_t>(free_b) - reserve_bytes;
            fitted_devs.push_back(d);
            min_avail_bytes = std::min(min_avail_bytes, avail_b);
        } else {
            std::fprintf(stderr,
                         "strata-agx ple_compact: GPU%d skipped (free=%.1f MiB < need=%.1f MiB)\n",
                         d, static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(shard_need) / (1024.0 * 1024.0));
        }
    }
    if (fitted_devs.empty() || min_avail_bytes == std::numeric_limits<uint64_t>::max()) {
        err = "ple_sharded_compressed: insufficient free VRAM headroom on all candidate GPUs";
        return false;
    }

    // Strictly cap per-GPU VRAM budget to measured min(free_b - ple_raw_dev_bytes - min_free_headroom_bytes)
    // so dropping a GPU never inflates remaining shards past the >= 600 MiB free headroom floor.
    const uint64_t max_safe_per_gpu_mib = min_avail_bytes / (1024ull * 1024ull);
    const uint64_t desired_per_gpu_mib = ple_compact_resolve_per_gpu_mib(
        opts.total_budget_mib, opts.explicit_per_gpu_mib,
        static_cast<int>(fitted_devs.size()), fitted_devs.size() > 1u);
    const uint64_t capped_per_gpu_mib = std::min(desired_per_gpu_mib, max_safe_per_gpu_mib);
    if (capped_per_gpu_mib == 0ull) {
        err = "ple_sharded_compressed: capped per-GPU VRAM budget is 0 MiB after free headroom floor";
        return false;
    }

    const PleShardedRoutePlan final_plan = plan_ple_sharded_topology(
        fitted_devs, fitted_devs[0],
        opts.total_budget_mib, capped_per_gpu_mib, fitted_devs.size() > 1u,
        opts.compact_mode, opts.head_dim, opts.n_rows,
        false, 0u, false, [](int, int) { return true; });
    if (!final_plan.bijective_ok || final_plan.vram_bytes_per_shard > min_avail_bytes) {
        err = "ple_sharded_compressed: final shard geometry failed bijection or free-VRAM headroom check";
        return false;
    }

    impl_->primary_dev = opts.primary_ple_device;
    impl_->host_raw = opts.host_raw_table;
    impl_->n_rows = opts.n_rows;
    impl_->rb_host = ple_host_row_stride(opts.host_fmt, opts.head_dim);
    impl_->rb_dev = final_plan.rb_dev;
    impl_->table_bytes = opts.n_rows * static_cast<uint64_t>(impl_->rb_host);
    impl_->head_dim = opts.head_dim;
    impl_->host_fmt = opts.host_fmt;
    impl_->compact_mode = opts.compact_mode;
    impl_->shard_div = final_plan.shard_div;
    impl_->shard_pow2 = final_plan.shard_pow2;

    // Register host PLE table for UVA zero-copy miss fallback.
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(opts.host_raw_table);
    const uintptr_t reg_start = raw_addr & ~static_cast<uintptr_t>(4095u);
    const uintptr_t reg_end =
        (raw_addr + static_cast<uintptr_t>(impl_->table_bytes) + 4095u) & ~static_cast<uintptr_t>(4095u);
    const size_t reg_bytes = static_cast<size_t>(reg_end - reg_start);
    const size_t subpage_off = static_cast<size_t>(raw_addr - reg_start);

    // WDDM / WSL2 (/dev/dxg): skip >64 MiB cudaHostRegister to prevent D3DKMTLock2 non-paged
    // pool exhaustion on Windows/WSL2 systems (clean fallback to standard host PLE path).
    const DeviceProfile ple_prof = device_profile_agx(opts.primary_ple_device);
    const DevicePolicy ple_pol   = device_policy_agx(opts.primary_ple_device);
    if (ple_prof.is_wddm() && ple_pol.wddm_max_host_register_bytes > 0ull &&
        reg_bytes > ple_pol.wddm_max_host_register_bytes) {
        impl_->cleanup();
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "ple_sharded_compressed: skipping cudaHostRegister on WDDM/WSL2 (bytes=%.1f MiB > %.1f MiB cap)",
                      static_cast<double>(reg_bytes) / 1048576.0,
                      static_cast<double>(ple_pol.wddm_max_host_register_bytes) / 1048576.0);
        err = msg;
        return false;
    }

    if (ple_vma_is_anon_private(reg_start)) {
        (void) ple_prepare_uva_writable_range(reg_start, reg_bytes);
    }

    const strata::core::OnDevice on_primary(opts.primary_ple_device);
    void* base_dev_ptr = nullptr;
    cudaError_t last_e = cudaSuccess;
    bool reg_ok = impl_->try_register_uva_flags(
        reg_start, reg_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped, base_dev_ptr, last_e);
#ifdef cudaHostRegisterReadOnly
    if (!reg_ok) {
        int ro_supported = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
        if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported,
                                   opts.primary_ple_device) != cudaSuccess) {
            (void) cudaGetLastError();
            ro_supported = 0;
        }
#else
        ro_supported = 1;
#endif
        if (ro_supported != 0) {
            reg_ok = impl_->try_register_uva_flags(
                reg_start, reg_bytes,
                cudaHostRegisterReadOnly | cudaHostRegisterPortable | cudaHostRegisterMapped,
                base_dev_ptr, last_e);
        }
    }
#endif
    if (!reg_ok || base_dev_ptr == nullptr) {
        (void) cudaGetLastError();
        impl_->cleanup();
        err = std::string("ple_sharded_compressed: cudaHostRegister UVA failed (") + cudaGetErrorString(last_e) + ")";
        return false;
    }
    const uint8_t* dev_uva_ptr = static_cast<const uint8_t*>(base_dev_ptr) + subpage_off;

    impl_->shards.resize(final_plan.n_shards);
    for (uint32_t i = 0u; i < final_plan.n_shards; ++i) {
        auto& sa = impl_->shards[i];
        sa.device = final_plan.active_shards[i];
        sa.p2p_readable = true;
        sa.n_sets = final_plan.n_sets_per_shard;
        sa.set_div = final_plan.set_div;
        sa.local_n_rows = final_plan.local_n_rows;
        sa.pool_bytes = final_plan.pool_bytes_per_shard;
        sa.tag_bytes = final_plan.tag_bytes_per_shard;
        if (!sa.dir.init(sa.n_sets, sa.local_n_rows, opts.bigram_end / final_plan.n_shards)) {
            impl_->cleanup();
            err = "ple_sharded_compressed: host shard directory init failed";
            return false;
        }

        const strata::core::OnDevice on_d(sa.device);
        const bool alloc_ok =
            cudaStreamCreateWithFlags(&sa.install_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&sa.prom_copy_done, cudaEventDisableTiming) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_tag4), static_cast<size_t>(sa.tag_bytes)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_vram_pool), static_cast<size_t>(sa.pool_bytes)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_prom_rows), static_cast<size_t>(kPleCompactPromoteMax) * impl_->rb_dev) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_prom_set), kPleCompactPromoteMax * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_prom_way), kPleCompactPromoteMax * sizeof(uint8_t)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_prom_tag4), kPleCompactPromoteMax * sizeof(uint32_t)) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&sa.h_prom_rows), static_cast<size_t>(kPleCompactPromoteMax) * impl_->rb_dev,
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&sa.h_prom_set), kPleCompactPromoteMax * sizeof(uint32_t),
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&sa.h_prom_way), kPleCompactPromoteMax * sizeof(uint8_t),
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&sa.h_prom_tag4), kPleCompactPromoteMax * sizeof(uint32_t),
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaMemset(sa.d_tag4, 0xFF, static_cast<size_t>(sa.tag_bytes)) == cudaSuccess;
        if (!alloc_ok) {
            (void) cudaGetLastError();
            impl_->cleanup();
            err = "ple_sharded_compressed: GPU shard allocation failed on GPU" + std::to_string(sa.device);
            return false;
        }
    }

    const bool host_ok =
        cudaEventCreateWithFlags(&impl_->primary_sync_ev, cudaEventDisableTiming) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&impl_->d_miss_head), sizeof(uint32_t)) == cudaSuccess &&
        cudaMemset(impl_->d_miss_head, 0, sizeof(uint32_t)) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_miss_ring), kPleCompactMissRingCap * sizeof(uint32_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl_->m_miss_ring), impl_->h_miss_ring, 0) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_miss_head), sizeof(uint32_t), cudaHostAllocPortable) == cudaSuccess;
    if (!host_ok) {
        (void) cudaGetLastError();
        impl_->cleanup();
        err = "ple_sharded_compressed: pinned host miss ring allocation failed";
        return false;
    }
    std::fill_n(impl_->h_miss_ring, kPleCompactMissRingCap, kPleCompactMissEmpty);
    *impl_->h_miss_head = 0u;

    auto& dd = impl_->dev_desc;
    dd = {};
    dd.host_uva_ple = dev_uva_ptr;
    dd.miss_ring = impl_->m_miss_ring;
    dd.miss_head = impl_->d_miss_head;
    dd.n_rows = opts.n_rows;
    dd.rb_dev = impl_->rb_dev;
    dd.rb_host = impl_->rb_host;
    dd.head_dim = opts.head_dim;
    dd.shard_div_mul = impl_->shard_div.m;
    dd.shard_div_sh = impl_->shard_div.sh;
    dd.vram_mode = static_cast<uint8_t>(opts.compact_mode);
    dd.host_fmt = static_cast<uint8_t>(opts.host_fmt);
    dd.n_shards = static_cast<uint8_t>(final_plan.n_shards);
    dd.shard_pow2 = impl_->shard_pow2;
    for (uint32_t i = 0u; i < final_plan.n_shards; ++i) {
        dd.shards[i].tag4 = impl_->shards[i].d_tag4;
        dd.shards[i].vram_pool = impl_->shards[i].d_vram_pool;
        dd.shards[i].n_sets = impl_->shards[i].n_sets;
        dd.shards[i].div_mul = impl_->shards[i].set_div.m;
        dd.shards[i].div_sh = impl_->shards[i].set_div.sh;
        dd.shards[i].device = impl_->shards[i].device;
        dd.shards[i].p2p_readable = impl_->shards[i].p2p_readable ? 1u : 0u;
    }

    impl_->active = true;
    ple_set_pre_close_hook(&ple_compact_shutdown_agx);
    impl_->stop_promoter.store(false, std::memory_order_release);
    impl_->promoter = std::thread([this] { impl_->promoter_loop(); });
    return true;
}

void ShardedCompressedPleCache::shutdown() {
    if (impl_ != nullptr) impl_->cleanup();
}

bool ShardedCompressedPleCache::active() const noexcept {
    return impl_ != nullptr && impl_->active;
}

PleCompactMode ShardedCompressedPleCache::mode() const noexcept {
    return impl_ != nullptr ? impl_->compact_mode : PleCompactMode::Off;
}

const cuda::PleShardedDevDesc& ShardedCompressedPleCache::dev_desc() const noexcept {
    return impl_->dev_desc;
}

int ShardedCompressedPleCache::shard_count() const noexcept {
    return impl_ ? static_cast<int>(impl_->shards.size()) : 0;
}

uint64_t ShardedCompressedPleCache::total_slots() const noexcept {
    if (!impl_) return 0ull;
    uint64_t sum = 0ull;
    for (const auto& s : impl_->shards) sum += static_cast<uint64_t>(kPleCompactWays) * static_cast<uint64_t>(s.n_sets);
    return sum;
}

uint64_t ShardedCompressedPleCache::total_vram_bytes() const noexcept {
    if (!impl_) return 0ull;
    uint64_t sum = 0ull;
    for (const auto& s : impl_->shards) sum += s.pool_bytes + s.tag_bytes;
    return sum;
}

uint64_t ShardedCompressedPleCache::per_gpu_vram_bytes(int device) const noexcept {
    if (!impl_) return 0ull;
    for (const auto& s : impl_->shards) {
        if (s.device == device) return s.pool_bytes + s.tag_bytes;
    }
    return 0ull;
}

void ShardedCompressedPleCache::maybe_install_promoted(void* primary_stream) noexcept {
    if (!active()) return;
    cudaStream_t cs = static_cast<cudaStream_t>(primary_stream);
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    if (impl_->staged_ready.load(std::memory_order_acquire)) {
        std::vector<PleCompactPromoteItem> items;
        {
            std::lock_guard<std::mutex> lk(impl_->promo_mu);
            items.swap(impl_->staged_items);
            impl_->staged_ready.store(false, std::memory_order_release);
        }
        impl_->install_items_on_shards(items, cs);
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->wake_req = true;
    }
    impl_->cv.notify_one();
}

size_t ShardedCompressedPleCache::prewarm_rows(const uint32_t* row_ids, size_t n_rows_in, void* stream) {
    if (!active() || row_ids == nullptr || n_rows_in == 0u) return 0u;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    size_t installed = 0u;
    std::vector<PleCompactPromoteItem> batch;
    batch.reserve(kPleCompactPromoteMax);
    std::vector<uint64_t> used_keys;
    used_keys.reserve(kPleCompactPromoteMax);
    const uint32_t ns = static_cast<uint32_t>(impl_->shards.size());

    for (size_t i = 0; i < n_rows_in; ++i) {
        const uint32_t r = row_ids[i];
        if (static_cast<uint64_t>(r) >= impl_->n_rows) continue;
        uint32_t sh = 0u, lrow = 0u;
        ple_sharded_route_row(r, ns, impl_->shard_pow2, impl_->shard_div, sh, lrow);
        if (sh >= impl_->shards.size()) continue;
        uint32_t set = 0u;
        uint8_t tag = 0u;
        {
            std::lock_guard<std::mutex> dlk(impl_->dir_mu);
            impl_->shards[sh].dir.decompose(lrow, set, tag);
        }
        (void) tag;
        const uint64_t key = (static_cast<uint64_t>(sh) << 32u) | static_cast<uint64_t>(set);
        if (std::find(used_keys.begin(), used_keys.end(), key) != used_keys.end() ||
            batch.size() >= kPleCompactPromoteMax) {
            impl_->install_items_on_shards(batch, cs);
            installed += batch.size();
            batch.clear();
            used_keys.clear();
        }
        PleCompactPromoteItem item{};
        bool do_promote = false;
        {
            std::lock_guard<std::mutex> dlk(impl_->dir_mu);
            do_promote = impl_->shards[sh].dir.consider_miss(r, lrow, sh, item, true);
        }
        if (do_promote) {
            used_keys.push_back(key);
            batch.push_back(item);
        }
    }
    if (!batch.empty()) {
        impl_->install_items_on_shards(batch, cs);
        installed += batch.size();
    }
    return installed;
}

std::string ShardedCompressedPleCache::telemetry_summary() const {
    if (!active()) return "ple_compact: inactive";
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "ple_compact[%s]: %d shard(s), total=%.1f MiB (%.1f MiB/GPU), slots=%llu (%.2f%% of table), promoted=%llu, misses=%llu",
                  ple_compact_mode_name(mode()), shard_count(),
                  static_cast<double>(total_vram_bytes()) / (1024.0 * 1024.0),
                  shard_count() > 0
                      ? (static_cast<double>(total_vram_bytes()) / static_cast<double>(shard_count()) / (1024.0 * 1024.0))
                      : 0.0,
                  static_cast<unsigned long long>(total_slots()),
                  impl_->n_rows > 0ull ? (100.0 * static_cast<double>(total_slots()) / static_cast<double>(impl_->n_rows)) : 0.0,
                  static_cast<unsigned long long>(impl_->promoted_total.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(impl_->misses_total.load(std::memory_order_relaxed)));
    return buf;
}

namespace {
ShardedCompressedPleCache& global_sharded_compact_ple_cache() {
    static ShardedCompressedPleCache cache;
    return cache;
}
}  // namespace

bool ple_compact_boot_init_agx(const std::vector<int>& stage_devices, int primary_ple_dev,
                               const uint8_t* host_raw_table, uint64_t n_rows, uint32_t head_dim,
                               uint64_t bigram_end, int64_t prefill_chunk,
                               PleHostTableFormat host_fmt,
                               std::string& summary, std::string& err) {
    const PleCompactMode mode = ple_vram_compact_mode();
    if (mode == PleCompactMode::Off) return false;
    const auto& e = env();
    ShardedCompressedPleCache::InitOptions opts{};
    opts.stage_devices = stage_devices;
    opts.primary_ple_device = primary_ple_dev;
    opts.total_budget_mib = e.ple_vram_cache_mib;
    opts.explicit_per_gpu_mib = e.ple_vram_per_gpu_mib;
    opts.distributed = e.ple_vram_distributed;
    opts.head_dim = head_dim;
    opts.bigram_end = bigram_end;
    opts.host_raw_table = host_raw_table;
    opts.n_rows = n_rows;
    opts.host_fmt = host_fmt;
    opts.compact_mode = mode;
    opts.ple_raw_dev_bytes = ple_raw_dev_reserve_bytes(
        prefill_chunk, 16u, ple_host_row_stride(host_fmt, head_dim));

    if (!global_sharded_compact_ple_cache().init(opts, err)) {
        std::fprintf(stderr, "strata-agx ple_compact: inactive (%s)\n", err.c_str());
        return false;
    }
    summary = global_sharded_compact_ple_cache().telemetry_summary();
    std::fprintf(stderr, "strata-agx %s\n", summary.c_str());
    return true;
}

void ple_compact_shutdown_agx() noexcept {
    global_sharded_compact_ple_cache().shutdown();
}

bool ple_compact_active_agx() noexcept {
    return global_sharded_compact_ple_cache().active();
}

bool ple_compact_gather_agx(const uint32_t* d_row_ids, int64_t n_total_rows,
                            float* d_ple_out, void* stream) noexcept {
    auto& cache = global_sharded_compact_ple_cache();
    if (!cache.active() || d_row_ids == nullptr || d_ple_out == nullptr || n_total_rows <= 0) return false;
    if (((reinterpret_cast<uintptr_t>(d_row_ids) | reinterpret_cast<uintptr_t>(d_ple_out)) & 3u) != 0u) return false;
    const auto& desc = cache.dev_desc();
    if (desc.host_uva_ple == nullptr || desc.head_dim == 0u || (desc.head_dim & 31u) != 0u ||
        desc.n_rows == 0ull || desc.n_shards == 0u || desc.n_shards > kPleCompactMaxShards ||
        desc.rb_dev == 0u || (desc.rb_dev & 3u) != 0u || desc.rb_host == 0u || ((n_total_rows + 7) / 8) > 0x7FFFFFFFll) {
        return false;
    }
    cuda::ple_gather_sharded_compressed_agx(d_row_ids, n_total_rows, desc, d_ple_out, stream);
    return cudaGetLastError() == cudaSuccess;
}

void ple_compact_maybe_install_agx(void* primary_stream) noexcept {
    auto& cache = global_sharded_compact_ple_cache();
    if (cache.active()) cache.maybe_install_promoted(primary_stream);
}

}  // namespace strata::agx
