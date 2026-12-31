// src/agx/cuda/marlin_tc_gemm_agx.cu - Marlin-style direct-to-register Tensor-Core GEMM &
// load-time GPU repacker (`STRATA_MARLIN_REPACK=1`, default OFF) for NVIDIA sm_86 & sm_89.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into `strata_kernels` (0 B ptxas reg-spills).
// Consumes `pack-trunk40 v2` pre-swizzled super-tiles (`MarlinTileQ4K`, `MarlinTileIQ4XS`,
// `MarlinTileIQ3S`) directly into `mma.sync.aligned.m16n8k32` B-operand registers:
//   - 0 bytes of weight SMEM, 0 weight STS/LDS/LDSM, 0 SMEM bank conflicts, 0 weight barriers.
//   - 3-stage circular cp.async activation SMEM ring (AST=3, <= 30 KiB total SMEM -> 2+ CTAs/SM).
//   - Q4_K: 100% lop3.b32-only B-operand unpack (`0 SHF`, `0 PRMT`) via `mma.s32.s8.u8.s32` +
//     exact power-of-2 `h=1` scale fold (`d * 0.0625f`) + exact FP32 contraction order.
//   - IQ4_XS: 128-bit aligned `uint4` loads (`L2::evict_first`) with pre-gathered nibble quads
//     (`0` byte-gather shifts) + register-resident `kvalues_iq4nl` PRMT LUT.
//   - IQ3_S: 128-bit aligned `uint4` loads (`L2::evict_first`) with pre-packed 9-bit grid + 4-bit
//     signs + 2 KiB SMEM `iq3s_grid` + branchless `signed4` negation.
//   - Both Prefill (`BM=128, BN=128, BK=64`, 32 IMMAs/warp/step = apples-to-apples vs
//     `moe_prefill_i8_2cta_agx.cu`) and Short-Batch Decode (`BM=16, BN=64, BK=64`, 4 CTAs/SM,
//     ~4 KiB SMEM) share the exact same `pack-trunk40 v2` binary weight layout.

#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/agx/env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;
constexpr int kActBlockBytes = 80;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Force fresh S2R %tid.x read so ptxas never CSEs or extends lane/warp/tile-index live ranges
// across the 64-accumulator K-loop and epilogue (eliminates register spilling cleanly).
__device__ __forceinline__ int marlin_fresh_tid() {
    int t;
    asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(t));
    return t;
}

__device__ __forceinline__ uint32_t marlin_fresh_ctaid_z() {
    uint32_t z;
    asm volatile("mov.u32 %0, %%ctaid.z;\n" : "=r"(z));
    return z;
}

__device__ __forceinline__ float marlin_dotf(int d) {
    return __int_as_float(d) - kMagicF;
}

__device__ __forceinline__ float marlin_half_at(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ uint64_t marlin_l2_evict_first_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 marlin_ld_ef_u128(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 marlin_ld_ef_u64(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t marlin_ld_ef_u32(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// Single-cycle PTX lop3.b32 bitwise primitives:
//   0xC0 = a & b
//   0xEA = (a & b) | c
__device__ __forceinline__ uint32_t marlin_lop3_and(uint32_t a, uint32_t mask) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0xC0;\n" : "=r"(d) : "r"(a), "r"(mask));
    return d;
}

__device__ __forceinline__ uint32_t marlin_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t marlin_smem_swizzle_off(int row, int chunk16) {
    const int sw = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw << 4));
}

__device__ __forceinline__ void marlin_cp16(uint32_t sm_addr, const void* src_glob, unsigned sz) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(sz) : "memory");
}

__device__ __forceinline__ void marlin_cp8(uint32_t sm_addr, const void* src_glob, unsigned sz) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(sz) : "memory");
}

__device__ __forceinline__ void marlin_cp16_ca(uint32_t sm_addr, const void* src_glob, unsigned sz) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(sz) : "memory");
}

__device__ __forceinline__ void marlin_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void marlin_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void marlin_ldsm4(uint32_t (&r)[4], uint32_t sm_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sm_addr) : "memory");
}

__device__ __forceinline__ uint32_t marlin_lds_u32(uint32_t sm_addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 marlin_lds_u4(uint32_t sm_addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float4 marlin_lds_f4(uint32_t sm_addr) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float4 marlin_lds_f4_off64(uint32_t sm_addr) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+64];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ int marlin_dp4a_u8_s8(uint32_t a_u8, uint32_t b_s8, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
    return d;
}

__device__ __forceinline__ void marlin_mma32_s8_u8(int (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void marlin_mma32_u8_s8(int (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void marlin_mma32_s8_s8(int (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Pre-swizzled IQ4_XS direct-to-register B-fragment decoder:
// bits[15:0] = 4 nibbles for b0, bits[31:16] = 4 nibbles for b1 (ZERO byte-gather shifts).
__device__ __forceinline__ void marlin_iq4xs_unpack_b(uint32_t w, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t idx01 = marlin_lop3_and(w, 0x77777777u);
    const uint32_t sel01 = marlin_lop3_and_or(w >> 1, 0x44444444u, 0x32103210u);
    const uint32_t lv0 = __byte_perm(kKv0, kKv1, idx01);
    const uint32_t hv0 = __byte_perm(kKv2, kKv3, idx01);
    b0 = __byte_perm(lv0, hv0, sel01);
    const uint32_t idx1 = idx01 >> 16;
    const uint32_t sel1 = sel01 >> 16;
    const uint32_t lv1 = __byte_perm(kKv0, kKv1, idx1);
    const uint32_t hv1 = __byte_perm(kKv2, kKv3, idx1);
    b1 = __byte_perm(lv1, hv1, sel1);
}

// Branchless 4-lane signed negation for IQ3_S odd magnitudes in {1,3..15} (0 cross-byte carry).
__device__ __forceinline__ uint32_t marlin_iq3s_signed4(uint32_t g, uint32_t sg4) {
    const uint32_t m = __vcmpne4(((sg4 & 15u) * 0x01010101u) & 0x08040201u, 0u);
    return (g ^ m) + (m & 0x01010101u);
}

__device__ __forceinline__ void marlin_iq3s_unpack_b(uint32_t w, const uint32_t* __restrict__ sgrid,
                                                     uint32_t& b0, uint32_t& b1) {
    const uint32_t g0 = sgrid[marlin_lop3_and(w, 0x1FFu)];
    const uint32_t g1 = sgrid[marlin_lop3_and(w >> 16, 0x1FFu)];
    b0 = marlin_iq3s_signed4(g0, w >> 9);
    b1 = marlin_iq3s_signed4(g1, w >> 25);
}

#endif  // __CUDA_ARCH__ >= 800

// =================================================================================================
// 1. Load-Time GPU Repack Kernels (1 warp = 1 N=16 x K=256 super-tile, 0 SMEM, 0 B ptxas reg-spills)
// =================================================================================================

__device__ __forceinline__ uint32_t dev_ld16(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t dev_ld32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ void dev_decode_q4k_sc_mn(const uint8_t* sc, int ib,
                                                     uint32_t& s_out, uint32_t& m_out) {
    if (ib < 4) {
        s_out = static_cast<uint32_t>(sc[ib] & 63u);
        m_out = static_cast<uint32_t>(sc[ib + 4] & 63u);
    } else {
        s_out = static_cast<uint32_t>((sc[ib + 4] & 0x0Fu) | ((sc[ib - 4] >> 6) << 4));
        m_out = static_cast<uint32_t>((sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4));
    }
}

__global__ void __launch_bounds__(256, 4)
marlin_repack_q4k_kernel(const uint8_t* __restrict__ src_q4k,
                         MarlinTileQ4K* __restrict__ dst_tiles,
                         int64_t n_tiles, int64_t k_tiles) {
    const int64_t warp_gid = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_gid >= n_tiles * k_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int64_t nt = warp_gid / k_tiles;
    const int64_t kt = warp_gid - nt * k_tiles;
    const size_t row_stride = static_cast<size_t>(k_tiles) * 144u;
    const uint8_t* const blk0 = src_q4k + static_cast<size_t>(nt * 16 + g) * row_stride + static_cast<size_t>(kt) * 144u;
    const uint8_t* const blk1 = src_q4k + static_cast<size_t>(nt * 16 + 8 + g) * row_stride + static_cast<size_t>(kt) * 144u;
    MarlinTileQ4K* const tile = dst_tiles + warp_gid;

    if (lane < 8) {
        const int ni = lane >> 2;
        const int pt = lane & 3;
        const uint8_t* ba = src_q4k + static_cast<size_t>(nt * 16 + ni * 8 + 2 * pt + 0) * row_stride + static_cast<size_t>(kt) * 144u;
        const uint8_t* bb = src_q4k + static_cast<size_t>(nt * 16 + ni * 8 + 2 * pt + 1) * row_stride + static_cast<size_t>(kt) * 144u;
        tile->dm_pairs[lane][0] = dev_ld32(ba);
        tile->dm_pairs[lane][1] = dev_ld32(bb);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
            uint32_t s0a, m0a, s1a, m1a, s0b, m0b, s1b, m1b;
            dev_decode_q4k_sc_mn(ba + 4, 2 * j64 + 0, s0a, m0a);
            dev_decode_q4k_sc_mn(ba + 4, 2 * j64 + 1, s1a, m1a);
            dev_decode_q4k_sc_mn(bb + 4, 2 * j64 + 0, s0b, m0b);
            dev_decode_q4k_sc_mn(bb + 4, 2 * j64 + 1, s1b, m1b);
            tile->sm_pairs[j64][lane][0] = s0a | (m0a << 8) | (s1a << 16) | (m1a << 24);
            tile->sm_pairs[j64][lane][1] = s0b | (m0b << 8) | (s1b << 16) | (m1b << 24);
        }
    }

#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
        const uint8_t* q0 = blk0 + 16 + 32 * j64;
        const uint8_t* q1 = blk1 + 16 + 32 * j64;
        *reinterpret_cast<uint4*>(tile->qs[j64][lane]) = make_uint4(
            dev_ld32(q0 + 4 * t),
            dev_ld32(q0 + 16 + 4 * t),
            dev_ld32(q1 + 4 * t),
            dev_ld32(q1 + 16 + 4 * t));
    }
}

__device__ __forceinline__ uint32_t dev_pack_iq4xs_u32(const uint8_t* p) {
    const uint32_t r0 = p[0], r1 = p[1], r2 = p[2], r3 = p[3];
    const uint32_t lo = (r0 & 0x0Fu) | ((r1 & 0x0Fu) << 4) | ((r2 & 0x0Fu) << 8) | ((r3 & 0x0Fu) << 12);
    const uint32_t hi = (r0 >> 4)    | ((r1 >> 4) << 4)    | ((r2 >> 4) << 8)    | ((r3 >> 4) << 12);
    return lo | (hi << 16);
}

__global__ void __launch_bounds__(256, 4)
marlin_repack_iq4xs_kernel(const uint8_t* __restrict__ src_iq4xs,
                           MarlinTileIQ4XS* __restrict__ dst_tiles,
                           int64_t n_tiles, int64_t k_tiles) {
    const int64_t warp_gid = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_gid >= n_tiles * k_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int64_t nt = warp_gid / k_tiles;
    const int64_t kt = warp_gid - nt * k_tiles;
    const size_t row_stride = static_cast<size_t>(k_tiles) * 136u;
    const uint8_t* const blk0 = src_iq4xs + static_cast<size_t>(nt * 16 + g) * row_stride + static_cast<size_t>(kt) * 136u;
    const uint8_t* const blk1 = src_iq4xs + static_cast<size_t>(nt * 16 + 8 + g) * row_stride + static_cast<size_t>(kt) * 136u;
    MarlinTileIQ4XS* const tile = dst_tiles + warp_gid;

    if (lane < 8) {
        const int ni = lane >> 2;
        const int pt = lane & 3;
        const uint8_t* ba = src_iq4xs + static_cast<size_t>(nt * 16 + ni * 8 + 2 * pt + 0) * row_stride + static_cast<size_t>(kt) * 136u;
        const uint8_t* bb = src_iq4xs + static_cast<size_t>(nt * 16 + ni * 8 + 2 * pt + 1) * row_stride + static_cast<size_t>(kt) * 136u;
        tile->d_pairs[lane] = dev_ld16(ba) | (dev_ld16(bb) << 16);
        tile->reserved[lane] = 0u;
        const uint32_t sha = dev_ld16(ba + 2);
        const uint32_t shb = dev_ld16(bb + 2);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
            const int ib0 = 2 * j64 + 0;
            const int ib1 = 2 * j64 + 1;
            const uint8_t sla = ba[4 + j64];
            const uint8_t slb = bb[4 + j64];
            const uint32_t l0a = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
                static_cast<int>((sla & 0x0Fu) | (((sha >> (2 * ib0)) & 3u) << 4)) - 32)));
            const uint32_t l0b = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
                static_cast<int>((slb & 0x0Fu) | (((shb >> (2 * ib0)) & 3u) << 4)) - 32)));
            const uint32_t l1a = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
                static_cast<int>((sla >> 4)    | (((sha >> (2 * ib1)) & 3u) << 4)) - 32)));
            const uint32_t l1b = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(
                static_cast<int>((slb >> 4)    | (((shb >> (2 * ib1)) & 3u) << 4)) - 32)));
            tile->ls_pairs[j64][lane] = l0a | (l0b << 8) | (l1a << 16) | (l1b << 24);
        }
    }

#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
        const int ib0 = 2 * j64 + 0;
        const int ib1 = 2 * j64 + 1;
        *reinterpret_cast<uint4*>(tile->qs[j64][lane]) = make_uint4(
            dev_pack_iq4xs_u32(blk0 + 8 + 16 * ib0 + 4 * t),
            dev_pack_iq4xs_u32(blk1 + 8 + 16 * ib0 + 4 * t),
            dev_pack_iq4xs_u32(blk0 + 8 + 16 * ib1 + 4 * t),
            dev_pack_iq4xs_u32(blk1 + 8 + 16 * ib1 + 4 * t));
    }
}

__device__ __forceinline__ uint32_t dev_pack_iq3s_u32(const uint8_t* blk, int ib, int t) {
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* sg = blk + 74;
    const int q0 = t;
    const int q1 = 4 + t;
    const uint32_t g0 = static_cast<uint32_t>(qs[8 * ib + q0]) |
                        ((static_cast<uint32_t>(qh[ib] >> q0) & 1u) << 8);
    const uint32_t g1 = static_cast<uint32_t>(qs[8 * ib + q1]) |
                        ((static_cast<uint32_t>(qh[ib] >> q1) & 1u) << 8);
    const uint8_t sb0 = sg[4 * ib + (q0 >> 1)];
    const uint8_t sb1 = sg[4 * ib + (q1 >> 1)];
    const uint32_t s0 = (q0 & 1) ? static_cast<uint32_t>(sb0 >> 4) : static_cast<uint32_t>(sb0 & 0x0Fu);
    const uint32_t s1 = (q1 & 1) ? static_cast<uint32_t>(sb1 >> 4) : static_cast<uint32_t>(sb1 & 0x0Fu);
    return (g0 & 0x1FFu) | ((s0 & 0x0Fu) << 9) | ((g1 & 0x1FFu) << 16) | ((s1 & 0x0Fu) << 25);
}

__global__ void __launch_bounds__(256, 4)
marlin_repack_iq3s_kernel(const uint8_t* __restrict__ src_iq3s,
                          MarlinTileIQ3S* __restrict__ dst_tiles,
                          int64_t n_tiles, int64_t k_tiles) {
    const int64_t warp_gid = (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (warp_gid >= n_tiles * k_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int64_t nt = warp_gid / k_tiles;
    const int64_t kt = warp_gid - nt * k_tiles;
    const size_t row_stride = static_cast<size_t>(k_tiles) * 110u;
    const uint8_t* const blk0 = src_iq3s + static_cast<size_t>(nt * 16 + g) * row_stride + static_cast<size_t>(kt) * 110u;
    const uint8_t* const blk1 = src_iq3s + static_cast<size_t>(nt * 16 + 8 + g) * row_stride + static_cast<size_t>(kt) * 110u;
    MarlinTileIQ3S* const tile = dst_tiles + warp_gid;

    if (lane < 8) {
        const int ni = lane >> 2;
        const int pt = lane & 3;
        const uint8_t* ba = src_iq3s + static_cast<size_t>(nt * 16 + ni * 8 + 2 * pt + 0) * row_stride + static_cast<size_t>(kt) * 110u;
        const uint8_t* bb = src_iq3s + static_cast<size_t>(nt * 16 + ni * 8 + 2 * pt + 1) * row_stride + static_cast<size_t>(kt) * 110u;
        tile->d_pairs[lane] = dev_ld16(ba) | (dev_ld16(bb) << 16);
        tile->reserved[lane] = 0u;
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
            const uint8_t sca = ba[106 + j64];
            const uint8_t scb = bb[106 + j64];
            const uint32_t s0a = ((static_cast<uint32_t>(sca & 0x0Fu)) << 1) | 1u;
            const uint32_t s0b = ((static_cast<uint32_t>(scb & 0x0Fu)) << 1) | 1u;
            const uint32_t s1a = ((static_cast<uint32_t>(sca >> 4)) << 1) | 1u;
            const uint32_t s1b = ((static_cast<uint32_t>(scb >> 4)) << 1) | 1u;
            tile->sc5_pairs[j64][lane] = s0a | (s0b << 8) | (s1a << 16) | (s1b << 24);
        }
    }

#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
        const int ib0 = 2 * j64 + 0;
        const int ib1 = 2 * j64 + 1;
        *reinterpret_cast<uint4*>(tile->qs[j64][lane]) = make_uint4(
            dev_pack_iq3s_u32(blk0, ib0, t),
            dev_pack_iq3s_u32(blk1, ib0, t),
            dev_pack_iq3s_u32(blk0, ib1, t),
            dev_pack_iq3s_u32(blk1, ib1, t));
    }
}

// =================================================================================================
// 2. Prefill Marlin Direct-to-Register Tensor-Core GEMM Kernel (BM=128, BN=128, BK=64, AST=3)
//    Apples-to-apples tile & compute work (32 IMMA.16832 / warp / K=64 step) vs
//    `moe_prefill_i8_2cta_agx.cu`, with 0 B weight SMEM, 0 weight LDS/STS/BAR, 0 B ptxas reg-spills.
// =================================================================================================

template <int WT>
struct MarlinTileTypeOf;
template <> struct MarlinTileTypeOf<kMarlinTypeQ4K>   { using type = MarlinTileQ4K; };
template <> struct MarlinTileTypeOf<kMarlinTypeIQ4XS> { using type = MarlinTileIQ4XS; };
template <> struct MarlinTileTypeOf<kMarlinTypeIQ3S>  { using type = MarlinTileIQ3S; };

template <int WT>
__global__ void __launch_bounds__(256, 2)
marlin_tc_gemm_prefill_kernel(const uint8_t* __restrict__ act_u8,
                              const typename MarlinTileTypeOf<WT>::type* __restrict__ w_tiles,
                              float* __restrict__ out_f32,
                              int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using TileT = typename MarlinTileTypeOf<WT>::type;
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * BK;                                 // 8,192 B (3x = 24,576 B)
    constexpr int META_ROW_B = (WT == kMarlinTypeQ4K) ? 16 : 8;
    constexpr int META_STAGE = BM * META_ROW_B;                        // 1,024 or 2,048 B
    constexpr uint32_t OFF_AM = static_cast<uint32_t>(AST * ACT_STAGE);
    constexpr uint32_t OFF_GRID = OFF_AM + static_cast<uint32_t>(AST * META_STAGE);

    extern __shared__ __align__(16) uint8_t smem[];

    if constexpr (WT == kMarlinTypeIQ3S) {
        const int tid0 = marlin_fresh_tid();
        uint32_t* sgrid = reinterpret_cast<uint32_t*>(smem + OFF_GRID);
        for (int i = tid0; i < 512; i += 256) {
            sgrid[i] = iq3s_grid[i];
        }
        __syncthreads();
    }

    const int ns = K >> 6;             // K / 64

    auto load_act_slot = [&](int s, int slot) {
        const int t_la = marlin_fresh_tid();
        const int dr = t_la >> 2;      // 0..63
        const int dq = t_la & 3;       // 0..3
        const int m0_la = static_cast<int>(blockIdx.y) * BM;
        const size_t row_b = static_cast<size_t>(K >> 6) * static_cast<size_t>(kActBlockBytes);
        const uint8_t* const act_e = act_u8 + static_cast<size_t>(marlin_fresh_ctaid_z()) * static_cast<size_t>(M) * row_b;
        const uint32_t sm_b = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const uint32_t q_base = sm_b + static_cast<uint32_t>(slot * ACT_STAGE);
        const uint32_t m_base = sm_b + OFF_AM + static_cast<uint32_t>(slot * META_STAGE);
        {
            const int gr0 = m0_la + dr;
            const bool ok0 = gr0 < M;
            const uint8_t* blk0 = ok0
                ? (act_e + static_cast<size_t>(gr0) * row_b + static_cast<size_t>(s) * kActBlockBytes)
                : act_e;
            marlin_cp16(q_base + marlin_smem_swizzle_off(dr, dq), blk0 + dq * 16, ok0 ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    marlin_cp16_ca(m_base + static_cast<uint32_t>(dr * 16), blk0 + 64, ok0 ? 16u : 0u);
                } else {
                    marlin_cp8(m_base + static_cast<uint32_t>(dr * 8), blk0 + 64, ok0 ? 8u : 0u);
                }
            }
        }
        {
            const int r1 = dr + 64;
            const int gr1 = m0_la + r1;
            const bool ok1 = gr1 < M;
            const uint8_t* blk1 = ok1
                ? (act_e + static_cast<size_t>(gr1) * row_b + static_cast<size_t>(s) * kActBlockBytes)
                : act_e;
            marlin_cp16(q_base + marlin_smem_swizzle_off(r1, dq), blk1 + dq * 16, ok1 ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    marlin_cp16_ca(m_base + static_cast<uint32_t>(r1 * 16), blk1 + 64, ok1 ? 16u : 0u);
                } else {
                    marlin_cp8(m_base + static_cast<uint32_t>(r1 * 8), blk1 + 64, ok1 ? 8u : 0u);
                }
            }
        }
    };

    // Prime AST-1 (=2) activation stages in flight + prefetch s=0 weight uint4s into registers.
#pragma unroll
    for (int p = 0; p < AST - 1; ++p) {
        if (p < ns) load_act_slot(p, p);
        marlin_cp_commit();
    }

    auto get_tile_ptr = [&](int np_idx, int sb_idx) -> const TileT* {
        const int wn_l = (marlin_fresh_tid() >> 5) & 3;
        const size_t nt_l = static_cast<size_t>(marlin_fresh_ctaid_z()) * static_cast<size_t>(N >> 4) +
                            static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(wn_l * 2 + np_idx);
        return w_tiles + nt_l * static_cast<size_t>(K >> 8) + sb_idx;
    };

    uint4 w_cur0, w_cur1;
    {
        const uint64_t ef_pol0 = marlin_l2_evict_first_policy();
        const int l0 = marlin_fresh_tid() & 31;
        w_cur0 = marlin_ld_ef_u128(get_tile_ptr(0, 0)->qs[0][l0], ef_pol0);
        if constexpr (WT != kMarlinTypeQ4K) {
            w_cur1 = marlin_ld_ef_u128(get_tile_ptr(1, 0)->qs[0][l0], ef_pol0);
        }
    }

    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    int cur_slot = 0;

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        marlin_cp_wait<AST - 2>();
        __syncthreads();

        // Issue activation cp.async for stage s + 2 into circular ring slot.
        const int load_s = s + (AST - 1);
        if (load_s < ns) {
            const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
            load_act_slot(load_s, load_slot);
        }
        marlin_cp_commit();

        // Stage all 16 warp-uniform Q4_K floats for one N=16 super-tile (H=0 & H=1, ni=0 & ni=1)
        // ONCE per NP into a bank-conflict-free 2,048 B SMEM scratchpad at OFF_GRID:
        //   layout: s_q4_sc[warp * 16 + (H * 2 + ni) * 4 + tt] (float4 = {sa, sb, ma, mb}).
        // Prevents nvcc 12.4/13.3 from CSE-hoisting dm/sm & marlin_half_at across H=0/H=1 ->
        // 0 B ptxas reg-spills, 0 bank conflicts (tt in 0..3 -> banks 0..15, broadcast over g_m).
        auto stage_q4k_scales = [&](int np_idx) {
            if constexpr (WT == kMarlinTypeQ4K) {
                const int t_s = marlin_fresh_tid();
                const int lane_s = t_s & 31;
                if ((lane_s >> 2) == 0) {
                    const int warp_s = t_s >> 5;
                    const int tt_s = lane_s & 3;
                    const int sb_s = s >> 2;
                    const int j64_s = s & 3;
                    const TileT* const tp = get_tile_ptr(np_idx, sb_s);
                    const uint64_t ef_pol_s = marlin_l2_evict_first_policy();
                    float4* const sc_w = reinterpret_cast<float4*>(smem + OFF_GRID) + warp_s * 16 + tt_s;
                    {
                        const uint2 dm0 = marlin_ld_ef_u64(tp->dm_pairs[tt_s], ef_pol_s);
                        const uint2 sm0 = marlin_ld_ef_u64(tp->sm_pairs[j64_s][tt_s], ef_pol_s);
                        const float d0a = marlin_half_at(dm0.x);
                        const float m0a = -marlin_half_at(dm0.x >> 16);
                        const float d0b = marlin_half_at(dm0.y);
                        const float m0b = -marlin_half_at(dm0.y >> 16);
                        sc_w[0] = make_float4(d0a * static_cast<float>(sm0.x & 0xFFu),
                                              d0b * static_cast<float>(sm0.y & 0xFFu),
                                              m0a * static_cast<float>((sm0.x >> 8) & 0xFFu),
                                              m0b * static_cast<float>((sm0.y >> 8) & 0xFFu));
                        sc_w[8] = make_float4((d0a * 0.0625f) * static_cast<float>((sm0.x >> 16) & 0xFFu),
                                              (d0b * 0.0625f) * static_cast<float>((sm0.y >> 16) & 0xFFu),
                                              m0a * static_cast<float>((sm0.x >> 24) & 0xFFu),
                                              m0b * static_cast<float>((sm0.y >> 24) & 0xFFu));
                    }
                    {
                        const uint2 dm1 = marlin_ld_ef_u64(tp->dm_pairs[4 + tt_s], ef_pol_s);
                        const uint2 sm1 = marlin_ld_ef_u64(tp->sm_pairs[j64_s][4 + tt_s], ef_pol_s);
                        const float d1a = marlin_half_at(dm1.x);
                        const float m1a = -marlin_half_at(dm1.x >> 16);
                        const float d1b = marlin_half_at(dm1.y);
                        const float m1b = -marlin_half_at(dm1.y >> 16);
                        sc_w[4]  = make_float4(d1a * static_cast<float>(sm1.x & 0xFFu),
                                               d1b * static_cast<float>(sm1.y & 0xFFu),
                                               m1a * static_cast<float>((sm1.x >> 8) & 0xFFu),
                                               m1b * static_cast<float>((sm1.y >> 8) & 0xFFu));
                        sc_w[12] = make_float4((d1a * 0.0625f) * static_cast<float>((sm1.x >> 16) & 0xFFu),
                                               (d1b * 0.0625f) * static_cast<float>((sm1.y >> 16) & 0xFFu),
                                               m1a * static_cast<float>((sm1.x >> 24) & 0xFFu),
                                               m1b * static_cast<float>((sm1.y >> 24) & 0xFFu));
                    }
                }
                __syncwarp();
            }
        };

        auto run_np_half = [&](auto np_tag, auto h_tag, const uint4& w_vec) {
            constexpr int NP = decltype(np_tag)::value;
            constexpr int H = decltype(h_tag)::value;
            const uint32_t sm_base_m = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const uint32_t stage_a = sm_base_m + static_cast<uint32_t>(cur_slot * ACT_STAGE);

            if constexpr (WT == kMarlinTypeQ4K) {
                constexpr uint32_t kNibMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int t_i = marlin_fresh_tid();
                    const int l_i = t_i & 31;
                    const int w_i = t_i >> 5;
                    const int warp_m0 = (w_i >> 2) * 64;
                    uint32_t a[4];
                    marlin_ldsm4(a, stage_a + marlin_smem_swizzle_off(warp_m0 + mi * 16 + (l_i & 15), (H << 1) | ((l_i >> 4) & 1)));
                    const uint32_t mr0 = sm_base_m + OFF_AM + static_cast<uint32_t>(cur_slot * META_STAGE) +
                                         static_cast<uint32_t>((warp_m0 + mi * 16 + (l_i >> 2)) * 16);
                    const uint4 am0 = marlin_lds_u4(mr0);
                    const float dx0 = __uint_as_float(H == 0 ? am0.x : am0.y);
                    const float xs0 = __uint_as_float(H == 0 ? am0.z : am0.w);
                    const uint4 am1 = marlin_lds_u4(mr0 + 128u);
                    const float dx1 = __uint_as_float(H == 0 ? am1.x : am1.y);
                    const float xs1 = __uint_as_float(H == 0 ? am1.z : am1.w);
                    const uint32_t sc_addr0 = sm_base_m + OFF_GRID +
                                              static_cast<uint32_t>((w_i * 16 + H * 8 + (l_i & 3)) * 16);
                    {
                        int d[4];
                        marlin_mma32_s8_u8(d, a, marlin_lop3_and(w_vec.x, kNibMask), marlin_lop3_and(w_vec.y, kNibMask));
                        const float4 sc0 = marlin_lds_f4(sc_addr0);
                        acc[mi][2 * NP + 0][0] = fmaf(dx0, fmaf(sc0.x, marlin_dotf(d[0]), sc0.z * xs0), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(dx0, fmaf(sc0.y, marlin_dotf(d[1]), sc0.w * xs0), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(dx1, fmaf(sc0.x, marlin_dotf(d[2]), sc0.z * xs1), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(dx1, fmaf(sc0.y, marlin_dotf(d[3]), sc0.w * xs1), acc[mi][2 * NP + 0][3]);
                    }
                    {
                        int d[4];
                        marlin_mma32_s8_u8(d, a, marlin_lop3_and(w_vec.z, kNibMask), marlin_lop3_and(w_vec.w, kNibMask));
                        const float4 sc1 = marlin_lds_f4_off64(sc_addr0);
                        acc[mi][2 * NP + 1][0] = fmaf(dx0, fmaf(sc1.x, marlin_dotf(d[0]), sc1.z * xs0), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(dx0, fmaf(sc1.y, marlin_dotf(d[1]), sc1.w * xs0), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(dx1, fmaf(sc1.x, marlin_dotf(d[2]), sc1.z * xs1), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(dx1, fmaf(sc1.y, marlin_dotf(d[3]), sc1.w * xs1), acc[mi][2 * NP + 1][3]);
                    }
                }
            } else {
                const int t_m = marlin_fresh_tid();
                const int lane_m = t_m & 31;
                const int warp_m = t_m >> 5;
                const int wm_m = warp_m >> 2;
                const int g_m = lane_m >> 2;
                const int tt_m = lane_m & 3;
                const int a_row_m = lane_m & 15;
                const int a_c_m = (lane_m >> 4) & 1;
                const int warp_m0 = wm_m * 64;
                const int sb = s >> 2;
                const int j64 = s & 3;
                const uint64_t ef_pol = marlin_l2_evict_first_policy();
                const TileT* const tp = get_tile_ptr(NP, sb);
                const float* const stage_mf = reinterpret_cast<const float*>(
                    smem + OFF_AM + static_cast<size_t>(cur_slot * META_STAGE));
                constexpr int kShA = (H == 0) ? 0 : 16;
                constexpr int kShB = (H == 0) ? 8 : 24;
                uint32_t b00, b01, b10, b11;
                float sa0, sb0, sa1, sb1;
                const uint32_t dp0 = marlin_ld_ef_u32(&tp->d_pairs[tt_m], ef_pol);
                const uint32_t dp1 = marlin_ld_ef_u32(&tp->d_pairs[4 + tt_m], ef_pol);
                if constexpr (WT == kMarlinTypeIQ4XS) {
                    marlin_iq4xs_unpack_b(H == 0 ? w_vec.x : w_vec.z, b00, b01);
                    marlin_iq4xs_unpack_b(H == 0 ? w_vec.y : w_vec.w, b10, b11);
                    const uint32_t ls0 = marlin_ld_ef_u32(&tp->ls_pairs[j64][tt_m], ef_pol);
                    const uint32_t ls1 = marlin_ld_ef_u32(&tp->ls_pairs[j64][4 + tt_m], ef_pol);
                    sa0 = marlin_half_at(dp0)       * static_cast<float>(static_cast<int8_t>((ls0 >> kShA) & 0xFFu));
                    sb0 = marlin_half_at(dp0 >> 16) * static_cast<float>(static_cast<int8_t>((ls0 >> kShB) & 0xFFu));
                    sa1 = marlin_half_at(dp1)       * static_cast<float>(static_cast<int8_t>((ls1 >> kShA) & 0xFFu));
                    sb1 = marlin_half_at(dp1 >> 16) * static_cast<float>(static_cast<int8_t>((ls1 >> kShB) & 0xFFu));
                } else {
                    const uint32_t* const sgrid = reinterpret_cast<const uint32_t*>(smem + OFF_GRID);
                    marlin_iq3s_unpack_b(H == 0 ? w_vec.x : w_vec.z, sgrid, b00, b01);
                    marlin_iq3s_unpack_b(H == 0 ? w_vec.y : w_vec.w, sgrid, b10, b11);
                    const uint32_t sc0 = marlin_ld_ef_u32(&tp->sc5_pairs[j64][tt_m], ef_pol);
                    const uint32_t sc1 = marlin_ld_ef_u32(&tp->sc5_pairs[j64][4 + tt_m], ef_pol);
                    sa0 = marlin_half_at(dp0)       * static_cast<float>((sc0 >> kShA) & 0xFFu);
                    sb0 = marlin_half_at(dp0 >> 16) * static_cast<float>((sc0 >> kShB) & 0xFFu);
                    sa1 = marlin_half_at(dp1)       * static_cast<float>((sc1 >> kShA) & 0xFFu);
                    sb1 = marlin_half_at(dp1 >> 16) * static_cast<float>((sc1 >> kShB) & 0xFFu);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    uint32_t a[4];
                    marlin_ldsm4(a, stage_a + marlin_smem_swizzle_off(warp_m0 + mi * 16 + a_row_m, (H << 1) | a_c_m));
                    const int r0 = warp_m0 + mi * 16 + g_m;
                    const float dx0 = stage_mf[r0 * 2 + H];
                    const float dx1 = stage_mf[(r0 + 8) * 2 + H];
                    {
                        int d[4];
                        marlin_mma32_s8_s8(d, a, b00, b01);
                        acc[mi][2 * NP + 0][0] = fmaf(sa0 * dx0, marlin_dotf(d[0]), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(sb0 * dx0, marlin_dotf(d[1]), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(sa0 * dx1, marlin_dotf(d[2]), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(sb0 * dx1, marlin_dotf(d[3]), acc[mi][2 * NP + 0][3]);
                    }
                    {
                        int d[4];
                        marlin_mma32_s8_s8(d, a, b10, b11);
                        acc[mi][2 * NP + 1][0] = fmaf(sa1 * dx0, marlin_dotf(d[0]), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(sb1 * dx0, marlin_dotf(d[1]), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(sa1 * dx1, marlin_dotf(d[2]), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(sb1 * dx1, marlin_dotf(d[3]), acc[mi][2 * NP + 1][3]);
                    }
                }
            }
        };

        stage_q4k_scales(0);
        run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, w_cur0);
        __syncwarp();
        run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, w_cur0);
        __syncwarp();
        if constexpr (WT == kMarlinTypeQ4K) {
            const uint64_t ef_pol_p = marlin_l2_evict_first_policy();
            const int l_pf1 = marlin_fresh_tid() & 31;
            w_cur0 = marlin_ld_ef_u128(get_tile_ptr(1, s >> 2)->qs[s & 3][l_pf1], ef_pol_p);
            stage_q4k_scales(1);
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, w_cur0);
            __syncwarp();
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, w_cur0);
            __syncwarp();
            if (s + 1 < ns) {
                const int sn = s + 1;
                const int l_pf0 = marlin_fresh_tid() & 31;
                w_cur0 = marlin_ld_ef_u128(get_tile_ptr(0, sn >> 2)->qs[sn & 3][l_pf0], marlin_l2_evict_first_policy());
            }
        } else {
            if (s + 1 < ns) {
                const int sn = s + 1;
                const int l_pf0 = marlin_fresh_tid() & 31;
                w_cur0 = marlin_ld_ef_u128(get_tile_ptr(0, sn >> 2)->qs[sn & 3][l_pf0], marlin_l2_evict_first_policy());
            }
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, w_cur1);
            __syncwarp();
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, w_cur1);
            __syncwarp();
            if (s + 1 < ns) {
                const int sn = s + 1;
                const int l_pf1 = marlin_fresh_tid() & 31;
                w_cur1 = marlin_ld_ef_u128(get_tile_ptr(1, sn >> 2)->qs[sn & 3][l_pf1], marlin_l2_evict_first_policy());
            }
        }
        if (++cur_slot == AST) cur_slot = 0;
    }

    marlin_cp_wait<0>();

    // Coalesced float2 (STG.64) epilogue directly from MMA accumulator layout (0 epilogue SMEM).
    const int ep_tid = marlin_fresh_tid();
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm = ep_warp >> 2;
    const int ep_wn = ep_warp & 3;
    const int ep_g = ep_lane >> 2;
    const int ep_t = ep_lane & 3;
    const int ep_m0 = static_cast<int>(blockIdx.y) * BM + ep_wm * 64;
    const int ep_n0 = static_cast<int>(blockIdx.x) * BN + ep_wn * 32;
    float* const out_e = out_f32 + static_cast<size_t>(marlin_fresh_ctaid_z()) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int gr0 = ep_m0 + mi * 16 + ep_g;
        const int gr1 = gr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gc0 = ep_n0 + ni * 8 + 2 * ep_t;
            if (gc0 + 1 < N) {
                if (gr0 < M) {
                    *reinterpret_cast<float2*>(out_e + static_cast<size_t>(gr0) * N + gc0) =
                        make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<float2*>(out_e + static_cast<size_t>(gr1) * N + gc0) =
                        make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
#else
    (void) act_u8; (void) w_tiles; (void) out_f32; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// 2b. Prefill BM=64 Marlin Direct-to-Register TC GEMM (BM=64, BN=128, BK=64, 4 warps = 128T,
//     4 CTAs/SM, ~16 KiB SMEM, 0 weight SMEM, 0 B ptxas reg-spills) for Q4_K & IQ4_XS at M <= 64.
// =================================================================================================

template <int WT>
__global__ void __launch_bounds__(128, 4)
marlin_tc_gemm_prefill_bm64_kernel(const uint8_t* __restrict__ act_u8,
                                   const typename MarlinTileTypeOf<WT>::type* __restrict__ w_tiles,
                                   float* __restrict__ out_f32,
                                   int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "BM=64 prefill supports Q4_K & IQ4_XS");
    using TileT = typename MarlinTileTypeOf<WT>::type;
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * BK;                                 // 4,096 B (3x = 12,288 B)
    constexpr int META_ROW_B = (WT == kMarlinTypeQ4K) ? 16 : 8;
    constexpr int META_STAGE = BM * META_ROW_B;                        // 512 or 1,024 B
    constexpr uint32_t OFF_AM = static_cast<uint32_t>(AST * ACT_STAGE);
    constexpr uint32_t OFF_SC = OFF_AM + static_cast<uint32_t>(AST * META_STAGE);

    extern __shared__ __align__(16) uint8_t smem[];
    const int ns = K >> 6;

    auto load_act_slot = [&](int s, int slot) {
        const int t_la = marlin_fresh_tid();
        const int dr = t_la >> 2;      // 0..31
        const int dq = t_la & 3;       // 0..3
        const int m0_la = static_cast<int>(blockIdx.y) * BM;
        const size_t row_b = static_cast<size_t>(K >> 6) * static_cast<size_t>(kActBlockBytes);
        const uint8_t* const act_e = act_u8 + static_cast<size_t>(marlin_fresh_ctaid_z()) * static_cast<size_t>(M) * row_b;
        const uint32_t sm_b = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const uint32_t q_base = sm_b + static_cast<uint32_t>(slot * ACT_STAGE);
        const uint32_t m_base = sm_b + OFF_AM + static_cast<uint32_t>(slot * META_STAGE);
        {
            const int gr0 = m0_la + dr;
            const bool ok0 = gr0 < M;
            const uint8_t* blk0 = ok0
                ? (act_e + static_cast<size_t>(gr0) * row_b + static_cast<size_t>(s) * kActBlockBytes)
                : act_e;
            marlin_cp16(q_base + marlin_smem_swizzle_off(dr, dq), blk0 + dq * 16, ok0 ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    marlin_cp16_ca(m_base + static_cast<uint32_t>(dr * 16), blk0 + 64, ok0 ? 16u : 0u);
                } else {
                    marlin_cp8(m_base + static_cast<uint32_t>(dr * 8), blk0 + 64, ok0 ? 8u : 0u);
                }
            }
        }
        {
            const int r1 = dr + 32;
            const int gr1 = m0_la + r1;
            const bool ok1 = gr1 < M;
            const uint8_t* blk1 = ok1
                ? (act_e + static_cast<size_t>(gr1) * row_b + static_cast<size_t>(s) * kActBlockBytes)
                : act_e;
            marlin_cp16(q_base + marlin_smem_swizzle_off(r1, dq), blk1 + dq * 16, ok1 ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    marlin_cp16_ca(m_base + static_cast<uint32_t>(r1 * 16), blk1 + 64, ok1 ? 16u : 0u);
                } else {
                    marlin_cp8(m_base + static_cast<uint32_t>(r1 * 8), blk1 + 64, ok1 ? 8u : 0u);
                }
            }
        }
    };

#pragma unroll
    for (int p = 0; p < AST - 1; ++p) {
        if (p < ns) load_act_slot(p, p);
        marlin_cp_commit();
    }

    auto get_tile_ptr = [&](int np_idx, int sb_idx) -> const TileT* {
        const int wn_l = (marlin_fresh_tid() >> 5) & 3;
        const size_t nt_l = static_cast<size_t>(marlin_fresh_ctaid_z()) * static_cast<size_t>(N >> 4) +
                            static_cast<size_t>(blockIdx.x) * 8u + static_cast<size_t>(wn_l * 2 + np_idx);
        return w_tiles + nt_l * static_cast<size_t>(K >> 8) + sb_idx;
    };

    uint4 w_cur0, w_cur1;
    {
        const uint64_t ef_pol0 = marlin_l2_evict_first_policy();
        const int l0 = marlin_fresh_tid() & 31;
        w_cur0 = marlin_ld_ef_u128(get_tile_ptr(0, 0)->qs[0][l0], ef_pol0);
        if constexpr (WT != kMarlinTypeQ4K) {
            w_cur1 = marlin_ld_ef_u128(get_tile_ptr(1, 0)->qs[0][l0], ef_pol0);
        }
    }

    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    int cur_slot = 0;

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        marlin_cp_wait<AST - 2>();
        __syncthreads();

        const int load_s = s + (AST - 1);
        if (load_s < ns) {
            const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
            load_act_slot(load_s, load_slot);
        }
        marlin_cp_commit();

        auto stage_q4k_scales = [&](int np_idx) {
            if constexpr (WT == kMarlinTypeQ4K) {
                const int t_s = marlin_fresh_tid();
                const int lane_s = t_s & 31;
                if ((lane_s >> 2) == 0) {
                    const int warp_s = t_s >> 5;
                    const int tt_s = lane_s & 3;
                    const int sb_s = s >> 2;
                    const int j64_s = s & 3;
                    const TileT* const tp = get_tile_ptr(np_idx, sb_s);
                    const uint64_t ef_pol_s = marlin_l2_evict_first_policy();
                    float4* const sc_w = reinterpret_cast<float4*>(smem + OFF_SC) + warp_s * 16 + tt_s;
                    {
                        const uint2 dm0 = marlin_ld_ef_u64(tp->dm_pairs[tt_s], ef_pol_s);
                        const uint2 sm0 = marlin_ld_ef_u64(tp->sm_pairs[j64_s][tt_s], ef_pol_s);
                        const float d0a = marlin_half_at(dm0.x);
                        const float m0a = -marlin_half_at(dm0.x >> 16);
                        const float d0b = marlin_half_at(dm0.y);
                        const float m0b = -marlin_half_at(dm0.y >> 16);
                        sc_w[0] = make_float4(d0a * static_cast<float>(sm0.x & 0xFFu),
                                              d0b * static_cast<float>(sm0.y & 0xFFu),
                                              m0a * static_cast<float>((sm0.x >> 8) & 0xFFu),
                                              m0b * static_cast<float>((sm0.y >> 8) & 0xFFu));
                        sc_w[8] = make_float4((d0a * 0.0625f) * static_cast<float>((sm0.x >> 16) & 0xFFu),
                                              (d0b * 0.0625f) * static_cast<float>((sm0.y >> 16) & 0xFFu),
                                              m0a * static_cast<float>((sm0.x >> 24) & 0xFFu),
                                              m0b * static_cast<float>((sm0.y >> 24) & 0xFFu));
                    }
                    {
                        const uint2 dm1 = marlin_ld_ef_u64(tp->dm_pairs[4 + tt_s], ef_pol_s);
                        const uint2 sm1 = marlin_ld_ef_u64(tp->sm_pairs[j64_s][4 + tt_s], ef_pol_s);
                        const float d1a = marlin_half_at(dm1.x);
                        const float m1a = -marlin_half_at(dm1.x >> 16);
                        const float d1b = marlin_half_at(dm1.y);
                        const float m1b = -marlin_half_at(dm1.y >> 16);
                        sc_w[4]  = make_float4(d1a * static_cast<float>(sm1.x & 0xFFu),
                                               d1b * static_cast<float>(sm1.y & 0xFFu),
                                               m1a * static_cast<float>((sm1.x >> 8) & 0xFFu),
                                               m1b * static_cast<float>((sm1.y >> 8) & 0xFFu));
                        sc_w[12] = make_float4((d1a * 0.0625f) * static_cast<float>((sm1.x >> 16) & 0xFFu),
                                               (d1b * 0.0625f) * static_cast<float>((sm1.y >> 16) & 0xFFu),
                                               m1a * static_cast<float>((sm1.x >> 24) & 0xFFu),
                                               m1b * static_cast<float>((sm1.y >> 24) & 0xFFu));
                    }
                }
                __syncwarp();
            }
        };

        auto run_np_half = [&](auto np_tag, auto h_tag, const uint4& w_vec) {
            constexpr int NP = decltype(np_tag)::value;
            constexpr int H = decltype(h_tag)::value;
            const uint32_t sm_base_m = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const uint32_t stage_a = sm_base_m + static_cast<uint32_t>(cur_slot * ACT_STAGE);
            if constexpr (WT == kMarlinTypeQ4K) {
                constexpr uint32_t kNibMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int t_i = marlin_fresh_tid();
                    const int l_i = t_i & 31;
                    const int w_i = t_i >> 5;
                    uint32_t a[4];
                    marlin_ldsm4(a, stage_a + marlin_smem_swizzle_off(mi * 16 + (l_i & 15), (H << 1) | ((l_i >> 4) & 1)));
                    const uint32_t mr0 = sm_base_m + OFF_AM + static_cast<uint32_t>(cur_slot * META_STAGE) +
                                         static_cast<uint32_t>((mi * 16 + (l_i >> 2)) * 16);
                    const uint4 am0 = marlin_lds_u4(mr0);
                    const float dx0 = __uint_as_float(H == 0 ? am0.x : am0.y);
                    const float xs0 = __uint_as_float(H == 0 ? am0.z : am0.w);
                    const uint4 am1 = marlin_lds_u4(mr0 + 128u);
                    const float dx1 = __uint_as_float(H == 0 ? am1.x : am1.y);
                    const float xs1 = __uint_as_float(H == 0 ? am1.z : am1.w);
                    const uint32_t sc_addr0 = sm_base_m + OFF_SC +
                                              static_cast<uint32_t>((w_i * 16 + H * 8 + (l_i & 3)) * 16);
                    {
                        int d[4];
                        marlin_mma32_s8_u8(d, a, marlin_lop3_and(w_vec.x, kNibMask), marlin_lop3_and(w_vec.y, kNibMask));
                        const float4 sc0 = marlin_lds_f4(sc_addr0);
                        acc[mi][2 * NP + 0][0] = fmaf(dx0, fmaf(sc0.x, marlin_dotf(d[0]), sc0.z * xs0), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(dx0, fmaf(sc0.y, marlin_dotf(d[1]), sc0.w * xs0), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(dx1, fmaf(sc0.x, marlin_dotf(d[2]), sc0.z * xs1), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(dx1, fmaf(sc0.y, marlin_dotf(d[3]), sc0.w * xs1), acc[mi][2 * NP + 0][3]);
                    }
                    {
                        int d[4];
                        marlin_mma32_s8_u8(d, a, marlin_lop3_and(w_vec.z, kNibMask), marlin_lop3_and(w_vec.w, kNibMask));
                        const float4 sc1 = marlin_lds_f4_off64(sc_addr0);
                        acc[mi][2 * NP + 1][0] = fmaf(dx0, fmaf(sc1.x, marlin_dotf(d[0]), sc1.z * xs0), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(dx0, fmaf(sc1.y, marlin_dotf(d[1]), sc1.w * xs0), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(dx1, fmaf(sc1.x, marlin_dotf(d[2]), sc1.z * xs1), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(dx1, fmaf(sc1.y, marlin_dotf(d[3]), sc1.w * xs1), acc[mi][2 * NP + 1][3]);
                    }
                }
            } else {
                const int t_m = marlin_fresh_tid();
                const int lane_m = t_m & 31;
                const int g_m = lane_m >> 2;
                const int tt_m = lane_m & 3;
                const int a_row_m = lane_m & 15;
                const int a_c_m = (lane_m >> 4) & 1;
                const int sb = s >> 2;
                const int j64 = s & 3;
                const TileT* const tp = get_tile_ptr(NP, sb);
                const float* const stage_mf = reinterpret_cast<const float*>(
                    smem + OFF_AM + static_cast<size_t>(cur_slot * META_STAGE));
                constexpr int kShA = (H == 0) ? 0 : 16;
                constexpr int kShB = (H == 0) ? 8 : 24;
                uint32_t b00, b01, b10, b11;
                marlin_iq4xs_unpack_b(H == 0 ? w_vec.x : w_vec.z, b00, b01);
                marlin_iq4xs_unpack_b(H == 0 ? w_vec.y : w_vec.w, b10, b11);
                const uint64_t ef_pol_i = marlin_l2_evict_first_policy();
                const uint32_t dp0 = marlin_ld_ef_u32(&tp->d_pairs[tt_m], ef_pol_i);
                const uint32_t dp1 = marlin_ld_ef_u32(&tp->d_pairs[4 + tt_m], ef_pol_i);
                const uint32_t ls0 = marlin_ld_ef_u32(&tp->ls_pairs[j64][tt_m], ef_pol_i);
                const uint32_t ls1 = marlin_ld_ef_u32(&tp->ls_pairs[j64][4 + tt_m], ef_pol_i);
                const float sa0 = marlin_half_at(dp0)       * static_cast<float>(static_cast<int8_t>((ls0 >> kShA) & 0xFFu));
                const float sb0 = marlin_half_at(dp0 >> 16) * static_cast<float>(static_cast<int8_t>((ls0 >> kShB) & 0xFFu));
                const float sa1 = marlin_half_at(dp1)       * static_cast<float>(static_cast<int8_t>((ls1 >> kShA) & 0xFFu));
                const float sb1 = marlin_half_at(dp1 >> 16) * static_cast<float>(static_cast<int8_t>((ls1 >> kShB) & 0xFFu));
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    uint32_t a[4];
                    marlin_ldsm4(a, stage_a + marlin_smem_swizzle_off(mi * 16 + a_row_m, (H << 1) | a_c_m));
                    const int r0 = mi * 16 + g_m;
                    const float dx0 = stage_mf[r0 * 2 + H];
                    const float dx1 = stage_mf[(r0 + 8) * 2 + H];
                    {
                        int d[4];
                        marlin_mma32_s8_s8(d, a, b00, b01);
                        acc[mi][2 * NP + 0][0] = fmaf(sa0 * dx0, marlin_dotf(d[0]), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(sb0 * dx0, marlin_dotf(d[1]), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(sa0 * dx1, marlin_dotf(d[2]), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(sb0 * dx1, marlin_dotf(d[3]), acc[mi][2 * NP + 0][3]);
                    }
                    {
                        int d[4];
                        marlin_mma32_s8_s8(d, a, b10, b11);
                        acc[mi][2 * NP + 1][0] = fmaf(sa1 * dx0, marlin_dotf(d[0]), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(sb1 * dx0, marlin_dotf(d[1]), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(sa1 * dx1, marlin_dotf(d[2]), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(sb1 * dx1, marlin_dotf(d[3]), acc[mi][2 * NP + 1][3]);
                    }
                }
            }
        };

        stage_q4k_scales(0);
        run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, w_cur0);
        __syncwarp();
        run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, w_cur0);
        __syncwarp();
        if constexpr (WT == kMarlinTypeQ4K) {
            const uint64_t ef_pol_p = marlin_l2_evict_first_policy();
            const int l_pf1 = marlin_fresh_tid() & 31;
            w_cur0 = marlin_ld_ef_u128(get_tile_ptr(1, s >> 2)->qs[s & 3][l_pf1], ef_pol_p);
            stage_q4k_scales(1);
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, w_cur0);
            __syncwarp();
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, w_cur0);
            __syncwarp();
            if (s + 1 < ns) {
                const int sn = s + 1;
                const int l_pf0 = marlin_fresh_tid() & 31;
                w_cur0 = marlin_ld_ef_u128(get_tile_ptr(0, sn >> 2)->qs[sn & 3][l_pf0], marlin_l2_evict_first_policy());
            }
        } else {
            if (s + 1 < ns) {
                const int sn = s + 1;
                const int l_pf0 = marlin_fresh_tid() & 31;
                w_cur0 = marlin_ld_ef_u128(get_tile_ptr(0, sn >> 2)->qs[sn & 3][l_pf0], marlin_l2_evict_first_policy());
            }
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, w_cur1);
            __syncwarp();
            run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, w_cur1);
            __syncwarp();
            if (s + 1 < ns) {
                const int sn = s + 1;
                const int l_pf1 = marlin_fresh_tid() & 31;
                w_cur1 = marlin_ld_ef_u128(get_tile_ptr(1, sn >> 2)->qs[sn & 3][l_pf1], marlin_l2_evict_first_policy());
            }
        }
        if (++cur_slot == AST) cur_slot = 0;
    }

    marlin_cp_wait<0>();

    const int ep_tid = marlin_fresh_tid();
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_g = ep_lane >> 2;
    const int ep_t = ep_lane & 3;
    const int ep_m0 = static_cast<int>(blockIdx.y) * BM;
    const int ep_n0 = static_cast<int>(blockIdx.x) * BN + ep_warp * 32;
    float* const out_e = out_f32 + static_cast<size_t>(marlin_fresh_ctaid_z()) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int gr0 = ep_m0 + mi * 16 + ep_g;
        const int gr1 = gr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gc0 = ep_n0 + ni * 8 + 2 * ep_t;
            if (gc0 + 1 < N) {
                if (gr0 < M) {
                    *reinterpret_cast<float2*>(out_e + static_cast<size_t>(gr0) * N + gc0) =
                        make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<float2*>(out_e + static_cast<size_t>(gr1) * N + gc0) =
                        make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
#else
    (void) act_u8; (void) w_tiles; (void) out_f32; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// 3. Short-Batch Decode Marlin TC GEMM Kernel (BM=16, BN=64, BK=64, 4 warps = 128 threads, 4 CTA/SM)
//    Reuses the exact same `pack-trunk40 v2` binary tiles with ~4 KiB SMEM & 0 B ptxas reg-spills.
// =================================================================================================

template <int WT>
__global__ void __launch_bounds__(128, 4)
marlin_tc_gemm_decode_kernel(const uint8_t* __restrict__ act_u8,
                             const typename MarlinTileTypeOf<WT>::type* __restrict__ w_tiles,
                             float* __restrict__ out_f32,
                             int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "decode kernel supports Q4_K & IQ4_XS");
    using TileT = typename MarlinTileTypeOf<WT>::type;
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * BK;                                 // 1,024 B (3x = 3,072 B)
    constexpr int META_ROW_B = (WT == kMarlinTypeQ4K) ? 16 : 8;
    constexpr int META_STAGE = BM * META_ROW_B;                        // 128 or 256 B (3x = 384 or 768 B)

    if (blockIdx.z != 0u) {
        const size_t ez = static_cast<size_t>(blockIdx.z);
        act_u8  += ez * static_cast<size_t>(M) * static_cast<size_t>(K >> 6) * static_cast<size_t>(kActBlockBytes);
        w_tiles += ez * static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8);
        out_f32 += ez * static_cast<size_t>(M) * static_cast<size_t>(N);
    }

    __shared__ __align__(16) uint8_t s_aq[AST * ACT_STAGE];
    __shared__ __align__(16) uint8_t s_am[AST * META_STAGE];
    const uint32_t aq_base = static_cast<uint32_t>(__cvta_generic_to_shared(s_aq));
    const uint32_t am_base = static_cast<uint32_t>(__cvta_generic_to_shared(s_am));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;         // 0..3 -> 16 neurons/warp (1 super-tile)
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int ns = K >> 6;
    const int k_tiles = K >> 8;
    const size_t act_row_bytes = static_cast<size_t>(ns) * static_cast<size_t>(kActBlockBytes);
    const uint64_t ef_pol = marlin_l2_evict_first_policy();

    const int nt = (n0 >> 4) + warp;
    const TileT* const tile_base = w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(k_tiles);

    auto load_act_slot = [&](int s, int slot) {
        if (tid < 64) {
            const int dr = tid >> 2;   // 0..15
            const int dq = tid & 3;    // 0..3
            const int gr = m0 + dr;
            const bool ok = gr < M;
            const uint8_t* blk = ok
                ? (act_u8 + static_cast<size_t>(gr) * act_row_bytes + static_cast<size_t>(s) * kActBlockBytes)
                : act_u8;
            marlin_cp16(aq_base + static_cast<uint32_t>(slot * ACT_STAGE) + marlin_smem_swizzle_off(dr, dq),
                        blk + dq * 16, ok ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    marlin_cp16_ca(am_base + static_cast<uint32_t>(slot * META_STAGE + dr * 16), blk + 64, ok ? 16u : 0u);
                } else {
                    marlin_cp8(am_base + static_cast<uint32_t>(slot * META_STAGE + dr * 8), blk + 64, ok ? 8u : 0u);
                }
            }
        }
    };

#pragma unroll
    for (int p = 0; p < AST - 1; ++p) {
        if (p < ns) load_act_slot(p, p);
        marlin_cp_commit();
    }

    uint4 w_cur = marlin_ld_ef_u128(tile_base[0].qs[0][lane], ef_pol);
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const int a_lane_row = lane & 15;
    const int a_lane_c = (lane >> 4) & 1;
    int cur_slot = 0;

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        marlin_cp_wait<AST - 2>();
        __syncthreads();

        const int load_s = s + (AST - 1);
        if (load_s < ns) {
            const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
            load_act_slot(load_s, load_slot);
        }
        marlin_cp_commit();

        uint4 w_nxt{};
        if (s + 1 < ns) {
            const int sn = s + 1;
            w_nxt = marlin_ld_ef_u128(tile_base[sn >> 2].qs[sn & 3][lane], ef_pol);
        }

        const int sb = s >> 2;
        const int j64 = s & 3;
        const TileT* const tp = tile_base + sb;
        const uint32_t stage_a = aq_base + static_cast<uint32_t>(cur_slot * ACT_STAGE);
        const uint8_t* const stage_m = s_am + static_cast<size_t>(cur_slot * META_STAGE);

        if constexpr (WT == kMarlinTypeQ4K) {
            const uint2 dm0 = marlin_ld_ef_u64(tp->dm_pairs[t], ef_pol);
            const uint2 dm1 = marlin_ld_ef_u64(tp->dm_pairs[4 + t], ef_pol);
            const uint2 sm0 = marlin_ld_ef_u64(tp->sm_pairs[j64][t], ef_pol);
            const uint2 sm1 = marlin_ld_ef_u64(tp->sm_pairs[j64][4 + t], ef_pol);
            const uint4 am0 = *reinterpret_cast<const uint4*>(stage_m + g * 16);
            const uint4 am1 = *reinterpret_cast<const uint4*>(stage_m + (g + 8) * 16);

            auto run_h = [&](auto h_tag) {
                constexpr int H = decltype(h_tag)::value;
                constexpr uint32_t kMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                constexpr float kHs = (H == 0) ? 1.0f : 0.0625f;
                constexpr int kScS = (H == 0) ? 0 : 16;
                constexpr int kMnS = (H == 0) ? 8 : 24;
                uint32_t a[4];
                marlin_ldsm4(a, stage_a + marlin_smem_swizzle_off(a_lane_row, (H << 1) | a_lane_c));
                const float dx0 = __uint_as_float(H == 0 ? am0.x : am0.y);
                const float dx1 = __uint_as_float(H == 0 ? am1.x : am1.y);
                const float xs0 = __uint_as_float(H == 0 ? am0.z : am0.w);
                const float xs1 = __uint_as_float(H == 0 ? am1.z : am1.w);
                {
                    int d[4];
                    marlin_mma32_s8_u8(d, a, marlin_lop3_and(w_cur.x, kMask), marlin_lop3_and(w_cur.y, kMask));
                    const float sa = (marlin_half_at(dm0.x) * kHs) * static_cast<float>((sm0.x >> kScS) & 0xFFu);
                    const float sb = (marlin_half_at(dm0.y) * kHs) * static_cast<float>((sm0.y >> kScS) & 0xFFu);
                    const float ma = -(marlin_half_at(dm0.x >> 16) * static_cast<float>((sm0.x >> kMnS) & 0xFFu));
                    const float mb = -(marlin_half_at(dm0.y >> 16) * static_cast<float>((sm0.y >> kMnS) & 0xFFu));
                    acc[0][0] = fmaf(dx0, fmaf(sa, marlin_dotf(d[0]), ma * xs0), acc[0][0]);
                    acc[0][1] = fmaf(dx0, fmaf(sb, marlin_dotf(d[1]), mb * xs0), acc[0][1]);
                    acc[0][2] = fmaf(dx1, fmaf(sa, marlin_dotf(d[2]), ma * xs1), acc[0][2]);
                    acc[0][3] = fmaf(dx1, fmaf(sb, marlin_dotf(d[3]), mb * xs1), acc[0][3]);
                }
                {
                    int d[4];
                    marlin_mma32_s8_u8(d, a, marlin_lop3_and(w_cur.z, kMask), marlin_lop3_and(w_cur.w, kMask));
                    const float sa = (marlin_half_at(dm1.x) * kHs) * static_cast<float>((sm1.x >> kScS) & 0xFFu);
                    const float sb = (marlin_half_at(dm1.y) * kHs) * static_cast<float>((sm1.y >> kScS) & 0xFFu);
                    const float ma = -(marlin_half_at(dm1.x >> 16) * static_cast<float>((sm1.x >> kMnS) & 0xFFu));
                    const float mb = -(marlin_half_at(dm1.y >> 16) * static_cast<float>((sm1.y >> kMnS) & 0xFFu));
                    acc[1][0] = fmaf(dx0, fmaf(sa, marlin_dotf(d[0]), ma * xs0), acc[1][0]);
                    acc[1][1] = fmaf(dx0, fmaf(sb, marlin_dotf(d[1]), mb * xs0), acc[1][1]);
                    acc[1][2] = fmaf(dx1, fmaf(sa, marlin_dotf(d[2]), ma * xs1), acc[1][2]);
                    acc[1][3] = fmaf(dx1, fmaf(sb, marlin_dotf(d[3]), mb * xs1), acc[1][3]);
                }
            };
            run_h(std::integral_constant<int, 0>{});
            run_h(std::integral_constant<int, 1>{});
        } else {
            const uint32_t dp0 = marlin_ld_ef_u32(&tp->d_pairs[t], ef_pol);
            const uint32_t dp1 = marlin_ld_ef_u32(&tp->d_pairs[4 + t], ef_pol);
            const uint32_t ls0 = marlin_ld_ef_u32(&tp->ls_pairs[j64][t], ef_pol);
            const uint32_t ls1 = marlin_ld_ef_u32(&tp->ls_pairs[j64][4 + t], ef_pol);
            const float2 am0 = *reinterpret_cast<const float2*>(stage_m + g * 8);
            const float2 am1 = *reinterpret_cast<const float2*>(stage_m + (g + 8) * 8);

            auto run_h = [&](auto h_tag) {
                constexpr int H = decltype(h_tag)::value;
                constexpr int kShA = (H == 0) ? 0 : 16;
                constexpr int kShB = (H == 0) ? 8 : 24;
                uint32_t a[4];
                marlin_ldsm4(a, stage_a + marlin_smem_swizzle_off(a_lane_row, (H << 1) | a_lane_c));
                const float dx0 = (H == 0) ? am0.x : am0.y;
                const float dx1 = (H == 0) ? am1.x : am1.y;
                uint32_t b00, b01, b10, b11;
                marlin_iq4xs_unpack_b(H == 0 ? w_cur.x : w_cur.z, b00, b01);
                marlin_iq4xs_unpack_b(H == 0 ? w_cur.y : w_cur.w, b10, b11);
                {
                    int d[4];
                    marlin_mma32_s8_s8(d, a, b00, b01);
                    const float sa = marlin_half_at(dp0)       * static_cast<float>(static_cast<int8_t>((ls0 >> kShA) & 0xFFu));
                    const float sb = marlin_half_at(dp0 >> 16) * static_cast<float>(static_cast<int8_t>((ls0 >> kShB) & 0xFFu));
                    acc[0][0] = fmaf(sa * dx0, marlin_dotf(d[0]), acc[0][0]);
                    acc[0][1] = fmaf(sb * dx0, marlin_dotf(d[1]), acc[0][1]);
                    acc[0][2] = fmaf(sa * dx1, marlin_dotf(d[2]), acc[0][2]);
                    acc[0][3] = fmaf(sb * dx1, marlin_dotf(d[3]), acc[0][3]);
                }
                {
                    int d[4];
                    marlin_mma32_s8_s8(d, a, b10, b11);
                    const float sa = marlin_half_at(dp1)       * static_cast<float>(static_cast<int8_t>((ls1 >> kShA) & 0xFFu));
                    const float sb = marlin_half_at(dp1 >> 16) * static_cast<float>(static_cast<int8_t>((ls1 >> kShB) & 0xFFu));
                    acc[1][0] = fmaf(sa * dx0, marlin_dotf(d[0]), acc[1][0]);
                    acc[1][1] = fmaf(sb * dx0, marlin_dotf(d[1]), acc[1][1]);
                    acc[1][2] = fmaf(sa * dx1, marlin_dotf(d[2]), acc[1][2]);
                    acc[1][3] = fmaf(sb * dx1, marlin_dotf(d[3]), acc[1][3]);
                }
            };
            run_h(std::integral_constant<int, 0>{});
            run_h(std::integral_constant<int, 1>{});
        }

        w_cur = w_nxt;
        if (++cur_slot == AST) cur_slot = 0;
    }

    marlin_cp_wait<0>();

    const int gr0 = m0 + g;
    const int gr1 = gr0 + 8;
    const int wn0 = n0 + warp * 16;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gc0 = wn0 + ni * 8 + 2 * t;
        if (gc0 + 1 < N) {
            if (gr0 < M) {
                *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(gr0) * N + gc0) =
                    make_float2(acc[ni][0], acc[ni][1]);
            }
            if (gr1 < M) {
                *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(gr1) * N + gc0) =
                    make_float2(acc[ni][2], acc[ni][3]);
            }
        }
    }
#else
    (void) act_u8; (void) w_tiles; (void) out_f32; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// 3b. Swap-AB Short-Batch Decode Marlin TC GEMM (M in 2..8: BN_T=8, BM_N=64, BK=64, 4 warps = 128T,
//     6 CTAs/SM, 0 weight SMEM, ~2.1 KiB union SMEM, 0 B ptxas reg-spills):
//     Maps N_out -> MMA_M=16, M <= 8 -> MMA_N=8 (zero wasted M-lanes, 2x fewer MMAs than BM=16).
//     Consumes `pack-trunk40 v2` `MarlinTile*::qs` directly as MMA A-operand with 0 shuffles.
// =================================================================================================

template <int WT>
__global__ void __launch_bounds__(128, 6)
marlin_tc_gemm_decode_swapab_kernel(const uint8_t* __restrict__ act_u8,
                                    const typename MarlinTileTypeOf<WT>::type* __restrict__ w_tiles,
                                    float* __restrict__ out_f32,
                                    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "Swap-AB decode supports Q4_K & IQ4_XS");
    using TileT = typename MarlinTileTypeOf<WT>::type;
    constexpr int BN_T = 8;
    constexpr int BM_N = 64;
    constexpr int BK = 64;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BN_T * BK;                               // 512 B (3x = 1,536 B)
    constexpr int META_ROW_B = (WT == kMarlinTypeQ4K) ? 16 : 8;
    constexpr int META_STAGE = BN_T * META_ROW_B;                      // 64 or 128 B (3x = 192 or 384 B)

    if (blockIdx.z != 0u) {
        const size_t ez = static_cast<size_t>(blockIdx.z);
        act_u8  += ez * static_cast<size_t>(M) * static_cast<size_t>(K >> 6) * static_cast<size_t>(kActBlockBytes);
        w_tiles += ez * static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8);
        out_f32 += ez * static_cast<size_t>(M) * static_cast<size_t>(N);
    }

    __shared__ union {
        struct {
            alignas(16) uint8_t aq[AST * ACT_STAGE];
            alignas(16) uint8_t am[AST * META_STAGE];
        } pipe;
        alignas(16) float s_out[BN_T][68];                             // 2,176 B padded epilogue (0 conflicts)
    } u;
    const uint32_t aq_base = static_cast<uint32_t>(__cvta_generic_to_shared(u.pipe.aq));
    const uint32_t am_base = static_cast<uint32_t>(__cvta_generic_to_shared(u.pipe.am));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;         // 0..3 -> 16 neurons/warp (1 super-tile)
    const int lane = tid & 31;
    const int g = lane >> 2;           // 0..7 -> neuron g / g+8 (A-rows) and token g (B-cols)
    const int t = lane & 3;            // 0..3 -> k-quad 4*t (A/B) and token pair 2*t+{0,1} (D-cols)
    const int m0 = static_cast<int>(blockIdx.y) * BN_T;
    const int n0 = static_cast<int>(blockIdx.x) * BM_N;
    const int ns = K >> 6;
    const int k_tiles = K >> 8;
    const size_t act_row_bytes = static_cast<size_t>(ns) * static_cast<size_t>(kActBlockBytes);
    const uint64_t ef_pol = marlin_l2_evict_first_policy();

    const int nt = (n0 >> 4) + warp;
    const TileT* const tile_base = w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(k_tiles);

    auto load_act_slot = [&](int s, int slot) {
        if (tid < 32) {
            const int dr = tid >> 2;   // 0..7
            const int dq = tid & 3;    // 0..3
            const int gr = m0 + dr;
            const bool ok = gr < M;
            const uint8_t* blk = ok
                ? (act_u8 + static_cast<size_t>(gr) * act_row_bytes + static_cast<size_t>(s) * kActBlockBytes)
                : act_u8;
            marlin_cp16(aq_base + static_cast<uint32_t>(slot * ACT_STAGE) + marlin_smem_swizzle_off(dr, dq),
                        blk + dq * 16, ok ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    marlin_cp16_ca(am_base + static_cast<uint32_t>(slot * META_STAGE + dr * 16), blk + 64, ok ? 16u : 0u);
                } else {
                    marlin_cp8(am_base + static_cast<uint32_t>(slot * META_STAGE + dr * 8), blk + 64, ok ? 8u : 0u);
                }
            }
        }
    };

#pragma unroll
    for (int p = 0; p < AST - 1; ++p) {
        if (p < ns) load_act_slot(p, p);
        marlin_cp_commit();
    }

    uint4 w_cur = marlin_ld_ef_u128(tile_base[0].qs[0][lane], ef_pol);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // (g, 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)
    int cur_slot = 0;

    const int p_g = g >> 1;
    const int sub_g = g & 1;

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        marlin_cp_wait<AST - 2>();
        __syncthreads();

        const int load_s = s + (AST - 1);
        if (load_s < ns) {
            const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
            load_act_slot(load_s, load_slot);
        }
        marlin_cp_commit();

        uint4 w_nxt{};
        if (s + 1 < ns) {
            const int sn = s + 1;
            w_nxt = marlin_ld_ef_u128(tile_base[sn >> 2].qs[sn & 3][lane], ef_pol);
        }

        const int sb = s >> 2;
        const int j64 = s & 3;
        const TileT* const tp = tile_base + sb;
        const uint32_t stage_a = aq_base + static_cast<uint32_t>(cur_slot * ACT_STAGE);
        const uint32_t stage_m = am_base + static_cast<uint32_t>(cur_slot * META_STAGE);

        if constexpr (WT == kMarlinTypeQ4K) {
            const uint32_t dm0 = marlin_ld_ef_u32(&tp->dm_pairs[p_g][sub_g], ef_pol);
            const uint32_t dm1 = marlin_ld_ef_u32(&tp->dm_pairs[4 + p_g][sub_g], ef_pol);
            const uint32_t sm0 = marlin_ld_ef_u32(&tp->sm_pairs[j64][p_g][sub_g], ef_pol);
            const uint32_t sm1 = marlin_ld_ef_u32(&tp->sm_pairs[j64][4 + p_g][sub_g], ef_pol);
            const float d0_f = marlin_half_at(dm0), m0_f = -marlin_half_at(dm0 >> 16);
            const float d1_f = marlin_half_at(dm1), m1_f = -marlin_half_at(dm1 >> 16);
            const uint4 am0 = marlin_lds_u4(stage_m + static_cast<uint32_t>((2 * t + 0) * 16));
            const uint4 am1 = marlin_lds_u4(stage_m + static_cast<uint32_t>((2 * t + 1) * 16));

            auto run_h = [&](auto h_tag) {
                constexpr int H = decltype(h_tag)::value;
                constexpr uint32_t kMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                constexpr float kHs = (H == 0) ? 1.0f : 0.0625f;
                constexpr int kScS = (H == 0) ? 0 : 16;
                constexpr int kMnS = (H == 0) ? 8 : 24;
                const uint32_t a[4] = {
                    marlin_lop3_and(w_cur.x, kMask),
                    marlin_lop3_and(w_cur.z, kMask),
                    marlin_lop3_and(w_cur.y, kMask),
                    marlin_lop3_and(w_cur.w, kMask),
                };
                const uint32_t b0 = marlin_lds_u32(stage_a + marlin_smem_swizzle_off(g, 2 * H + 0) + static_cast<uint32_t>(4 * t));
                const uint32_t b1 = marlin_lds_u32(stage_a + marlin_smem_swizzle_off(g, 2 * H + 1) + static_cast<uint32_t>(4 * t));
                int d[4];
                marlin_mma32_u8_s8(d, a, b0, b1);
                const float dx0 = __uint_as_float(H == 0 ? am0.x : am0.y);
                const float xs0 = __uint_as_float(H == 0 ? am0.z : am0.w);
                const float dx1 = __uint_as_float(H == 0 ? am1.x : am1.y);
                const float xs1 = __uint_as_float(H == 0 ? am1.z : am1.w);
                const float s0 = (d0_f * kHs) * static_cast<float>((sm0 >> kScS) & 0xFFu);
                const float s1 = (d1_f * kHs) * static_cast<float>((sm1 >> kScS) & 0xFFu);
                const float mn0 = m0_f * static_cast<float>((sm0 >> kMnS) & 0xFFu);
                const float mn1 = m1_f * static_cast<float>((sm1 >> kMnS) & 0xFFu);
                acc[0] = fmaf(dx0, fmaf(s0, marlin_dotf(d[0]), mn0 * xs0), acc[0]);
                acc[1] = fmaf(dx1, fmaf(s0, marlin_dotf(d[1]), mn0 * xs1), acc[1]);
                acc[2] = fmaf(dx0, fmaf(s1, marlin_dotf(d[2]), mn1 * xs0), acc[2]);
                acc[3] = fmaf(dx1, fmaf(s1, marlin_dotf(d[3]), mn1 * xs1), acc[3]);
            };
            run_h(std::integral_constant<int, 0>{});
            run_h(std::integral_constant<int, 1>{});
        } else {
            const uint32_t dp0 = marlin_ld_ef_u32(&tp->d_pairs[p_g], ef_pol);
            const uint32_t dp1 = marlin_ld_ef_u32(&tp->d_pairs[4 + p_g], ef_pol);
            const uint32_t ls0 = marlin_ld_ef_u32(&tp->ls_pairs[j64][p_g], ef_pol);
            const uint32_t ls1 = marlin_ld_ef_u32(&tp->ls_pairs[j64][4 + p_g], ef_pol);
            const float d0_f = marlin_half_at(dp0 >> (sub_g * 16));
            const float d1_f = marlin_half_at(dp1 >> (sub_g * 16));
            const float2 am0 = *reinterpret_cast<const float2*>(u.pipe.am + cur_slot * META_STAGE + (2 * t + 0) * 8);
            const float2 am1 = *reinterpret_cast<const float2*>(u.pipe.am + cur_slot * META_STAGE + (2 * t + 1) * 8);

            auto run_h = [&](auto h_tag) {
                constexpr int H = decltype(h_tag)::value;
                uint32_t a[4];
                marlin_iq4xs_unpack_b(H == 0 ? w_cur.x : w_cur.z, a[0], a[2]);
                marlin_iq4xs_unpack_b(H == 0 ? w_cur.y : w_cur.w, a[1], a[3]);
                const uint32_t b0 = marlin_lds_u32(stage_a + marlin_smem_swizzle_off(g, 2 * H + 0) + static_cast<uint32_t>(4 * t));
                const uint32_t b1 = marlin_lds_u32(stage_a + marlin_smem_swizzle_off(g, 2 * H + 1) + static_cast<uint32_t>(4 * t));
                int d[4];
                marlin_mma32_s8_s8(d, a, b0, b1);
                const float dx0 = (H == 0) ? am0.x : am0.y;
                const float dx1 = (H == 0) ? am1.x : am1.y;
                const int sh = (H * 2 + sub_g) * 8;
                const float s0 = d0_f * static_cast<float>(static_cast<int8_t>((ls0 >> sh) & 0xFFu));
                const float s1 = d1_f * static_cast<float>(static_cast<int8_t>((ls1 >> sh) & 0xFFu));
                acc[0] = fmaf(s0 * dx0, marlin_dotf(d[0]), acc[0]);
                acc[1] = fmaf(s0 * dx1, marlin_dotf(d[1]), acc[1]);
                acc[2] = fmaf(s1 * dx0, marlin_dotf(d[2]), acc[2]);
                acc[3] = fmaf(s1 * dx1, marlin_dotf(d[3]), acc[3]);
            };
            run_h(std::integral_constant<int, 0>{});
            run_h(std::integral_constant<int, 1>{});
        }

        w_cur = w_nxt;
        if (++cur_slot == AST) cur_slot = 0;
    }

    marlin_cp_wait<0>();
    __syncthreads();

    const int m_rem = min(BN_T, M - m0);
    const int t0 = 2 * t;
    const int t1 = t0 + 1;
    const int wn0 = warp * 16;
    if (t0 < m_rem) {
        u.s_out[t0][wn0 + g]     = acc[0];
        u.s_out[t0][wn0 + 8 + g] = acc[2];
    }
    if (t1 < m_rem) {
        u.s_out[t1][wn0 + g]     = acc[1];
        u.s_out[t1][wn0 + 8 + g] = acc[3];
    }
    __syncthreads();

    if ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u) {
        if (tid < m_rem * 16) {
            const int r = tid >> 4;
            const int c = (tid & 15) << 2;
            *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m0 + r) * N + n0 + c) =
                *reinterpret_cast<const float4*>(&u.s_out[r][c]);
        }
    } else {
        for (int idx = tid; idx < m_rem * 32; idx += 128) {
            const int r = idx >> 5;
            const int c = (idx & 31) << 1;
            *reinterpret_cast<float2*>(out_f32 + static_cast<size_t>(m0 + r) * N + n0 + c) =
                *reinterpret_cast<const float2*>(&u.s_out[r][c]);
        }
    }
#else
    (void) act_u8; (void) w_tiles; (void) out_f32; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// 3c. M=1 Coalesced uint4 L2::evict_first Split-K GEMV (N_TILE=16/CTA, 4 warps = 128T striding
//     K=64 steps by 4 -> 128 CTAs at N=2048 = 100% SM saturation, 0 global atomics, 256 B SMEM
//     final 4-warp FP32 reduction, 0 weight SMEM, 0 B ptxas reg-spills) for Q4_K & IQ4_XS.
// =================================================================================================

template <int WT>
__global__ void __launch_bounds__(128, 8)
marlin_gemv_m1_kernel(const uint8_t* __restrict__ act_u8,
                      const typename MarlinTileTypeOf<WT>::type* __restrict__ w_tiles,
                      float* __restrict__ out_f32,
                      int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "M=1 GEMV supports Q4_K & IQ4_XS");
    using TileT = typename MarlinTileTypeOf<WT>::type;

    if (blockIdx.z != 0u) {
        const size_t ez = static_cast<size_t>(blockIdx.z);
        act_u8  += ez * static_cast<size_t>(K >> 6) * static_cast<size_t>(kActBlockBytes);
        w_tiles += ez * static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8);
        out_f32 += ez * static_cast<size_t>(N);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;         // 0..3: K-step stride 4
    const int lane = tid & 31;
    const int g = lane >> 2;           // 0..7 -> neurons g and g+8
    const int t = lane & 3;            // 0..3 -> k-quad 4*t
    const int nt = static_cast<int>(blockIdx.x);
    const int ns = K >> 6;
    const int k_tiles = K >> 8;
    const TileT* const tile_base = w_tiles + static_cast<size_t>(nt) * static_cast<size_t>(k_tiles);
    const uint64_t ef_pol = marlin_l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int p_g = g >> 1;
    const int sub_g = g & 1;

    uint4 w_cur{};
    if (warp < ns) {
        w_cur = marlin_ld_ef_u128(tile_base[warp >> 2].qs[warp & 3][lane], ef_pol);
    }

#pragma unroll 1
    for (int s = warp; s < ns; s += 4) {
        uint4 w_nxt{};
        if (s + 4 < ns) {
            const int sn = s + 4;
            w_nxt = marlin_ld_ef_u128(tile_base[sn >> 2].qs[sn & 3][lane], ef_pol);
        }

        const uint8_t* const ablk = act_u8 + static_cast<size_t>(s) * static_cast<size_t>(kActBlockBytes);
        const uint32_t x0_lo = *reinterpret_cast<const uint32_t*>(ablk + 4 * t);
        const uint32_t x0_hi = *reinterpret_cast<const uint32_t*>(ablk + 16 + 4 * t);
        const uint32_t x1_lo = *reinterpret_cast<const uint32_t*>(ablk + 32 + 4 * t);
        const uint32_t x1_hi = *reinterpret_cast<const uint32_t*>(ablk + 48 + 4 * t);

        int d0_h0, d1_h0, d0_h1, d1_h1;
        if constexpr (WT == kMarlinTypeQ4K) {
            d0_h0 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.x, 0x0F0F0F0Fu), x0_lo, 0);
            d0_h0 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.y, 0x0F0F0F0Fu), x0_hi, d0_h0);
            d1_h0 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.z, 0x0F0F0F0Fu), x0_lo, 0);
            d1_h0 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.w, 0x0F0F0F0Fu), x0_hi, d1_h0);

            d0_h1 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.x, 0xF0F0F0F0u), x1_lo, 0);
            d0_h1 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.y, 0xF0F0F0F0u), x1_hi, d0_h1);
            d1_h1 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.z, 0xF0F0F0F0u), x1_lo, 0);
            d1_h1 = marlin_dp4a_u8_s8(marlin_lop3_and(w_cur.w, 0xF0F0F0F0u), x1_hi, d1_h1);
        } else {
            uint32_t q0, q1;
            marlin_iq4xs_unpack_b(w_cur.x, q0, q1);
            d0_h0 = __dp4a(static_cast<int>(q0), static_cast<int>(x0_lo), 0);
            d0_h0 = __dp4a(static_cast<int>(q1), static_cast<int>(x0_hi), d0_h0);
            marlin_iq4xs_unpack_b(w_cur.y, q0, q1);
            d1_h0 = __dp4a(static_cast<int>(q0), static_cast<int>(x0_lo), 0);
            d1_h0 = __dp4a(static_cast<int>(q1), static_cast<int>(x0_hi), d1_h0);
            marlin_iq4xs_unpack_b(w_cur.z, q0, q1);
            d0_h1 = __dp4a(static_cast<int>(q0), static_cast<int>(x1_lo), 0);
            d0_h1 = __dp4a(static_cast<int>(q1), static_cast<int>(x1_hi), d0_h1);
            marlin_iq4xs_unpack_b(w_cur.w, q0, q1);
            d1_h1 = __dp4a(static_cast<int>(q0), static_cast<int>(x1_lo), 0);
            d1_h1 = __dp4a(static_cast<int>(q1), static_cast<int>(x1_hi), d1_h1);
        }

        d0_h0 += __shfl_xor_sync(0xFFFFFFFFu, d0_h0, 1);
        d0_h0 += __shfl_xor_sync(0xFFFFFFFFu, d0_h0, 2);
        d1_h0 += __shfl_xor_sync(0xFFFFFFFFu, d1_h0, 1);
        d1_h0 += __shfl_xor_sync(0xFFFFFFFFu, d1_h0, 2);
        d0_h1 += __shfl_xor_sync(0xFFFFFFFFu, d0_h1, 1);
        d0_h1 += __shfl_xor_sync(0xFFFFFFFFu, d0_h1, 2);
        d1_h1 += __shfl_xor_sync(0xFFFFFFFFu, d1_h1, 1);
        d1_h1 += __shfl_xor_sync(0xFFFFFFFFu, d1_h1, 2);

        if (t == 0) {
            const int sb = s >> 2;
            const int j64 = s & 3;
            const TileT* const tp = tile_base + sb;
            if constexpr (WT == kMarlinTypeQ4K) {
                const float4 am = *reinterpret_cast<const float4*>(ablk + 64);
                const uint32_t dm0 = marlin_ld_ef_u32(&tp->dm_pairs[p_g][sub_g], ef_pol);
                const uint32_t dm1 = marlin_ld_ef_u32(&tp->dm_pairs[4 + p_g][sub_g], ef_pol);
                const uint32_t sm0 = marlin_ld_ef_u32(&tp->sm_pairs[j64][p_g][sub_g], ef_pol);
                const uint32_t sm1 = marlin_ld_ef_u32(&tp->sm_pairs[j64][4 + p_g][sub_g], ef_pol);
                const float d0_f = marlin_half_at(dm0), m0_f = -marlin_half_at(dm0 >> 16);
                const float d1_f = marlin_half_at(dm1), m1_f = -marlin_half_at(dm1 >> 16);
                acc0 = fmaf(am.x, fmaf(d0_f * static_cast<float>(sm0 & 0xFFu), static_cast<float>(d0_h0),
                                       (m0_f * static_cast<float>((sm0 >> 8) & 0xFFu)) * am.z), acc0);
                acc0 = fmaf(am.y, fmaf((d0_f * 0.0625f) * static_cast<float>((sm0 >> 16) & 0xFFu), static_cast<float>(d0_h1),
                                       (m0_f * static_cast<float>((sm0 >> 24) & 0xFFu)) * am.w), acc0);
                acc1 = fmaf(am.x, fmaf(d1_f * static_cast<float>(sm1 & 0xFFu), static_cast<float>(d1_h0),
                                       (m1_f * static_cast<float>((sm1 >> 8) & 0xFFu)) * am.z), acc1);
                acc1 = fmaf(am.y, fmaf((d1_f * 0.0625f) * static_cast<float>((sm1 >> 16) & 0xFFu), static_cast<float>(d1_h1),
                                       (m1_f * static_cast<float>((sm1 >> 24) & 0xFFu)) * am.w), acc1);
            } else {
                const float2 am = *reinterpret_cast<const float2*>(ablk + 64);
                const uint32_t dp0 = marlin_ld_ef_u32(&tp->d_pairs[p_g], ef_pol);
                const uint32_t dp1 = marlin_ld_ef_u32(&tp->d_pairs[4 + p_g], ef_pol);
                const uint32_t ls0 = marlin_ld_ef_u32(&tp->ls_pairs[j64][p_g], ef_pol);
                const uint32_t ls1 = marlin_ld_ef_u32(&tp->ls_pairs[j64][4 + p_g], ef_pol);
                const float d0_f = marlin_half_at(dp0 >> (sub_g * 16));
                const float d1_f = marlin_half_at(dp1 >> (sub_g * 16));
                const int sh0 = sub_g * 8;
                const int sh1 = (2 + sub_g) * 8;
                acc0 = fmaf((d0_f * static_cast<float>(static_cast<int8_t>((ls0 >> sh0) & 0xFFu))) * am.x,
                            static_cast<float>(d0_h0), acc0);
                acc0 = fmaf((d0_f * static_cast<float>(static_cast<int8_t>((ls0 >> sh1) & 0xFFu))) * am.y,
                            static_cast<float>(d0_h1), acc0);
                acc1 = fmaf((d1_f * static_cast<float>(static_cast<int8_t>((ls1 >> sh0) & 0xFFu))) * am.x,
                            static_cast<float>(d1_h0), acc1);
                acc1 = fmaf((d1_f * static_cast<float>(static_cast<int8_t>((ls1 >> sh1) & 0xFFu))) * am.y,
                            static_cast<float>(d1_h1), acc1);
            }
        }
        w_cur = w_nxt;
    }

    __shared__ float s_red[4][16];  // 256 B final 4-warp FP32 reduction (0 atomics)
    if (t == 0) {
        s_red[warp][g]     = acc0;
        s_red[warp][g + 8] = acc1;
    }
    __syncthreads();
    if (tid < 16) {
        const int col = nt * 16 + tid;
        if (col < N) {
            out_f32[col] = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        }
    }
#else
    (void) act_u8; (void) w_tiles; (void) out_f32; (void) N; (void) K;
#endif
}

bool marlin_sm80_ok(cudaStream_t s = nullptr) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::mutex mu;
    static std::atomic<int> cap[64]{};
    int v = cap[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(mu);
        v = cap[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            // Never call cudaFuncSetAttribute during active CUDA Graph capture (fail closed without caching).
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                return false;
            }
            int maj = 0;
            cudaFuncAttributes fa{};
            const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            maj >= 8 &&
                            cudaFuncGetAttributes(&fa, marlin_tc_gemm_prefill_kernel<kMarlinTypeQ4K>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
            if (ok) {
                (void) cudaFuncSetAttribute(marlin_tc_gemm_prefill_kernel<kMarlinTypeQ4K>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(marlin_tc_gemm_prefill_kernel<kMarlinTypeIQ4XS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(marlin_tc_gemm_prefill_kernel<kMarlinTypeIQ3S>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(marlin_tc_gemm_prefill_bm64_kernel<kMarlinTypeQ4K>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(marlin_tc_gemm_prefill_bm64_kernel<kMarlinTypeIQ4XS>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            } else {
                (void) cudaGetLastError();
            }
            v = ok ? 1 : -1;
            cap[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0;
}

inline bool marlin_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool marlin_aligned8(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

}  // namespace

bool marlin_repack_gpu_agx(int quant_type, const void* d_src_raw, void* d_dst_tiles,
                           int64_t n_rows, int64_t n_cols, void* stream,
                           bool force_enable) noexcept {
    if (!force_enable && !env().marlin_repack) return false;
    if (!marlin_v2_type_supported(quant_type) || !d_src_raw || !d_dst_tiles) return false;
    if (!marlin_aligned16(d_dst_tiles)) return false;
    if (marlin_v2_payload_bytes(quant_type, n_rows, n_cols) == 0u) return false;
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const int64_t total_warps = n_tiles * k_tiles;
    const unsigned grid = static_cast<unsigned>((total_warps + 7) / 8);  // 8 warps / CTA
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (quant_type == kMarlinTypeQ4K) {
        marlin_repack_q4k_kernel<<<grid, 256u, 0, s>>>(
            static_cast<const uint8_t*>(d_src_raw), static_cast<MarlinTileQ4K*>(d_dst_tiles), n_tiles, k_tiles);
    } else if (quant_type == kMarlinTypeIQ4XS) {
        marlin_repack_iq4xs_kernel<<<grid, 256u, 0, s>>>(
            static_cast<const uint8_t*>(d_src_raw), static_cast<MarlinTileIQ4XS*>(d_dst_tiles), n_tiles, k_tiles);
    } else if (quant_type == kMarlinTypeIQ3S) {
        marlin_repack_iq3s_kernel<<<grid, 256u, 0, s>>>(
            static_cast<const uint8_t*>(d_src_raw), static_cast<MarlinTileIQ3S*>(d_dst_tiles), n_tiles, k_tiles);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_marlin_tc_gemm_prefill_batched_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                            float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                            int64_t n_experts, void* stream, bool force_enable) noexcept {
    if (!force_enable && !env().marlin_repack) return false;
    if (!marlin_v2_type_supported(quant_type) || !d_act_q8_1 || !d_marlin_tiles || !d_out_f32) return false;
    if (!marlin_aligned16(d_act_q8_1) || !marlin_aligned16(d_marlin_tiles) || !marlin_aligned8(d_out_f32)) return false;
    if (M <= 0 || N <= 0 || K <= 0 || n_experts <= 0 || n_experts > 65535 || (N % 128) != 0 || (K % 256) != 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!marlin_sm80_ok(s)) return false;

    const unsigned gz = static_cast<unsigned>(n_experts);
    if (M <= 64 && quant_type != kMarlinTypeIQ3S) {
        const dim3 grid(static_cast<unsigned>(N / 128), static_cast<unsigned>((M + 63) / 64), gz);
        if (quant_type == kMarlinTypeQ4K) {
            constexpr size_t smem = 3u * 64u * 64u + 3u * 64u * 16u + 1024u;  // 16,384 B (4 CTAs/SM)
            marlin_tc_gemm_prefill_bm64_kernel<kMarlinTypeQ4K><<<grid, 128u, smem, s>>>(
                static_cast<const uint8_t*>(d_act_q8_1),
                static_cast<const MarlinTileQ4K*>(d_marlin_tiles),
                d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        } else {
            constexpr size_t smem = 3u * 64u * 64u + 3u * 64u * 8u;           // 13,824 B (4 CTAs/SM)
            marlin_tc_gemm_prefill_bm64_kernel<kMarlinTypeIQ4XS><<<grid, 128u, smem, s>>>(
                static_cast<const uint8_t*>(d_act_q8_1),
                static_cast<const MarlinTileIQ4XS*>(d_marlin_tiles),
                d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid(static_cast<unsigned>(N / 128), static_cast<unsigned>((M + 127) / 128), gz);
    if (quant_type == kMarlinTypeQ4K) {
        constexpr size_t smem = 3u * 128u * 64u + 3u * 128u * 16u + 2048u;  // 32,768 B (2 CTAs/SM, 0 B ptxas reg-spills)
        marlin_tc_gemm_prefill_kernel<kMarlinTypeQ4K><<<grid, 256u, smem, s>>>(
            static_cast<const uint8_t*>(d_act_q8_1),
            static_cast<const MarlinTileQ4K*>(d_marlin_tiles),
            d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    } else if (quant_type == kMarlinTypeIQ4XS) {
        constexpr size_t smem = 3u * 128u * 64u + 3u * 128u * 8u;   // 27,648 B
        marlin_tc_gemm_prefill_kernel<kMarlinTypeIQ4XS><<<grid, 256u, smem, s>>>(
            static_cast<const uint8_t*>(d_act_q8_1),
            static_cast<const MarlinTileIQ4XS*>(d_marlin_tiles),
            d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    } else if (quant_type == kMarlinTypeIQ3S) {
        constexpr size_t smem = 3u * 128u * 64u + 3u * 128u * 8u + 2048u;  // 29,696 B
        marlin_tc_gemm_prefill_kernel<kMarlinTypeIQ3S><<<grid, 256u, smem, s>>>(
            static_cast<const uint8_t*>(d_act_q8_1),
            static_cast<const MarlinTileIQ3S*>(d_marlin_tiles),
            d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_marlin_tc_gemm_prefill_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                    float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                    void* stream, bool force_enable) noexcept {
    return try_marlin_tc_gemm_prefill_batched_agx(quant_type, d_act_q8_1, d_marlin_tiles, d_out_f32,
                                                  M, N, K, 1, stream, force_enable);
}

bool try_marlin_tc_gemm_decode_batched_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                           float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                           int64_t n_experts, void* stream, bool force_enable) noexcept {
    if (!force_enable && !env().marlin_repack) return false;
    if ((quant_type != kMarlinTypeQ4K && quant_type != kMarlinTypeIQ4XS) ||
        !d_act_q8_1 || !d_marlin_tiles || !d_out_f32) return false;
    if (!marlin_aligned16(d_act_q8_1) || !marlin_aligned16(d_marlin_tiles) || !marlin_aligned8(d_out_f32)) return false;
    if (M <= 0 || N <= 0 || K <= 0 || n_experts <= 0 || n_experts > 65535 || (K % 256) != 0) return false;
    if (M == 1) {
        if ((N % 16) != 0) return false;
    } else {
        if ((N % 64) != 0) return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!marlin_sm80_ok(s)) return false;

    const unsigned gz = static_cast<unsigned>(n_experts);
    if (M == 1) {
        const dim3 grid(static_cast<unsigned>(N / 16), 1u, gz);
        if (quant_type == kMarlinTypeQ4K) {
            marlin_gemv_m1_kernel<kMarlinTypeQ4K><<<grid, 128u, 0, s>>>(
                static_cast<const uint8_t*>(d_act_q8_1),
                static_cast<const MarlinTileQ4K*>(d_marlin_tiles),
                d_out_f32, static_cast<int>(N), static_cast<int>(K));
        } else {
            marlin_gemv_m1_kernel<kMarlinTypeIQ4XS><<<grid, 128u, 0, s>>>(
                static_cast<const uint8_t*>(d_act_q8_1),
                static_cast<const MarlinTileIQ4XS*>(d_marlin_tiles),
                d_out_f32, static_cast<int>(N), static_cast<int>(K));
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (M <= 8) {
        const dim3 grid(static_cast<unsigned>(N / 64), 1u, gz);
        if (quant_type == kMarlinTypeQ4K) {
            marlin_tc_gemm_decode_swapab_kernel<kMarlinTypeQ4K><<<grid, 128u, 0, s>>>(
                static_cast<const uint8_t*>(d_act_q8_1),
                static_cast<const MarlinTileQ4K*>(d_marlin_tiles),
                d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        } else {
            marlin_tc_gemm_decode_swapab_kernel<kMarlinTypeIQ4XS><<<grid, 128u, 0, s>>>(
                static_cast<const uint8_t*>(d_act_q8_1),
                static_cast<const MarlinTileIQ4XS*>(d_marlin_tiles),
                d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid(static_cast<unsigned>(N / 64), static_cast<unsigned>((M + 15) / 16), gz);
    if (quant_type == kMarlinTypeQ4K) {
        marlin_tc_gemm_decode_kernel<kMarlinTypeQ4K><<<grid, 128u, 0, s>>>(
            static_cast<const uint8_t*>(d_act_q8_1),
            static_cast<const MarlinTileQ4K*>(d_marlin_tiles),
            d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    } else {
        marlin_tc_gemm_decode_kernel<kMarlinTypeIQ4XS><<<grid, 128u, 0, s>>>(
            static_cast<const uint8_t*>(d_act_q8_1),
            static_cast<const MarlinTileIQ4XS*>(d_marlin_tiles),
            d_out_f32, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_marlin_tc_gemm_decode_agx(int quant_type, const void* d_act_q8_1, const void* d_marlin_tiles,
                                   float* d_out_f32, int64_t M, int64_t N, int64_t K,
                                   void* stream, bool force_enable) noexcept {
    return try_marlin_tc_gemm_decode_batched_agx(quant_type, d_act_q8_1, d_marlin_tiles, d_out_f32,
                                                 M, N, K, 1, stream, force_enable);
}

}  // namespace strata::agx::cuda
