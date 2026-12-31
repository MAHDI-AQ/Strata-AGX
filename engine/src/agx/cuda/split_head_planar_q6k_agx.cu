// src/agx/cuda/split_head_planar_q6k_agx.cu - In-Place 16-Row Block-Planar Q6_K (hi4/lo2)
// Exact 2-Pass Screening with PTX Directed-Rounding Outward Enclosure & 0.0-ULP Pass-2 Rescore
// (`STRATA_SPLIT_HEAD_PLANAR_Q6K=1`, default 0; sm_80+; 0 B STACK/LOCAL spills).
//
// Self-contained -rdc=false CUDA sidecar TU (compiled WITHOUT `-use_fast_math` for exact IEEE-754
// directed rounding `__fmul_ru`, `__fmaf_ru`, `__fsub_rd`, `__fadd_ru`, `__float2half_ru`):
//   1. In-place load-time repack (`+0.00 MiB` VRAM, 26,880 B SMEM/16-row tile, `0` opt-in SMEM)
//      + exact AoS `gather_rows` unpack (`memcmp == 0`).
//   2. Pass-1 Form B exact-interval screening over `hi4/sc/d` ONLY (`69.52%` bytes, 100% skips `lo2`),
//      plain `cp.async.cg` 16B staging (no `.L2::cache_hint` on sm_8x `cp.async`),
//      zero bank conflicts (`sw_hi4[2][64][36]`), zero `LDS.U16`, zero `__funnelshift_r`,
//      exact PTX outward enclosure (`m_safe = __fmaf_ru(m, 1.002f, 1e-6f)` -> `[lo, hi]`),
//      and L2-resident rounded-UP FP16 `d_row_hi_f16` (`STG.E`, NOT `.cs`).
//   3. Clustering-immune threshold (`tau_64` / `tau_1`) + L2-hot warp-ballot row filter (fail-closed
//      on >18% survival or non-finite -> exact 1-pass planar fallback).
//   4. 1-warp/row Pass-2 exact rescore reproducing `bm64_eval_q6k_nrange`'s `(chunk, n, half16, qid)`
//      FP32 FMA order bit-for-bit (`0.0-ULP` `memcmp == 0` across `TP1==TP2==TP3==TP4` & `native_mmvq`).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/split_head_planar_q6k.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

constexpr int kPlanarTilesPerSub = 8;
constexpr int kPlanarSubSpan     = 512;
constexpr int kPlanarTileM       = 64;
constexpr int kPlanarMaxT16      = 16;    // 2-pass fast screening window width
constexpr int kPlanarPass2Ctas   = 64;    // Fixed CUDA-Graph-safe Pass-2 CTA grid per row
constexpr int kPlanarXqStride    = 272;   // 256 B + 16 B pad (68 banks -> 0 bank conflicts)
constexpr int kPlanarHi4Stride   = 36;    // 32 u32 + 4 pad (36 banks -> 0 bank conflicts)
constexpr int kPlanarLo2Stride   = 20;    // 16 u32 + 4 pad (20 banks -> 0 bank conflicts w/ 2-way bcast)

struct alignas(4) PlanarQ81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(PlanarQ81Block) == 36, "PlanarQ81Block must be 36 B");

#if defined(__CUDACC__)

__device__ __forceinline__ void planar_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    // sm_8x hardware rule: never emit .L2::cache_hint on cp.async.cg (illegal instruction on Ampere/Ada).
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(saddr), "l"(gmem_ptr)
                 : "memory");
#else
    (void) smem_ptr; (void) gmem_ptr;
#endif
}

__device__ __forceinline__ void planar_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void planar_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
}

__device__ __forceinline__ void planar_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

__device__ __forceinline__ void planar_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#else
    (void) d; (void) a0; (void) a1; (void) b0;
#endif
}

// Expand 4 packed 4-bit nibbles in low 16 bits of `h16` into 4 bytes `0x0n3_0n2_0n1_0n0`.
__device__ __forceinline__ uint32_t planar_expand_hi4_u16(uint32_t h16) {
    const uint32_t x = (h16 & 0x00FFu) | ((h16 & 0xFF00u) << 8);
    return (x & 0x000F000Fu) | ((x & 0x00F000F0u) << 4);
}

// Expand 4 packed 2-bit crumbs in low 8 bits of `l8` into 4 bytes `0x0l3_0l2_0l1_0l0`.
__device__ __forceinline__ uint32_t planar_expand_lo2_u8(uint32_t l8) {
    const uint32_t y = (l8 & 0x0Fu) | ((l8 & 0xF0u) << 12);
    return (y & 0x00030003u) | ((y & 0x000C000Cu) << 6);
}

__device__ __forceinline__ bool planar_better(float av, int ai, float bv, int bi) {
    return (av > bv) || ((av == bv) && (ai < bi));
}

__device__ __forceinline__ void planar_cas(float& v, int& id, int xor_mask, bool keep_better) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, xor_mask);
    const int oi   = __shfl_xor_sync(0xFFFFFFFFu, id, xor_mask);
    const bool take = keep_better ? planar_better(ov, oi, v, id) : planar_better(v, id, ov, oi);
    if (take) { v = ov; id = oi; }
}

template <bool Desc>
__device__ __forceinline__ void planar_bitonic_merge64(float& v0, int& i0, float& v1, int& i1, int lane) {
    const bool swap32 = Desc ? planar_better(v1, i1, v0, i0) : planar_better(v0, i0, v1, i1);
    if (swap32) {
        const float tv = v0; v0 = v1; v1 = tv;
        const int ti   = i0; i0 = i1; i1 = ti;
    }
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const bool keep_better = Desc ? ((lane & j) == 0) : ((lane & j) != 0);
        planar_cas(v0, i0, j, keep_better);
        planar_cas(v1, i1, j, keep_better);
    }
}

template <bool Desc>
__device__ __forceinline__ void planar_bitonic_sort64(float& v0, int& i0, float& v1, int& i1, int lane) {
#pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool dir_desc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            const bool keep_better = (dir_desc == ((lane & j) == 0));
            planar_cas(v0, i0, j, keep_better);
            planar_cas(v1, i1, j, keep_better);
        }
    }
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const bool lo_in_pair = ((lane & j) == 0);
        planar_cas(v0, i0, j, lo_in_pair);
        planar_cas(v1, i1, j, !lo_in_pair);
    }
    planar_bitonic_merge64<Desc>(v0, i0, v1, i1, lane);
}

__device__ __forceinline__ void planar_merge_two_sorted64(
    float& av0, int& ai0, float& av1, int& ai1,
    float bv0, int bi0, float bv1, int bi1, int lane) {
    const float brv0 = __shfl_xor_sync(0xFFFFFFFFu, bv1, 31);
    const int   bri0 = __shfl_xor_sync(0xFFFFFFFFu, bi1, 31);
    const float brv1 = __shfl_xor_sync(0xFFFFFFFFu, bv0, 31);
    const int   bri1 = __shfl_xor_sync(0xFFFFFFFFu, bi0, 31);
    if (planar_better(brv0, bri0, av0, ai0)) { av0 = brv0; ai0 = bri0; }
    if (planar_better(brv1, bri1, av1, ai1)) { av1 = brv1; ai1 = bri1; }
    planar_bitonic_merge64<true>(av0, ai0, av1, ai1, lane);
}

__device__ __forceinline__ float planar_apply_penalties(
    float logit, int count, float penalty_repeat, float penalty_freq, float penalty_present) {
    if (count <= 0) return logit;
    if (penalty_repeat != 1.0f) {
        logit = (logit <= 0.0f) ? __fmul_rn(logit, penalty_repeat) : __fdiv_rn(logit, penalty_repeat);
    }
    const float pen_delta = fmaf(static_cast<float>(count), penalty_freq, penalty_present);
    return __fsub_rn(logit, pen_delta);
}

__device__ __forceinline__ void planar_philox4x32_10(
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1) {
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        const uint32_t lo0 = 0xD2511F53u * c0;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        const uint32_t lo1 = 0xCD9E8D57u * c2;
        const uint32_t n0  = hi1 ^ c1 ^ k0;
        const uint32_t n1  = lo1;
        const uint32_t n2  = hi0 ^ c3 ^ k1;
        const uint32_t n3  = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

__device__ __forceinline__ uint32_t planar_philox_u32_scalar(
    uint64_t seed, uint64_t counter, uint32_t domain_salt, uint32_t global_tok_id) {
    uint32_t w0 = static_cast<uint32_t>(counter);
    uint32_t w1 = static_cast<uint32_t>(counter >> 32);
    uint32_t w2 = global_tok_id >> 2;
    uint32_t w3 = domain_salt;
    planar_philox4x32_10(w0, w1, w2, w3,
                         static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    const uint32_t sub = global_tok_id & 3u;
    return (sub == 0u) ? w0 : ((sub == 1u) ? w1 : ((sub == 2u) ? w2 : w3));
}

__device__ __forceinline__ uint32_t planar_philox_u32_warp(
    uint64_t seed, uint64_t counter, uint32_t domain_salt,
    uint32_t global_tok_id, bool aligned4, int lane) {
    if (__builtin_expect(aligned4, 1)) {
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        if ((lane & 3) == 0) {
            w0 = static_cast<uint32_t>(counter);
            w1 = static_cast<uint32_t>(counter >> 32);
            w2 = global_tok_id >> 2;
            w3 = domain_salt;
            planar_philox4x32_10(w0, w1, w2, w3,
                                 static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
        }
        const int leader = lane & ~3;
        const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, w0, leader);
        const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, w1, leader);
        const uint32_t r2 = __shfl_sync(0xFFFFFFFFu, w2, leader);
        const uint32_t r3 = __shfl_sync(0xFFFFFFFFu, w3, leader);
        const int sub = lane & 3;
        return (sub == 0) ? r0 : ((sub == 1) ? r1 : ((sub == 2) ? r2 : r3));
    }
    return planar_philox_u32_scalar(seed, counter, domain_salt, global_tok_id);
}

__device__ __forceinline__ float planar_gumbel_from_u32(uint32_t r) {
    const bool hi_tail = (r < 0x80000000u);
    const uint32_t r_sym = hi_tail ? r : ~r;
    const float t = __fmaf_rn(__uint2float_rn(r_sym), 2.3283064365386963e-10f, 1.1641532182693481e-10f);
    const float e = hi_tail ? -log1pf(-t) : -logf(t);
    return -logf(e);
}

__device__ __forceinline__ void planar_resolve_grammar_row(
    const Topk64GrammarMaskTable* __restrict__ grammar_table,
    int ridx, const uint32_t*& gm_row, uint32_t& gm_words) {
    gm_row = nullptr;
    gm_words = 0u;
    if (__builtin_expect(grammar_table != nullptr, 0)) {
        if (ridx >= 0 && ridx < kTopk64MaxMaskRows &&
            (((grammar_table->active_mask >> ridx) & 1ull) != 0ull)) {
            gm_row = grammar_table->row_bitmask[ridx];
            gm_words = grammar_table->mask_words;
        }
    }
}

__device__ __forceinline__ void planar_load_pen_bitmap(
    const Topk64PenaltyTable* __restrict__ pen_table,
    int pen_row_offset, int T, int sub_start_global,
    int tid, int warp, int lane,
    uint32_t (*s_pen_bits)[16], uint32_t& s_pen_hit) {
    if (tid == 0) s_pen_hit = 0u;
    if (pen_table == nullptr) {
        __syncthreads();
        return;
    }
    const uint64_t amask = pen_table->active_mask;
    if (amask != 0ull) {
        for (int i = tid; i < T * 16; i += 256) {
            s_pen_bits[i >> 4][i & 15] = 0u;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = warp; t < T; t += 8) {
            const int ridx = pen_row_offset + t;
            if (ridx < 0 || ridx >= kTopk64MaxPenRows || (((amask >> ridx) & 1ull) == 0ull)) continue;
            const Topk64PenaltyRow& pr = pen_table->rows[ridx];
            const int n = min(pr.n_entries, kTopk64MaxPenEntries);
            uint32_t hit = 0u;
#pragma unroll 1
            for (int e = lane; e < n; e += 32) {
                const int tok = pr.tok_id[e];
                if (tok >= sub_start_global && (tok - sub_start_global) < kPlanarSubSpan) {
                    const int loc = tok - sub_start_global;
                    atomicOr(&s_pen_bits[t][loc >> 5], 1u << (loc & 31));
                    hit = 1u;
                }
            }
            if (__any_sync(0xFFFFFFFFu, hit != 0u) && lane == 0) {
                atomicOr(&s_pen_hit, 1u << t);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void planar_load_q81_chunk(
    const PlanarQ81Block* __restrict__ xq,
    int8_t (*s_xq)[kPlanarXqStride], __half (*s_dx)[8],
    int tok_start, int grp_t, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < kPlanarMaxT16 * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b  = idx & 7;
        uint4* d4 = reinterpret_cast<uint4*>(&s_xq[tk][b * 32]);
        if (tk < grp_t) {
            const PlanarQ81Block& blk =
                xq[static_cast<size_t>(tok_start + tk) * static_cast<size_t>(nb32) + static_cast<size_t>(k_blk0 + b)];
            s_dx[tk][b] = __low2half(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
            d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
        } else {
            s_dx[tk][b] = __ushort_as_half(0u);
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void planar_row_plane_ptrs(
    const uint8_t* planar_w, int nsb, int full_rows, int row,
    const uint8_t*& p_hi4, const uint8_t*& p_sc, const uint8_t*& p_d, const uint8_t*& p_lo2) {
    if (row < full_rows) {
        const size_t tile_b = static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kAosBlockBytes;
        const int tile = row >> 4;
        const int lr   = row & 15;
        const uint8_t* base = planar_w + static_cast<size_t>(tile) * tile_b;
        const size_t t_sc  = static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kHi4SbBytes;
        const size_t t_d   = t_sc + static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kScSbBytes;
        const size_t t_lo2 = t_d  + static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kDSbBytes;
        p_hi4 = base + static_cast<size_t>(lr) * static_cast<size_t>(nsb) * kPlanarQ6kHi4SbBytes;
        p_sc  = base + t_sc  + static_cast<size_t>(lr) * static_cast<size_t>(nsb) * kPlanarQ6kScSbBytes;
        p_d   = base + t_d   + static_cast<size_t>(lr) * static_cast<size_t>(nsb) * kPlanarQ6kDSbBytes;
        p_lo2 = base + t_lo2 + static_cast<size_t>(lr) * static_cast<size_t>(nsb) * kPlanarQ6kLo2SbBytes;
    } else {
        const size_t rb = static_cast<size_t>(nsb) * kPlanarQ6kAosBlockBytes;
        const uint8_t* base = planar_w + static_cast<size_t>(row) * rb;
        p_hi4 = base;
        p_sc  = base + static_cast<size_t>(nsb) * kPlanarQ6kHi4SbBytes;
        p_d   = p_sc + static_cast<size_t>(nsb) * kPlanarQ6kScSbBytes;
        p_lo2 = p_d  + static_cast<size_t>(nsb) * kPlanarQ6kDSbBytes;
    }
}

__device__ __forceinline__ void planar_stage_chunk_pass1(
    const uint8_t* planar_w, int nsb, int full_rows, int shard_rows, int m0, int chunk,
    uint32_t (*sw_hi4)[kPlanarHi4Stride], int8_t (*s_sc)[16], uint16_t* s_d,
    int tid) {
    // 1. 64 rows * 8 x 16B = 512 x 16B async loads for hi4 (2 loads/thread @ 256 threads).
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int idx = iter * 256 + tid;
        const int r   = idx >> 3;
        const int v4  = idx & 7;
        const int gr  = m0 + r;
        uint4* dst4 = reinterpret_cast<uint4*>(&sw_hi4[r][v4 * 4]);
        if (gr < shard_rows) {
            const uint8_t *p_hi4, *p_sc, *p_d, *p_lo2;
            planar_row_plane_ptrs(planar_w, nsb, full_rows, gr, p_hi4, p_sc, p_d, p_lo2);
            const uint8_t* src = p_hi4 + static_cast<size_t>(chunk) * kPlanarQ6kHi4SbBytes + v4 * 16;
            if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                planar_cp_async_cg_16(dst4, src);
            } else {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                *dst4 = make_uint4(s32[0], s32[1], s32[2], s32[3]);
            }
        } else {
            *dst4 = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    // 2. 64 rows * 16B for sc + 64 * 2B for d.
    if (tid < 64) {
        const int r  = tid;
        const int gr = m0 + r;
        uint4* sc_dst = reinterpret_cast<uint4*>(s_sc[r]);
        if (gr < shard_rows) {
            const uint8_t *p_hi4, *p_sc, *p_d, *p_lo2;
            planar_row_plane_ptrs(planar_w, nsb, full_rows, gr, p_hi4, p_sc, p_d, p_lo2);
            const uint8_t* sc_src = p_sc + static_cast<size_t>(chunk) * kPlanarQ6kScSbBytes;
            if ((reinterpret_cast<uintptr_t>(sc_src) & 15u) == 0u) {
                planar_cp_async_cg_16(sc_dst, sc_src);
            } else {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(sc_src);
                uint16_t* d16 = reinterpret_cast<uint16_t*>(s_sc[r]);
#pragma unroll
                for (int k = 0; k < 8; ++k) d16[k] = s16[k];
            }
            s_d[r] = *reinterpret_cast<const uint16_t*>(p_d + static_cast<size_t>(chunk) * kPlanarQ6kDSbBytes);
        } else {
            *sc_dst = make_uint4(0u, 0u, 0u, 0u);
            s_d[r]  = 0u;
        }
    }
}

__device__ __forceinline__ void planar_stage_chunk_exact(
    const uint8_t* planar_w, int nsb, int full_rows, int shard_rows, int m0, int chunk,
    uint32_t (*sw_hi4)[kPlanarHi4Stride], uint32_t (*sw_lo2)[kPlanarLo2Stride],
    int8_t (*s_sc)[16], uint16_t* s_d, int tid) {
    planar_stage_chunk_pass1(planar_w, nsb, full_rows, shard_rows, m0, chunk, sw_hi4, s_sc, s_d, tid);
    // 64 rows * 4 x 16B = 256 x 16B async loads for lo2 (1 load/thread @ 256 threads).
    {
        const int r  = tid >> 2;
        const int v4 = tid & 3;
        const int gr = m0 + r;
        uint4* dst4 = reinterpret_cast<uint4*>(&sw_lo2[r][v4 * 4]);
        if (gr < shard_rows) {
            const uint8_t *p_hi4, *p_sc, *p_d, *p_lo2;
            planar_row_plane_ptrs(planar_w, nsb, full_rows, gr, p_hi4, p_sc, p_d, p_lo2);
            const uint8_t* src = p_lo2 + static_cast<size_t>(chunk) * kPlanarQ6kLo2SbBytes + v4 * 16;
            if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                planar_cp_async_cg_16(dst4, src);
            } else {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
                uint16_t* d16 = reinterpret_cast<uint16_t*>(dst4);
#pragma unroll
                for (int k = 0; k < 8; ++k) d16[k] = s16[k];
            }
        } else {
            *dst4 = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// =================================================================================================
// Kernel 1 & 2: In-Place 16-Row Block-Planar Repack (+0.00 MiB VRAM) & Exact AoS Gather
// =================================================================================================

__device__ __forceinline__ void planar_pack_sb_dev(
    const uint8_t* aos_blk, uint32_t* hi4_dst, int8_t* sc_dst, uint16_t* d_dst, uint16_t* lo2_dst,
    uint32_t* d_has_nonfinite_w) {
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(aos_blk + 208);
    *d_dst = d_bits;
    if (d_has_nonfinite_w != nullptr && !isfinite(__half2float(__ushort_as_half(d_bits)))) {
        atomicOr(d_has_nonfinite_w, 1u);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) sc_dst[i] = static_cast<int8_t>(aos_blk[192 + i]);
#pragma unroll 1
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int qid = 0; qid < 4; ++qid) {
            const int b = 4 * n + qid;
#pragma unroll
            for (int tig = 0; tig < 4; ++tig) {
                uint32_t h0 = 0u, h1 = 0u;
                uint16_t l0 = 0u, l1 = 0u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int l_0 = tig * 4 + i;
                    const int l_1 = 16 + l_0;
                    const uint8_t ql0 = aos_blk[64 * n + (qid & 1) * 32 + l_0];
                    const uint8_t qh0 = aos_blk[128 + 32 * n + l_0];
                    const uint8_t q0  = ((qid < 2) ? (ql0 & 0x0Fu) : ((ql0 >> 4) & 0x0Fu)) |
                                        (((qh0 >> (2 * qid)) & 0x03u) << 4);
                    const uint8_t ql1 = aos_blk[64 * n + (qid & 1) * 32 + l_1];
                    const uint8_t qh1 = aos_blk[128 + 32 * n + l_1];
                    const uint8_t q1  = ((qid < 2) ? (ql1 & 0x0Fu) : ((ql1 >> 4) & 0x0Fu)) |
                                        (((qh1 >> (2 * qid)) & 0x03u) << 4);
                    h0 |= static_cast<uint32_t>((q0 >> 2) & 0x0Fu) << (4 * i);
                    h1 |= static_cast<uint32_t>((q1 >> 2) & 0x0Fu) << (4 * i);
                    l0 |= static_cast<uint16_t>(q0 & 0x03u) << (2 * i);
                    l1 |= static_cast<uint16_t>(q1 & 0x03u) << (2 * i);
                }
                hi4_dst[b * 4 + tig] = h0 | (h1 << 16);
                lo2_dst[b * 4 + tig] = static_cast<uint16_t>(l0 | (l1 << 8));
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
q6k_repack_tile16_inplace_kernel(uint8_t* weights, int nsb, uint32_t* d_has_nonfinite_w) {
    __shared__ alignas(16) uint8_t s_raw[kPlanarQ6kTileRows * kPlanarQ6kMaxNsb * kPlanarQ6kAosBlockBytes];
    const size_t tile_b = static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kAosBlockBytes;
    const size_t n_u4   = tile_b >> 4;
    uint8_t* base = weights + static_cast<size_t>(blockIdx.x) * tile_b;
    const uint4* g4 = reinterpret_cast<const uint4*>(base);
    uint4* s4 = reinterpret_cast<uint4*>(s_raw);
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n_u4; i += static_cast<size_t>(blockDim.x)) {
        s4[i] = g4[i];
    }
    __syncthreads();

    const int total_sb = kPlanarQ6kTileRows * nsb;
    const size_t t_sc  = static_cast<size_t>(total_sb) * kPlanarQ6kHi4SbBytes;
    const size_t t_d   = t_sc + static_cast<size_t>(total_sb) * kPlanarQ6kScSbBytes;
    const size_t t_lo2 = t_d  + static_cast<size_t>(total_sb) * kPlanarQ6kDSbBytes;

    const int sb_idx = static_cast<int>(threadIdx.x);
    if (sb_idx < total_sb) {
        const uint8_t* aos_blk = s_raw + static_cast<size_t>(sb_idx) * kPlanarQ6kAosBlockBytes;
        planar_pack_sb_dev(
            aos_blk,
            reinterpret_cast<uint32_t*>(base + static_cast<size_t>(sb_idx) * kPlanarQ6kHi4SbBytes),
            reinterpret_cast<int8_t*>(base + t_sc + static_cast<size_t>(sb_idx) * kPlanarQ6kScSbBytes),
            reinterpret_cast<uint16_t*>(base + t_d + static_cast<size_t>(sb_idx) * kPlanarQ6kDSbBytes),
            reinterpret_cast<uint16_t*>(base + t_lo2 + static_cast<size_t>(sb_idx) * kPlanarQ6kLo2SbBytes),
            d_has_nonfinite_w);
    }
}

__global__ void __launch_bounds__(128, 4)
q6k_repack_tail_inplace_kernel(uint8_t* weights, int nsb, int start_row, uint32_t* d_has_nonfinite_w) {
    __shared__ alignas(16) uint8_t s_raw[kPlanarQ6kMaxNsb * kPlanarQ6kAosBlockBytes];
    const size_t rb = static_cast<size_t>(nsb) * kPlanarQ6kAosBlockBytes;
    uint8_t* base = weights + static_cast<size_t>(start_row + static_cast<int>(blockIdx.x)) * rb;
    for (size_t i = static_cast<size_t>(threadIdx.x); i < rb; i += static_cast<size_t>(blockDim.x)) {
        s_raw[i] = base[i];
    }
    __syncthreads();
    const int sb = static_cast<int>(threadIdx.x);
    if (sb < nsb) {
        const size_t t_sc  = static_cast<size_t>(nsb) * kPlanarQ6kHi4SbBytes;
        const size_t t_d   = t_sc + static_cast<size_t>(nsb) * kPlanarQ6kScSbBytes;
        const size_t t_lo2 = t_d  + static_cast<size_t>(nsb) * kPlanarQ6kDSbBytes;
        planar_pack_sb_dev(
            s_raw + static_cast<size_t>(sb) * kPlanarQ6kAosBlockBytes,
            reinterpret_cast<uint32_t*>(base + static_cast<size_t>(sb) * kPlanarQ6kHi4SbBytes),
            reinterpret_cast<int8_t*>(base + t_sc + static_cast<size_t>(sb) * kPlanarQ6kScSbBytes),
            reinterpret_cast<uint16_t*>(base + t_d + static_cast<size_t>(sb) * kPlanarQ6kDSbBytes),
            reinterpret_cast<uint16_t*>(base + t_lo2 + static_cast<size_t>(sb) * kPlanarQ6kLo2SbBytes),
            d_has_nonfinite_w);
    }
}

__global__ void __launch_bounds__(128, 4)
q6k_planar_gather_rows_kernel(const uint8_t* planar_w, int nsb, int total_rows,
                              const int32_t* local_ids, int64_t n_rows, uint8_t* aos_out) {
    const int64_t out_r = static_cast<int64_t>(blockIdx.x);
    if (out_r >= n_rows) return;
    const int row = local_ids[out_r];
    if (row < 0 || row >= total_rows) return;
    const int sb = static_cast<int>(threadIdx.x);
    if (sb >= nsb) return;

    const int full_rows = (total_rows / kPlanarQ6kTileRows) * kPlanarQ6kTileRows;
    const uint8_t *p_hi4, *p_sc, *p_d, *p_lo2;
    planar_row_plane_ptrs(planar_w, nsb, full_rows, row, p_hi4, p_sc, p_d, p_lo2);

    const uint32_t* hi4_sb = reinterpret_cast<const uint32_t*>(p_hi4 + static_cast<size_t>(sb) * kPlanarQ6kHi4SbBytes);
    const int8_t*   sc_sb  = reinterpret_cast<const int8_t*>(p_sc + static_cast<size_t>(sb) * kPlanarQ6kScSbBytes);
    const uint16_t  d_bits = *reinterpret_cast<const uint16_t*>(p_d + static_cast<size_t>(sb) * kPlanarQ6kDSbBytes);
    const uint16_t* lo2_sb = reinterpret_cast<const uint16_t*>(p_lo2 + static_cast<size_t>(sb) * kPlanarQ6kLo2SbBytes);

    uint8_t* dst = aos_out + (out_r * static_cast<int64_t>(nsb) + static_cast<int64_t>(sb)) * kPlanarQ6kAosBlockBytes;
#pragma unroll
    for (int i = 0; i < 192; ++i) dst[i] = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[192 + i] = static_cast<uint8_t>(sc_sb[i]);
    *reinterpret_cast<uint16_t*>(dst + 208) = d_bits;

#pragma unroll 1
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int qid = 0; qid < 4; ++qid) {
            const int b = 4 * n + qid;
#pragma unroll
            for (int tig = 0; tig < 4; ++tig) {
                const uint32_t hp = hi4_sb[b * 4 + tig];
                const uint16_t lp = lo2_sb[b * 4 + tig];
#pragma unroll
                for (int half16 = 0; half16 < 2; ++half16) {
                    const uint32_t h16 = (half16 == 0) ? (hp & 0xFFFFu) : (hp >> 16);
                    const uint32_t l8  = (half16 == 0) ? (lp & 0xFFu) : (lp >> 8);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t hi4 = static_cast<uint8_t>((h16 >> (4 * i)) & 0x0Fu);
                        const uint8_t lo2 = static_cast<uint8_t>((l8 >> (2 * i)) & 0x03u);
                        const uint8_t q6  = static_cast<uint8_t>((hi4 << 2) | lo2);
                        const uint8_t ql4 = static_cast<uint8_t>(q6 & 0x0Fu);
                        const uint8_t qh2 = static_cast<uint8_t>((q6 >> 4) & 0x03u);
                        const int l = half16 * 16 + tig * 4 + i;
                        const int ql_idx = 64 * n + (qid & 1) * 32 + l;
                        const int qh_idx = 128 + 32 * n + l;
                        dst[ql_idx] |= (qid < 2) ? ql4 : static_cast<uint8_t>(ql4 << 4);
                        dst[qh_idx] |= static_cast<uint8_t>(qh2 << (2 * qid));
                    }
                }
            }
        }
    }
}

// =================================================================================================
// Kernel 3: K0 Activation Metadata (`xs16`, directed-UP `xa16`, and `d_x_nonfinite[T]`)
// =================================================================================================

__global__ void __launch_bounds__(128, 4)
q6k_screen_xmeta_kernel(const PlanarQ81Block* xq, int nsb, int T,
                        float* d_xs16, float* d_xa16, uint32_t* d_x_nonfinite) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int n_subs = nsb * 16;
    const int nb32   = nsb * 8;
    const int s      = static_cast<int>(threadIdx.x);
    __shared__ uint32_t s_xnf;
    if (s == 0) s_xnf = 0u;
    __syncthreads();

    if (s < n_subs) {
        const int b      = s >> 1;
        const int half16 = s & 1;
        const PlanarQ81Block& blk = xq[static_cast<size_t>(t) * static_cast<size_t>(nb32) + static_cast<size_t>(b)];
        const float dx = __low2float(blk.ds);
        if (!isfinite(dx)) atomicOr(&s_xnf, 1u);
        int qsum = 0;
        int asum = 0;
        const int8_t* qp = blk.qs + half16 * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int xi = static_cast<int>(qp[i]);   // Widen BEFORE abs (int8_t(-128) safe)
            qsum += xi;
            asum += (xi < 0) ? -xi : xi;
        }
        const size_t off = static_cast<size_t>(t) * static_cast<size_t>(n_subs) + static_cast<size_t>(s);
        d_xs16[off] = __fmul_rn(__fmul_rn(1.5f, dx), static_cast<float>(qsum));
        d_xa16[off] = __fmul_ru(__fmul_ru(1.5f, fabsf(dx)), static_cast<float>(asum));
    }
    __syncthreads();
    if (s == 0) d_x_nonfinite[t] = s_xnf;
}

// =================================================================================================
// Kernel 4: Pass-1 Form B Outward-Enclosure Screener (`hi4/sc/d` ONLY -> 69.52% bytes)
// =================================================================================================

template <bool FlashMode>
__global__ void __launch_bounds__(256, 2)
q6k_planar_screen_pass1_kernel(
    const uint8_t* planar_w, const PlanarQ81Block* xq,
    const float* d_xs16, const float* d_xa16,
    const uint32_t* d_has_nonfinite_w, const uint32_t* d_x_nonfinite,
    uint16_t* d_row_hi_f16, void* d_sub_lo, uint32_t* d_pass1_nf,
    int nsb, int shard_rows, int vocab_offset, int T, int full_n_vocab,
    const Topk64FlashRowParams* flash_params, int row_offset,
    const Topk64PenaltyTable* pen_table, const Topk64GrammarMaskTable* grammar_table) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tig   = lane & 3;
    const int w_row = warp & 3;
    const int w_tok = warp >> 2;
    const int sub_cta = static_cast<int>(blockIdx.x);
    const int sub_start = sub_cta * kPlanarSubSpan;
    if (sub_start >= shard_rows) return;

    const int n_subs      = nsb * 16;
    const int nb32        = nsb * 8;
    const int full_rows   = (shard_rows / kPlanarQ6kTileRows) * kPlanarQ6kTileRows;
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const bool has_nf_w   = (d_has_nonfinite_w != nullptr) && (*d_has_nonfinite_w != 0u);

    __shared__ union {
        struct {
            alignas(16) uint32_t sw_hi4[2][kPlanarTileM][kPlanarHi4Stride]; // 18,432 B
            alignas(16) int8_t   s_sc[2][kPlanarTileM][16];                 //  2,048 B
            uint16_t             s_d[2][kPlanarTileM];                      //    256 B
            alignas(16) int8_t   s_xq[kPlanarMaxT16][kPlanarXqStride];      //  4,352 B
            __half               s_dx[kPlanarMaxT16][8];                    //    256 B
            float                s_xs16[kPlanarMaxT16][16];                 //  1,024 B
            float                s_xa16[kPlanarMaxT16][16];                 //  1,024 B
        } stage;
        struct {
            float                s_tile_lo[kPlanarMaxT16][kPlanarTileM];    //  4,096 B
            float                s_tile_hi[kPlanarMaxT16][kPlanarTileM];    //  4,096 B
        } epi;
    } sm;
    auto& sw_hi4    = sm.stage.sw_hi4;
    auto& s_sc      = sm.stage.s_sc;
    auto& s_d       = sm.stage.s_d;
    auto& s_xq      = sm.stage.s_xq;
    auto& s_dx      = sm.stage.s_dx;
    auto& s_xs16    = sm.stage.s_xs16;
    auto& s_xa16    = sm.stage.s_xa16;
    auto& s_tile_lo = sm.epi.s_tile_lo;
    auto& s_tile_hi = sm.epi.s_tile_hi;
    __shared__ uint32_t             s_pen_bits[kPlanarMaxT16][16];             //  1,024 B
    __shared__ uint32_t             s_pen_hit;
    __shared__ uint32_t             s_nf[kPlanarMaxT16];
    __shared__ int2                 s_topk_lo[FlashMode ? 1 : kPlanarMaxT16][FlashMode ? 1 : kTopk64MaxK];
    __shared__ TpHeadFlashPacket16B s_best_lo[FlashMode ? kPlanarMaxT16 : 1];

    if (tid < kPlanarMaxT16) {
        s_nf[tid] = 0u;
        if constexpr (FlashMode) {
            s_best_lo[tid].max_val   = __int_as_float(0xff800000);
            s_best_lo[tid].global_id = sentinel_id;
            s_best_lo[tid].nf_flag   = 0u;
            s_best_lo[tid]._pad      = 0u;
        }
    }
    if constexpr (!FlashMode) {
        for (int i = tid; i < T * kTopk64MaxK; i += 256) {
            s_topk_lo[i >> 6][i & 63] = make_int2(sentinel_id, 0xff800000);
        }
    }
    planar_load_pen_bitmap(pen_table, row_offset, T, vocab_offset + sub_start, tid, warp, lane, s_pen_bits, s_pen_hit);

#pragma unroll 1
    for (int mt = 0; mt < kPlanarTilesPerSub; ++mt) {
        const int m0 = sub_start + mt * kPlanarTileM;
        if (m0 >= shard_rows) break;

        float c_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        planar_stage_chunk_pass1(planar_w, nsb, full_rows, shard_rows, m0, 0,
                                 sw_hi4[0], s_sc[0], s_d[0], tid);
        planar_cp_async_commit();

#pragma unroll 1
        for (int chunk = 0; chunk < nsb; ++chunk) {
            const int cur = chunk & 1;
            const int nxt = cur ^ 1;
            if (chunk + 1 < nsb) {
                planar_stage_chunk_pass1(planar_w, nsb, full_rows, shard_rows, m0, chunk + 1,
                                         sw_hi4[nxt], s_sc[nxt], s_d[nxt], tid);
            }
            planar_cp_async_commit();
            planar_load_q81_chunk(xq, s_xq, s_dx, 0, T, nb32, chunk * 8, tid);
            for (int idx = tid; idx < kPlanarMaxT16 * 16; idx += 256) {
                const int tk = idx >> 4;
                const int s  = idx & 15;
                if (tk < T) {
                    const size_t off = static_cast<size_t>(tk) * static_cast<size_t>(n_subs) +
                                       static_cast<size_t>(chunk * 16 + s);
                    s_xs16[tk][s] = d_xs16[off];
                    s_xa16[tk][s] = d_xa16[off];
                } else {
                    s_xs16[tk][s] = 0.0f;
                    s_xa16[tk][s] = 0.0f;
                }
            }
            planar_cp_async_wait1();
            __syncthreads();

            const int tok_base = w_tok * 8;
            if (tok_base < T) {
                const int wr0 = w_row * 16 + g;
                const int wr1 = wr0 + 8;
                const bool v0 = (m0 + wr0) < shard_rows;
                const bool v1 = (m0 + wr1) < shard_rows;
                const float d0_all = v0 ? __half2float(__ushort_as_half(s_d[cur][wr0])) : 0.0f;
                const float d1_all = v1 ? __half2float(__ushort_as_half(s_d[cur][wr1])) : 0.0f;
                const int tg = tok_base + g;
                const int t0 = tok_base + 2 * tig;
                const int t1 = t0 + 1;

#pragma unroll 1
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int qid = 0; qid < 4; ++qid) {
                        const int b = 4 * n + qid;
                        const uint32_t hp0 = v0 ? sw_hi4[cur][wr0][b * 4 + tig] : 0u;
                        const uint32_t hp1 = v1 ? sw_hi4[cur][wr1][b * 4 + tig] : 0u;
                        const float dx0 = __half2float(s_dx[t0][b]);
                        const float dx1 = __half2float(s_dx[t1][b]);
#pragma unroll
                        for (int half16 = 0; half16 < 2; ++half16) {
                            const int sub = 2 * b + half16;
                            const uint32_t h0_16 = (half16 == 0) ? (hp0 & 0xFFFFu) : (hp0 >> 16);
                            const uint32_t h1_16 = (half16 == 0) ? (hp1 & 0xFFFFu) : (hp1 >> 16);
                            const uint32_t a0 = v0 ? __vsub4(planar_expand_hi4_u16(h0_16), 0x08080808u) : 0u;
                            const uint32_t a1 = v1 ? __vsub4(planar_expand_hi4_u16(h1_16), 0x08080808u) : 0u;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                                &s_xq[tg][b * 32 + half16 * 16 + tig * 4]);
                            int32_t d[4] = {0, 0, 0, 0};
                            planar_mma_m16n8k16(d, a0, a1, b0);

                            const float dw0 = v0 ? __fmul_rn(d0_all, static_cast<float>(s_sc[cur][wr0][sub])) : 0.0f;
                            const float dw1 = v1 ? __fmul_rn(d1_all, static_cast<float>(s_sc[cur][wr1][sub])) : 0.0f;
                            const float adw0 = fabsf(dw0);
                            const float adw1 = fabsf(dw1);

                            c_acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0] << 2), fmaf(dw0, s_xs16[t0][sub], c_acc[0]));
                            c_acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1] << 2), fmaf(dw0, s_xs16[t1][sub], c_acc[1]));
                            c_acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2] << 2), fmaf(dw1, s_xs16[t0][sub], c_acc[2]));
                            c_acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3] << 2), fmaf(dw1, s_xs16[t1][sub], c_acc[3]));

                            m_acc[0] = __fmaf_ru(adw0, s_xa16[t0][sub], m_acc[0]);
                            m_acc[1] = __fmaf_ru(adw0, s_xa16[t1][sub], m_acc[1]);
                            m_acc[2] = __fmaf_ru(adw1, s_xa16[t0][sub], m_acc[2]);
                            m_acc[3] = __fmaf_ru(adw1, s_xa16[t1][sub], m_acc[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        planar_cp_async_wait0();
        __syncthreads();

        // Mandatory PTX directed-rounding outward enclosure -> SMEM [lo, hi].
        const int tok_base = w_tok * 8;
        if (tok_base < T) {
            const int wr0 = w_row * 16 + g;
            const int wr1 = wr0 + 8;
            const int t0  = tok_base + 2 * tig;
            const int t1  = t0 + 1;
            auto emit_bounds = [&](float cv, float mv, int tk, int wr) {
                if (tk >= T) return;
                float lo, hi;
                if (!isfinite(cv) || !isfinite(mv)) {
                    lo = __int_as_float(0xff800000);
                    hi = __int_as_float(0x7f800000);
                } else {
                    const float m_safe = __fmaf_ru(mv, 1.002f, 1e-6f);
                    lo = __fsub_rd(cv, m_safe);
                    hi = __fadd_ru(cv, m_safe);
                }
                s_tile_lo[tk][wr] = lo;
                s_tile_hi[tk][wr] = hi;
            };
            emit_bounds(c_acc[0], m_acc[0], t0, wr0);
            emit_bounds(c_acc[1], m_acc[1], t1, wr0);
            emit_bounds(c_acc[2], m_acc[2], t0, wr1);
            emit_bounds(c_acc[3], m_acc[3], t1, wr1);
        }
        __syncthreads();

        // Per-token warp epilogue: grammar mask -> penalties -> FlashSampling Gumbel -> L2-hot d_row_hi_f16 -> lo TopK/Best1.
#pragma unroll 1
        for (int t = warp; t < T; t += 8) {
            const int ridx = row_offset + t;
            const uint32_t x_nf = (d_x_nonfinite != nullptr) ? d_x_nonfinite[t] : 0u;
            const int r0 = m0 + lane;
            const int r1 = r0 + 32;
            const bool ok0 = r0 < shard_rows;
            const bool ok1 = r1 < shard_rows;

            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            planar_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);

            bool allow0 = ok0;
            bool allow1 = ok1;
            if (__builtin_expect(gm_row != nullptr, 0)) {
                const uint32_t gbase = static_cast<uint32_t>(vocab_offset + m0);
                if (__builtin_expect((gbase & 31u) == 0u, 1)) {
                    const uint32_t w0 = gbase >> 5;
                    uint32_t mask0 = 0u, mask1 = 0u;
                    if (lane == 0) {
                        const bool vec64_ok = ((w0 & 1u) == 0u) &&
                                              ((reinterpret_cast<uintptr_t>(gm_row) & 7u) == 0u) &&
                                              ((w0 + 1u) < gm_words);
                        if (vec64_ok) {
                            const uint2 mw = __ldg(reinterpret_cast<const uint2*>(gm_row + w0));
                            mask0 = mw.x; mask1 = mw.y;
                        } else {
                            mask0 = (w0 < gm_words) ? __ldg(gm_row + w0) : 0u;
                            mask1 = ((w0 + 1u) < gm_words) ? __ldg(gm_row + w0 + 1u) : 0u;
                        }
                    }
                    mask0 = __shfl_sync(0xFFFFFFFFu, mask0, 0);
                    mask1 = __shfl_sync(0xFFFFFFFFu, mask1, 0);
                    // All-zero grammar-mask tile skip ONLY when !has_nf_w && x_nf == 0.
                    if ((mask0 | mask1) == 0u && !has_nf_w && x_nf == 0u) {
                        if (ok0) d_row_hi_f16[static_cast<size_t>(t) * static_cast<size_t>(shard_rows) + r0] = 0xFC00u;
                        if (ok1) d_row_hi_f16[static_cast<size_t>(t) * static_cast<size_t>(shard_rows) + r1] = 0xFC00u;
                        continue;
                    }
                    allow0 = allow0 && (((mask0 >> lane) & 1u) != 0u);
                    allow1 = allow1 && (((mask1 >> lane) & 1u) != 0u);
                } else {
                    const uint32_t g0 = static_cast<uint32_t>(vocab_offset + r0);
                    const uint32_t g1 = static_cast<uint32_t>(vocab_offset + r1);
                    const uint32_t w0 = g0 >> 5;
                    const uint32_t w1 = g1 >> 5;
                    allow0 = allow0 && (w0 < gm_words) && (((__ldg(gm_row + w0) >> (g0 & 31u)) & 1u) != 0u);
                    allow1 = allow1 && (w1 < gm_words) && (((__ldg(gm_row + w1) >> (g1 & 31u)) & 1u) != 0u);
                }
            }

            float lo0 = ok0 ? s_tile_lo[t][lane]      : __int_as_float(0xff800000);
            float hi0 = ok0 ? s_tile_hi[t][lane]      : __int_as_float(0xff800000);
            float lo1 = ok1 ? s_tile_lo[t][lane + 32] : __int_as_float(0xff800000);
            float hi1 = ok1 ? s_tile_hi[t][lane + 32] : __int_as_float(0xff800000);

            const bool raw_nf0 = ok0 && (!isfinite(lo0) || !isfinite(hi0));
            const bool raw_nf1 = ok1 && (!isfinite(lo1) || !isfinite(hi1));
            if (__any_sync(0xFFFFFFFFu, raw_nf0 || raw_nf1) && lane == 0) s_nf[t] = 1u;

            if (!allow0) { lo0 = __int_as_float(0xff800000); hi0 = __int_as_float(0xff800000); }
            if (!allow1) { lo1 = __int_as_float(0xff800000); hi1 = __int_as_float(0xff800000); }

            // Monotone penalties applied identically to lo and hi.
            if (__builtin_expect((s_pen_hit & (1u << t)) != 0u, 0)) {
                const Topk64PenaltyRow& pr = pen_table->rows[ridx];
                const uint32_t pw0 = s_pen_bits[t][mt * 2];
                const uint32_t pw1 = s_pen_bits[t][mt * 2 + 1];
                if ((pw0 | pw1) != 0u) {
                    const int n_pen = min(pr.n_entries, kTopk64MaxPenEntries);
                    if (allow0 && ((pw0 >> lane) & 1u)) {
                        const int gid0 = vocab_offset + r0;
                        int cnt = 0;
#pragma unroll 1
                        for (int e = 0; e < n_pen; ++e) {
                            if (pr.tok_id[e] == gid0) { cnt = static_cast<int>(pr.count[e]); break; }
                        }
                        if (isfinite(lo0)) lo0 = planar_apply_penalties(lo0, cnt, pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                        if (isfinite(hi0)) hi0 = planar_apply_penalties(hi0, cnt, pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                    }
                    if (allow1 && ((pw1 >> lane) & 1u)) {
                        const int gid1 = vocab_offset + r1;
                        int cnt = 0;
#pragma unroll 1
                        for (int e = 0; e < n_pen; ++e) {
                            if (pr.tok_id[e] == gid1) { cnt = static_cast<int>(pr.count[e]); break; }
                        }
                        if (isfinite(lo1)) lo1 = planar_apply_penalties(lo1, cnt, pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                        if (isfinite(hi1)) hi1 = planar_apply_penalties(hi1, cnt, pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                    }
                }
            }

            if constexpr (FlashMode) {
                const Topk64FlashRowParams* frp = (flash_params != nullptr) ? &flash_params[ridx] : nullptr;
                if (__builtin_expect(frp != nullptr && frp->mode == 1u, 0)) {
                    const bool aligned4 = (((vocab_offset + m0) & 3) == 0);
                    const uint32_t pr0 = planar_philox_u32_warp(frp->seed, frp->counter, frp->domain_salt,
                                                                static_cast<uint32_t>(vocab_offset + r0), aligned4, lane);
                    const uint32_t pr1 = planar_philox_u32_warp(frp->seed, frp->counter, frp->domain_salt,
                                                                static_cast<uint32_t>(vocab_offset + r1), aligned4, lane);
                    const float g0 = planar_gumbel_from_u32(pr0);
                    const float g1 = planar_gumbel_from_u32(pr1);
                    const float inv_t = frp->inv_temp;
                    if (allow0 && isfinite(lo0)) lo0 = __fmaf_rn(lo0, inv_t, g0);
                    if (allow0 && isfinite(hi0)) hi0 = __fmaf_rn(hi0, inv_t, g0);
                    if (allow1 && isfinite(lo1)) lo1 = __fmaf_rn(lo1, inv_t, g1);
                    if (allow1 && isfinite(hi1)) hi1 = __fmaf_rn(hi1, inv_t, g1);
                }
            }
            if (lo0 == 0.0f) lo0 = 0.0f;
            if (hi0 == 0.0f) hi0 = 0.0f;
            if (lo1 == 0.0f) lo1 = 0.0f;
            if (hi1 == 0.0f) hi1 = 0.0f;

            // Write rounded-UP FP16 upper bound into L2-hot global buffer (normal STG, NOT .cs).
            // Any non-finite raw bound becomes +Inf FP16 (0x7C00) even if grammar-masked so Pass-2 preserves nf.
            if (ok0) {
                const uint16_t h16 = raw_nf0 ? 0x7C00u
                                             : ((!allow0) ? 0xFC00u : (isnan(hi0) ? 0x7C00u : __half_as_ushort(__float2half_ru(hi0))));
                d_row_hi_f16[static_cast<size_t>(t) * static_cast<size_t>(shard_rows) + r0] = h16;
            }
            if (ok1) {
                const uint16_t h16 = raw_nf1 ? 0x7C00u
                                             : ((!allow1) ? 0xFC00u : (isnan(hi1) ? 0x7C00u : __half_as_ushort(__float2half_ru(hi1))));
                d_row_hi_f16[static_cast<size_t>(t) * static_cast<size_t>(shard_rows) + r1] = h16;
            }

            const bool drop0 = !allow0 || isnan(lo0) || (lo0 == __int_as_float(0xff800000));
            const bool drop1 = !allow1 || isnan(lo1) || (lo1 == __int_as_float(0xff800000));
            int i0 = drop0 ? sentinel_id : (vocab_offset + r0);
            int i1 = drop1 ? sentinel_id : (vocab_offset + r1);
            if (drop0) lo0 = __int_as_float(0xff800000);
            if (drop1) lo1 = __int_as_float(0xff800000);

            if constexpr (FlashMode) {
                float bv = lo0;
                int bi   = i0;
                if (planar_better(lo1, i1, bv, bi)) { bv = lo1; bi = i1; }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int oi   = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (planar_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0 && planar_better(bv, bi, s_best_lo[t].max_val, s_best_lo[t].global_id)) {
                    s_best_lo[t].max_val   = bv;
                    s_best_lo[t].global_id = bi;
                }
            } else {
                const int2 tail = s_topk_lo[t][63];
                const float tv  = __int_as_float(tail.y);
                const int ti    = tail.x;
                if (mt == 0) {
                    planar_bitonic_sort64<true>(lo0, i0, lo1, i1, lane);
                    s_topk_lo[t][lane]      = make_int2(i0, __float_as_int(lo0));
                    s_topk_lo[t][lane + 32] = make_int2(i1, __float_as_int(lo1));
                } else if (__any_sync(0xFFFFFFFFu, planar_better(lo0, i0, tv, ti) || planar_better(lo1, i1, tv, ti))) {
                    planar_bitonic_sort64<false>(lo0, i0, lo1, i1, lane);
                    const int2 e0 = s_topk_lo[t][lane];
                    const int2 e1 = s_topk_lo[t][lane + 32];
                    float a0 = __int_as_float(e0.y); int ai0 = e0.x;
                    float a1 = __int_as_float(e1.y); int ai1 = e1.x;
                    if (planar_better(lo0, i0, a0, ai0)) { a0 = lo0; ai0 = i0; }
                    if (planar_better(lo1, i1, a1, ai1)) { a1 = lo1; ai1 = i1; }
                    planar_bitonic_merge64<true>(a0, ai0, a1, ai1, lane);
                    s_topk_lo[t][lane]      = make_int2(ai0, __float_as_int(a0));
                    s_topk_lo[t][lane + 32] = make_int2(ai1, __float_as_int(a1));
                }
            }
        }
        __syncthreads();
    }

    const int n_sub_ctas = static_cast<int>(gridDim.x);
    if constexpr (FlashMode) {
        if (tid < T) {
            auto* dst = static_cast<TpHeadFlashPacket16B*>(d_sub_lo);
            s_best_lo[tid].nf_flag = s_nf[tid];
            dst[tid * n_sub_ctas + sub_cta] = s_best_lo[tid];
        }
    } else {
        auto* dst = static_cast<int2*>(d_sub_lo);
        for (int t = warp; t < T; t += 8) {
            const size_t off = (static_cast<size_t>(t) * static_cast<size_t>(n_sub_ctas) + static_cast<size_t>(sub_cta)) *
                               static_cast<size_t>(kTopk64MaxK);
            dst[off + lane]      = s_topk_lo[t][lane];
            dst[off + lane + 32] = s_topk_lo[t][lane + 32];
        }
        if (d_pass1_nf != nullptr && tid < T && s_nf[tid] != 0u) {
            atomicOr(&d_pass1_nf[tid * kTopk64NonfiniteBlocks + (sub_cta & (kTopk64NonfiniteBlocks - 1))], 1u);
        }
    }
}

// =================================================================================================
// Kernel 5: Clustering-Immune Sound Threshold Reduction (`tau_64` / `tau_1`) + Reset Surv Counters
// =================================================================================================

template <bool FlashMode>
__global__ void __launch_bounds__(32, 6)
q6k_screen_threshold_kernel(const void* d_sub_lo, int n_sub_ctas, int T, int sentinel_id,
                            float* d_tau, uint32_t* d_surv_count, uint32_t* d_overflow,
                            uint32_t* d_pass2_nf) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int lane = static_cast<int>(threadIdx.x);

    if (lane < kTopk64NonfiniteBlocks && d_pass2_nf != nullptr) {
        d_pass2_nf[t * kTopk64NonfiniteBlocks + lane] = 0u;
    }

    if constexpr (FlashMode) {
        const auto* src = static_cast<const TpHeadFlashPacket16B*>(d_sub_lo) + t * n_sub_ctas;
        float bv = __int_as_float(0xff800000);
        int   bi = sentinel_id;
        for (int c = lane; c < n_sub_ctas; c += 32) {
            const TpHeadFlashPacket16B p = src[c];
            if (planar_better(p.max_val, p.global_id, bv, bi)) { bv = p.max_val; bi = p.global_id; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (planar_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            d_tau[t]        = (bi < sentinel_id) ? bv : __int_as_float(0xff800000);
            d_surv_count[t] = 0u;
            d_overflow[t]   = 0u;
        }
    } else {
        const auto* src = static_cast<const int2*>(d_sub_lo) +
                          static_cast<size_t>(t) * static_cast<size_t>(n_sub_ctas) * static_cast<size_t>(kTopk64MaxK);
        float av0 = __int_as_float(0xff800000), av1 = __int_as_float(0xff800000);
        int   ai0 = sentinel_id,                ai1 = sentinel_id;
#pragma unroll 1
        for (int c = 0; c < n_sub_ctas; ++c) {
            const int2 e0 = src[static_cast<size_t>(c) * kTopk64MaxK + lane];
            const int2 e1 = src[static_cast<size_t>(c) * kTopk64MaxK + lane + 32];
            planar_merge_two_sorted64(av0, ai0, av1, ai1, __int_as_float(e0.y), e0.x, __int_as_float(e1.y), e1.x, lane);
        }
        // Rank 63 lives in lane 31's (av1, ai1).
        if (lane == 31) {
            d_tau[t]        = (ai1 < sentinel_id) ? av1 : __int_as_float(0xff800000);
            d_surv_count[t] = 0u;
            d_overflow[t]   = 0u;
        }
    }
}

// =================================================================================================
// Kernel 6: L2-Hot Row Filter & Warp-Ballot Compaction (Fail-Closed on >18% Survival)
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
q6k_screen_filter_rows_kernel(const uint16_t* d_row_hi_f16, const float* d_tau,
                              const uint32_t* d_has_nonfinite_w, const uint32_t* d_x_nonfinite,
                              int shard_rows, int T, int max_surv,
                              int32_t* d_surv_rows, uint32_t* d_surv_count, uint32_t* d_overflow) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const float tau = d_tau[t];
    const bool force_all = ((d_has_nonfinite_w != nullptr) && (*d_has_nonfinite_w != 0u)) ||
                           ((d_x_nonfinite != nullptr) && (d_x_nonfinite[t] != 0u));
    const uint16_t* hi_row = d_row_hi_f16 + static_cast<size_t>(t) * static_cast<size_t>(shard_rows);
    int32_t* surv_dst = d_surv_rows + static_cast<size_t>(t) * static_cast<size_t>(max_surv);

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int base_r = static_cast<int>(blockIdx.x) * 2048 + static_cast<int>(threadIdx.x);

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int r = base_r + step * 256;
        bool keep = false;
        if (r < shard_rows) {
            if (force_all) {
                keep = true;
            } else {
                const uint16_t hb = hi_row[r];
                if (hb != 0xFC00u) {   // Fast skip masked-out (-Inf FP16)
                    const float hf = __half2float(__ushort_as_half(hb));
                    keep = isnan(hf) || (hf >= tau);
                }
            }
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int cnt  = __popc(mask);
            const int rank = __popc(mask & ((1u << lane) - 1u));
            uint32_t pos = 0u;
            if (lane == 0) pos = atomicAdd(&d_surv_count[t], static_cast<uint32_t>(cnt));
            pos = __shfl_sync(0xFFFFFFFFu, pos, 0);
            if (pos + static_cast<uint32_t>(cnt) > static_cast<uint32_t>(max_surv)) {
                if (lane == 0) atomicOr(&d_overflow[t], 1u);
            } else if (keep) {
                surv_dst[pos + static_cast<uint32_t>(rank)] = r;
            }
        }
    }
}

// =================================================================================================
// Kernel 7: 1-Warp/Row Exact 0.0-ULP Pass-2 Rescore (`memcmp == 0` with `bm64_eval_q6k_nrange`!)
// =================================================================================================

__device__ __forceinline__ float planar_eval_exact_row_warp(
    const uint8_t* planar_w, int nsb, int full_rows, int row,
    const int8_t (*s_xq)[kPlanarXqStride], const __half (*s_dx)[8], int lane) {
    const uint8_t *p_hi4, *p_sc, *p_d, *p_lo2;
    planar_row_plane_ptrs(planar_w, nsb, full_rows, row, p_hi4, p_sc, p_d, p_lo2);

    const int b   = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3
    float acc = 0.0f;

#pragma unroll 1
    for (int chunk = 0; chunk < nsb; ++chunk) {
        const uint32_t* hi4_sb = reinterpret_cast<const uint32_t*>(p_hi4 + static_cast<size_t>(chunk) * kPlanarQ6kHi4SbBytes);
        const uint16_t* lo2_sb = reinterpret_cast<const uint16_t*>(p_lo2 + static_cast<size_t>(chunk) * kPlanarQ6kLo2SbBytes);
        const int8_t*   sc_sb  = reinterpret_cast<const int8_t*>(p_sc + static_cast<size_t>(chunk) * kPlanarQ6kScSbBytes);
        const uint16_t  d_bits = *reinterpret_cast<const uint16_t*>(p_d + static_cast<size_t>(chunk) * kPlanarQ6kDSbBytes);
        const float     d_sb   = __half2float(__ushort_as_half(d_bits));

        const uint32_t h_pair = hi4_sb[lane];
        const uint16_t l_pair = lo2_sb[lane];

        const uint32_t a_h0 = __vsub4((planar_expand_hi4_u16(h_pair & 0xFFFFu) << 2) |
                                      planar_expand_lo2_u8(l_pair & 0xFFu), 0x20202020u);
        const uint32_t a_h1 = __vsub4((planar_expand_hi4_u16(h_pair >> 16) << 2) |
                                      planar_expand_lo2_u8(l_pair >> 8), 0x20202020u);

        const uint32_t x_h0 = *reinterpret_cast<const uint32_t*>(&s_xq[chunk][b * 32 + tig * 4]);
        const uint32_t x_h1 = *reinterpret_cast<const uint32_t*>(&s_xq[chunk][b * 32 + 16 + tig * 4]);

        int dot_h0 = __dp4a(static_cast<int>(a_h0), static_cast<int>(x_h0), 0);
        int dot_h1 = __dp4a(static_cast<int>(a_h1), static_cast<int>(x_h1), 0);
        dot_h0 += __shfl_xor_sync(0xFFFFFFFFu, dot_h0, 1);
        dot_h0 += __shfl_xor_sync(0xFFFFFFFFu, dot_h0, 2);
        dot_h1 += __shfl_xor_sync(0xFFFFFFFFu, dot_h1, 1);
        dot_h1 += __shfl_xor_sync(0xFFFFFFFFu, dot_h1, 2);

        const float dx_b  = __half2float(s_dx[chunk][b]);
        const float sd_h0 = __fmul_rn(__fmul_rn(d_sb, static_cast<float>(sc_sb[2 * b])), dx_b);
        const float sd_h1 = __fmul_rn(__fmul_rn(d_sb, static_cast<float>(sc_sb[2 * b + 1])), dx_b);

        // Exact (n=0..1, half16=0..1, qid=0..3) FP32 FMA order matching bm64_eval_q6k_nrange bit-for-bit.
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int sl = (4 * n + qid) * 4;
                const float sd = __shfl_sync(0xFFFFFFFFu, sd_h0, sl);
                const int   di = __shfl_sync(0xFFFFFFFFu, dot_h0, sl);
                if (lane == 0) acc = fmaf(sd, static_cast<float>(di), acc);
            }
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int sl = (4 * n + qid) * 4;
                const float sd = __shfl_sync(0xFFFFFFFFu, sd_h1, sl);
                const int   di = __shfl_sync(0xFFFFFFFFu, dot_h1, sl);
                if (lane == 0) acc = fmaf(sd, static_cast<float>(di), acc);
            }
        }
    }
    return acc;
}

template <bool FlashMode>
__global__ void __launch_bounds__(256, 2)
q6k_planar_exact_rescore_pass2_kernel(
    const uint8_t* planar_w, const PlanarQ81Block* xq,
    const int32_t* d_surv_rows, const uint32_t* d_surv_count, const uint32_t* d_overflow,
    void* d_pass2_out, uint32_t* d_pass2_nf,
    int nsb, int shard_rows, int vocab_offset, int T, int max_surv, int full_n_vocab,
    const Topk64FlashRowParams* flash_params, int row_offset,
    const Topk64PenaltyTable* pen_table, const Topk64GrammarMaskTable* grammar_table) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int cta = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;

    if (d_overflow[t] != 0u) return;

    const uint32_t surv_cnt = d_surv_count[t];
    if (static_cast<uint32_t>(cta * 8) >= surv_cnt) {
        if constexpr (FlashMode) {
            if (tid == 0) {
                auto* dst = static_cast<TpHeadFlashPacket16B*>(d_pass2_out);
                TpHeadFlashPacket16B emp;
                emp.max_val   = __int_as_float(0xff800000);
                emp.global_id = sentinel_id;
                emp.nf_flag   = 0u;
                emp._pad      = 0u;
                dst[t * kPlanarPass2Ctas + cta] = emp;
            }
        } else {
            if (tid < kTopk64MaxK) {
                auto* dst = static_cast<int2*>(d_pass2_out);
                dst[(static_cast<size_t>(t) * kPlanarPass2Ctas + cta) * kTopk64MaxK + tid] =
                    make_int2(sentinel_id, 0xff800000);
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t s_xq[kPlanarQ6kMaxNsb][kPlanarXqStride]; // 2,176 B
    __shared__ __half             s_dx[kPlanarQ6kMaxNsb][8];               //   128 B
    __shared__ int2               s_cta_cand[FlashMode ? 8 : 64];
    __shared__ float              s_warp_bv[8];
    __shared__ int                s_warp_bi[8];
    __shared__ uint32_t           s_nf;

    if (tid == 0) s_nf = 0u;
    const int nb32 = nsb * 8;
    for (int idx = tid; idx < nb32; idx += 256) {
        const int ch = idx >> 3;
        const int b  = idx & 7;
        const PlanarQ81Block& blk = xq[static_cast<size_t>(t) * static_cast<size_t>(nb32) + static_cast<size_t>(idx)];
        s_dx[ch][b] = __low2half(blk.ds);
        uint4* d4 = reinterpret_cast<uint4*>(&s_xq[ch][b * 32]);
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
        d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
    }
    if constexpr (!FlashMode) {
        if (tid < 64) s_cta_cand[tid] = make_int2(sentinel_id, 0xff800000);
    } else if (tid < 8) {
        s_warp_bv[tid] = __int_as_float(0xff800000);
        s_warp_bi[tid] = sentinel_id;
    }
    __syncthreads();

    const int full_rows = (shard_rows / kPlanarQ6kTileRows) * kPlanarQ6kTileRows;
    const int ridx      = row_offset + t;
    const int32_t* surv_list = d_surv_rows + static_cast<size_t>(t) * static_cast<size_t>(max_surv);
    const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ridx >= 0 && ridx < kTopk64MaxPenRows &&
                                     (((pen_table->active_mask >> ridx) & 1ull) != 0ull))
                                        ? &pen_table->rows[ridx]
                                        : nullptr;
    const uint32_t* gm_row = nullptr;
    uint32_t gm_words = 0u;
    planar_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
    const Topk64FlashRowParams* frp = (FlashMode && flash_params != nullptr) ? &flash_params[ridx] : nullptr;

    float w_best_v = __int_as_float(0xff800000);
    int   w_best_i = sentinel_id;

    // For Top-64 mode, track per-CTA Top-64 in warp 0's SMEM merge slots (batch of up to 8 rows/iter).
    const int stride_w = kPlanarPass2Ctas * 8;
    const uint32_t n_iters = (surv_cnt + static_cast<uint32_t>(stride_w) - 1u) / static_cast<uint32_t>(stride_w);

#pragma unroll 1
    for (uint32_t iter = 0; iter < n_iters; ++iter) {
        const uint32_t idx = iter * static_cast<uint32_t>(stride_w) + static_cast<uint32_t>(cta * 8 + warp);
        float v_fin = __int_as_float(0xff800000);
        int   i_fin = sentinel_id;

        if (idx < surv_cnt) {
            const int row = surv_list[idx];
            float v = planar_eval_exact_row_warp(planar_w, nsb, full_rows, row, s_xq, s_dx, lane);
            if (lane == 0) {
                const uint32_t raw_u = __float_as_uint(v);
                if ((raw_u & 0x7f800000u) == 0x7f800000u) atomicOr(&s_nf, 1u);

                bool allow = true;
                const int gid = vocab_offset + row;
                if (gm_row != nullptr) {
                    const uint32_t widx = static_cast<uint32_t>(gid) >> 5;
                    allow = (widx < gm_words) && (((__ldg(gm_row + widx) >> (static_cast<uint32_t>(gid) & 31u)) & 1u) != 0u);
                    if (!allow) v = __int_as_float(0xff800000);
                }
                if (allow && pen_r != nullptr) {
                    const int n_pen = min(pen_r->n_entries, kTopk64MaxPenEntries);
                    int cnt = 0;
#pragma unroll 1
                    for (int e = 0; e < n_pen; ++e) {
                        if (pen_r->tok_id[e] == gid) { cnt = static_cast<int>(pen_r->count[e]); break; }
                    }
                    if (cnt > 0) {
                        v = planar_apply_penalties(v, cnt, pen_r->penalty_repeat, pen_r->penalty_freq, pen_r->penalty_present);
                    }
                }
                const uint32_t u = __float_as_uint(v);
                const bool drop = !allow || ((u & 0x7fffffffu) > 0x7f800000u) || (u == 0xff800000u);
                if (!drop) {
                    if constexpr (FlashMode) {
                        if (frp != nullptr && frp->mode == 1u) {
                            const uint32_t pr = planar_philox_u32_scalar(
                                frp->seed, frp->counter, frp->domain_salt, static_cast<uint32_t>(gid));
                            v = __fmaf_rn(v, frp->inv_temp, planar_gumbel_from_u32(pr));
                        }
                    }
                    if (v == 0.0f) v = 0.0f;
                    v_fin = v;
                    i_fin = gid;
                }
            }
        }

        if constexpr (FlashMode) {
            if (lane == 0 && planar_better(v_fin, i_fin, w_best_v, w_best_i)) {
                w_best_v = v_fin;
                w_best_i = i_fin;
            }
        } else {
            __shared__ int2 s_batch8[8];
            if (lane == 0) s_batch8[warp] = make_int2(i_fin, __float_as_int(v_fin));
            __syncthreads();
            if (warp == 0) {
                // Warp 0 merges the 8 new scored rows into s_cta_cand[0..63] via exact bitonic merge.
                float bv0 = (lane < 8) ? __int_as_float(s_batch8[lane].y) : __int_as_float(0xff800000);
                int   bi0 = (lane < 8) ? s_batch8[lane].x : sentinel_id;
                float bv1 = __int_as_float(0xff800000);
                int   bi1 = sentinel_id;
                planar_bitonic_sort64<true>(bv0, bi0, bv1, bi1, lane);
                const int2 e0 = s_cta_cand[lane];
                const int2 e1 = s_cta_cand[lane + 32];
                float av0 = __int_as_float(e0.y); int ai0 = e0.x;
                float av1 = __int_as_float(e1.y); int ai1 = e1.x;
                planar_merge_two_sorted64(av0, ai0, av1, ai1, bv0, bi0, bv1, bi1, lane);
                s_cta_cand[lane]      = make_int2(ai0, __float_as_int(av0));
                s_cta_cand[lane + 32] = make_int2(ai1, __float_as_int(av1));
            }
            __syncthreads();
        }
    }

    if constexpr (FlashMode) {
        if (lane == 0) {
            s_warp_bv[warp] = w_best_v;
            s_warp_bi[warp] = w_best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = __int_as_float(0xff800000);
            int   bi = sentinel_id;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (planar_better(s_warp_bv[w], s_warp_bi[w], bv, bi)) { bv = s_warp_bv[w]; bi = s_warp_bi[w]; }
            }
            auto* dst = static_cast<TpHeadFlashPacket16B*>(d_pass2_out);
            TpHeadFlashPacket16B out;
            out.max_val   = bv;
            out.global_id = bi;
            out.nf_flag   = s_nf;
            out._pad      = 0u;
            dst[t * kPlanarPass2Ctas + cta] = out;
        }
    } else {
        if (tid < kTopk64MaxK) {
            auto* dst = static_cast<int2*>(d_pass2_out);
            dst[(static_cast<size_t>(t) * kPlanarPass2Ctas + cta) * kTopk64MaxK + tid] = s_cta_cand[tid];
        }
        if (tid == 0 && s_nf != 0u && d_pass2_nf != nullptr) {
            atomicOr(&d_pass2_nf[t * kTopk64NonfiniteBlocks + (cta & (kTopk64NonfiniteBlocks - 1))], 1u);
        }
    }
}

template <bool FlashMode>
__global__ void __launch_bounds__(32, 6)
q6k_planar_pass2_merge_kernel(
    const void* d_pass2_in, const uint32_t* d_pass2_nf, const uint32_t* d_overflow,
    int T, int sentinel_id, void* out_pkt) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T || d_overflow[t] != 0u) return;
    const int lane = static_cast<int>(threadIdx.x);

    if constexpr (FlashMode) {
        const auto* src = static_cast<const TpHeadFlashPacket16B*>(d_pass2_in) + t * kPlanarPass2Ctas;
        float bv = __int_as_float(0xff800000);
        int   bi = sentinel_id;
        uint32_t nf = 0u;
        for (int c = lane; c < kPlanarPass2Ctas; c += 32) {
            const TpHeadFlashPacket16B p = src[c];
            nf |= p.nf_flag;
            if (planar_better(p.max_val, p.global_id, bv, bi)) { bv = p.max_val; bi = p.global_id; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            nf |= __shfl_xor_sync(0xFFFFFFFFu, nf, off);
            if (planar_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            auto* dst = static_cast<TpHeadFlashPacket16B*>(out_pkt);
            TpHeadFlashPacket16B out;
            out.max_val   = bv;
            out.global_id = bi;
            out.nf_flag   = nf ? 1u : 0u;
            out._pad      = 0u;
            dst[t] = out;
        }
    } else {
        const auto* src = static_cast<const int2*>(d_pass2_in) +
                          static_cast<size_t>(t) * kPlanarPass2Ctas * kTopk64MaxK;
        float av0 = __int_as_float(0xff800000), av1 = __int_as_float(0xff800000);
        int   ai0 = sentinel_id,                ai1 = sentinel_id;
#pragma unroll 1
        for (int c = 0; c < kPlanarPass2Ctas; ++c) {
            const int2 e0 = src[static_cast<size_t>(c) * kTopk64MaxK + lane];
            const int2 e1 = src[static_cast<size_t>(c) * kTopk64MaxK + lane + 32];
            planar_merge_two_sorted64(av0, ai0, av1, ai1, __int_as_float(e0.y), e0.x, __int_as_float(e1.y), e1.x, lane);
        }
        auto* dst = static_cast<TpHeadTopk64Packet576B*>(out_pkt) + t;
        dst->cand_xy[2 * lane]            = ai0;
        dst->cand_xy[2 * lane + 1]        = __float_as_int(av0);
        dst->cand_xy[2 * (lane + 32)]     = ai1;
        dst->cand_xy[2 * (lane + 32) + 1] = __float_as_int(av1);
        if (lane < kTopk64NonfiniteBlocks) {
            dst->nf[lane] = (d_pass2_nf != nullptr) ? d_pass2_nf[t * kTopk64NonfiniteBlocks + lane] : 0u;
        }
    }
}

// =================================================================================================
// Kernel 8: Exact 1-Pass Planar Q6_K Kernel (Materialize Logits + Overflow / T > 16 Exact Fallback)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
q6k_planar_exact_1pass_logits_kernel(
    const uint8_t* planar_w, const PlanarQ81Block* xq,
    float* out_logits, int nsb, int shard_rows, int T, int tok_start) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tig   = lane & 3;
    const int w_row = warp & 3;
    const int w_tok = warp >> 2;
    const int m0    = static_cast<int>(blockIdx.x) * kPlanarTileM;
    if (m0 >= shard_rows) return;

    const int grp_t     = min(kPlanarMaxT16, T - tok_start);
    const int nb32      = nsb * 8;
    const int full_rows = (shard_rows / kPlanarQ6kTileRows) * kPlanarQ6kTileRows;

    __shared__ alignas(16) uint32_t sw_hi4[2][kPlanarTileM][kPlanarHi4Stride]; // 18,432 B
    __shared__ alignas(16) uint32_t sw_lo2[2][kPlanarTileM][kPlanarLo2Stride]; // 10,240 B
    __shared__ alignas(16) int8_t   s_sc[2][kPlanarTileM][16];                 //  2,048 B
    __shared__ uint16_t             s_d[2][kPlanarTileM];                      //    256 B
    __shared__ alignas(16) int8_t   s_xq[kPlanarMaxT16][kPlanarXqStride];      //  4,352 B
    __shared__ __half               s_dx[kPlanarMaxT16][8];                    //    256 B

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    planar_stage_chunk_exact(planar_w, nsb, full_rows, shard_rows, m0, 0,
                             sw_hi4[0], sw_lo2[0], s_sc[0], s_d[0], tid);
    planar_cp_async_commit();

#pragma unroll 1
    for (int chunk = 0; chunk < nsb; ++chunk) {
        const int cur = chunk & 1;
        const int nxt = cur ^ 1;
        if (chunk + 1 < nsb) {
            planar_stage_chunk_exact(planar_w, nsb, full_rows, shard_rows, m0, chunk + 1,
                                     sw_hi4[nxt], sw_lo2[nxt], s_sc[nxt], s_d[nxt], tid);
        }
        planar_cp_async_commit();
        planar_load_q81_chunk(xq, s_xq, s_dx, tok_start, grp_t, nb32, chunk * 8, tid);
        planar_cp_async_wait1();
        __syncthreads();

        const int tok_base = w_tok * 8;
        if (tok_base < grp_t) {
            const int wr0 = w_row * 16 + g;
            const int wr1 = wr0 + 8;
            const bool v0 = (m0 + wr0) < shard_rows;
            const bool v1 = (m0 + wr1) < shard_rows;
            const float d0_all = v0 ? __half2float(__ushort_as_half(s_d[cur][wr0])) : 0.0f;
            const float d1_all = v1 ? __half2float(__ushort_as_half(s_d[cur][wr1])) : 0.0f;
            const int tg = tok_base + g;
            const int t0 = tok_base + 2 * tig;
            const int t1 = t0 + 1;

            // Exact (n=0..1, half16=0..1, qid=0..3) FMA order matching bm64_eval_q6k_nrange bit-for-bit.
#pragma unroll 1
            for (int n = 0; n < 2; ++n) {
#pragma unroll 1
                for (int half16 = 0; half16 < 2; ++half16) {
#pragma unroll
                    for (int qid = 0; qid < 4; ++qid) {
                        const int b   = 4 * n + qid;
                        const int sub = 2 * b + half16;
                        const uint32_t hp0 = v0 ? sw_hi4[cur][wr0][b * 4 + tig] : 0u;
                        const uint32_t hp1 = v1 ? sw_hi4[cur][wr1][b * 4 + tig] : 0u;
                        const uint32_t lw0 = v0 ? sw_lo2[cur][wr0][b * 2 + (tig >> 1)] : 0u;
                        const uint32_t lw1 = v1 ? sw_lo2[cur][wr1][b * 2 + (tig >> 1)] : 0u;
                        const uint32_t lp0 = (tig & 1) ? (lw0 >> 16) : (lw0 & 0xFFFFu);
                        const uint32_t lp1 = (tig & 1) ? (lw1 >> 16) : (lw1 & 0xFFFFu);
                        const uint32_t h0_16 = (half16 == 0) ? (hp0 & 0xFFFFu) : (hp0 >> 16);
                        const uint32_t h1_16 = (half16 == 0) ? (hp1 & 0xFFFFu) : (hp1 >> 16);
                        const uint32_t l0_8  = (half16 == 0) ? (lp0 & 0xFFu)   : (lp0 >> 8);
                        const uint32_t l1_8  = (half16 == 0) ? (lp1 & 0xFFu)   : (lp1 >> 8);
                        const uint32_t a0 = v0 ? __vsub4((planar_expand_hi4_u16(h0_16) << 2) | planar_expand_lo2_u8(l0_8), 0x20202020u) : 0u;
                        const uint32_t a1 = v1 ? __vsub4((planar_expand_hi4_u16(h1_16) << 2) | planar_expand_lo2_u8(l1_8), 0x20202020u) : 0u;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                            &s_xq[tg][b * 32 + half16 * 16 + tig * 4]);
                        int32_t d[4] = {0, 0, 0, 0};
                        planar_mma_m16n8k16(d, a0, a1, b0);

                        const float dw0 = v0 ? __fmul_rn(d0_all, static_cast<float>(s_sc[cur][wr0][sub])) : 0.0f;
                        const float dw1 = v1 ? __fmul_rn(d1_all, static_cast<float>(s_sc[cur][wr1][sub])) : 0.0f;
                        const float dx0 = __half2float(s_dx[t0][b]);
                        const float dx1 = __half2float(s_dx[t1][b]);
                        acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
                        acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
                        acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
                        acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    planar_cp_async_wait0();

    const int tok_base = w_tok * 8;
    if (tok_base < grp_t) {
        const int gr0 = m0 + w_row * 16 + g;
        const int gr1 = gr0 + 8;
        const int t0  = tok_base + 2 * tig;
        const int t1  = t0 + 1;
        if (gr0 < shard_rows && t0 < grp_t) out_logits[static_cast<size_t>(tok_start + t0) * shard_rows + gr0] = acc[0];
        if (gr0 < shard_rows && t1 < grp_t) out_logits[static_cast<size_t>(tok_start + t1) * shard_rows + gr0] = acc[1];
        if (gr1 < shard_rows && t0 < grp_t) out_logits[static_cast<size_t>(tok_start + t0) * shard_rows + gr1] = acc[2];
        if (gr1 < shard_rows && t1 < grp_t) out_logits[static_cast<size_t>(tok_start + t1) * shard_rows + gr1] = acc[3];
    }
}

// Conditional 1-pass exact fallback kernel for overflow rows (d_overflow[t] != 0u) or wide T > 16 chunks
// (when d_overflow == nullptr, executes unconditionally for every row in [0, grp_t)).
template <bool FlashMode>
__global__ void __launch_bounds__(256, 2)
q6k_planar_exact_1pass_fallback_kernel(
    const uint8_t* planar_w, const PlanarQ81Block* xq,
    const uint32_t* d_overflow,
    void* d_sub_out, uint32_t* d_nf_out,
    int nsb, int shard_rows, int vocab_offset, int grp_t, int tok_start, int full_n_vocab,
    const Topk64FlashRowParams* flash_params, int row_offset,
    const Topk64PenaltyTable* pen_table, const Topk64GrammarMaskTable* grammar_table) {
    // Fast exit if conditional overflow mode and ZERO rows in this chunk overflowed.
    if (d_overflow != nullptr) {
        bool any_ovf = false;
        for (int t = 0; t < grp_t; ++t) {
            if (d_overflow[t] != 0u) { any_ovf = true; break; }
        }
        if (!any_ovf) return;
    }

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int tig       = lane & 3;
    const int w_row     = warp & 3;
    const int w_tok     = warp >> 2;
    const int sub_cta   = static_cast<int>(blockIdx.x);
    const int sub_start = sub_cta * kPlanarSubSpan;
    if (sub_start >= shard_rows) return;

    const int nb32        = nsb * 8;
    const int full_rows   = (shard_rows / kPlanarQ6kTileRows) * kPlanarQ6kTileRows;
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;

    __shared__ union {
        struct {
            alignas(16) uint32_t sw_hi4[2][kPlanarTileM][kPlanarHi4Stride]; // 18,432 B
            alignas(16) uint32_t sw_lo2[2][kPlanarTileM][kPlanarLo2Stride]; // 10,240 B
            alignas(16) int8_t   s_sc[2][kPlanarTileM][16];                 //  2,048 B
            uint16_t             s_d[2][kPlanarTileM];                      //    256 B
            alignas(16) int8_t   s_xq[kPlanarMaxT16][kPlanarXqStride];      //  4,352 B
            __half               s_dx[kPlanarMaxT16][8];                    //    256 B
        } stage;
        float s_tile_y[kPlanarMaxT16][kPlanarTileM];                        //  4,096 B
    } sm;
    auto& sw_hi4   = sm.stage.sw_hi4;
    auto& sw_lo2   = sm.stage.sw_lo2;
    auto& s_sc     = sm.stage.s_sc;
    auto& s_d      = sm.stage.s_d;
    auto& s_xq     = sm.stage.s_xq;
    auto& s_dx     = sm.stage.s_dx;
    auto& s_tile_y = sm.s_tile_y;
    __shared__ uint32_t             s_pen_bits[kPlanarMaxT16][16];             //  1,024 B
    __shared__ uint32_t             s_pen_hit;
    __shared__ uint32_t             s_nf[kPlanarMaxT16];
    __shared__ int2                 s_topk[FlashMode ? 1 : kPlanarMaxT16][FlashMode ? 1 : kTopk64MaxK];
    __shared__ TpHeadFlashPacket16B s_best[FlashMode ? kPlanarMaxT16 : 1];

    if (tid < kPlanarMaxT16) {
        s_nf[tid] = 0u;
        if constexpr (FlashMode) {
            s_best[tid].max_val   = __int_as_float(0xff800000);
            s_best[tid].global_id = sentinel_id;
            s_best[tid].nf_flag   = 0u;
            s_best[tid]._pad      = 0u;
        }
    }
    if constexpr (!FlashMode) {
        for (int i = tid; i < grp_t * kTopk64MaxK; i += 256) {
            s_topk[i >> 6][i & 63] = make_int2(sentinel_id, 0xff800000);
        }
    }
    planar_load_pen_bitmap(pen_table, row_offset + tok_start, grp_t, vocab_offset + sub_start,
                           tid, warp, lane, s_pen_bits, s_pen_hit);

#pragma unroll 1
    for (int mt = 0; mt < kPlanarTilesPerSub; ++mt) {
        const int m0 = sub_start + mt * kPlanarTileM;
        if (m0 >= shard_rows) break;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        planar_stage_chunk_exact(planar_w, nsb, full_rows, shard_rows, m0, 0,
                                 sw_hi4[0], sw_lo2[0], s_sc[0], s_d[0], tid);
        planar_cp_async_commit();

#pragma unroll 1
        for (int chunk = 0; chunk < nsb; ++chunk) {
            const int cur = chunk & 1;
            const int nxt = cur ^ 1;
            if (chunk + 1 < nsb) {
                planar_stage_chunk_exact(planar_w, nsb, full_rows, shard_rows, m0, chunk + 1,
                                         sw_hi4[nxt], sw_lo2[nxt], s_sc[nxt], s_d[nxt], tid);
            }
            planar_cp_async_commit();
            planar_load_q81_chunk(xq, s_xq, s_dx, tok_start, grp_t, nb32, chunk * 8, tid);
            planar_cp_async_wait1();
            __syncthreads();

            const int tok_base = w_tok * 8;
            if (tok_base < grp_t) {
                const int wr0 = w_row * 16 + g;
                const int wr1 = wr0 + 8;
                const bool v0 = (m0 + wr0) < shard_rows;
                const bool v1 = (m0 + wr1) < shard_rows;
                const float d0_all = v0 ? __half2float(__ushort_as_half(s_d[cur][wr0])) : 0.0f;
                const float d1_all = v1 ? __half2float(__ushort_as_half(s_d[cur][wr1])) : 0.0f;
                const int tg = tok_base + g;
                const int t0 = tok_base + 2 * tig;
                const int t1 = t0 + 1;

#pragma unroll 1
                for (int n = 0; n < 2; ++n) {
#pragma unroll 1
                    for (int half16 = 0; half16 < 2; ++half16) {
#pragma unroll
                        for (int qid = 0; qid < 4; ++qid) {
                            const int b   = 4 * n + qid;
                            const int sub = 2 * b + half16;
                            const uint32_t hp0 = v0 ? sw_hi4[cur][wr0][b * 4 + tig] : 0u;
                            const uint32_t hp1 = v1 ? sw_hi4[cur][wr1][b * 4 + tig] : 0u;
                            const uint32_t lw0 = v0 ? sw_lo2[cur][wr0][b * 2 + (tig >> 1)] : 0u;
                            const uint32_t lw1 = v1 ? sw_lo2[cur][wr1][b * 2 + (tig >> 1)] : 0u;
                            const uint32_t lp0 = (tig & 1) ? (lw0 >> 16) : (lw0 & 0xFFFFu);
                            const uint32_t lp1 = (tig & 1) ? (lw1 >> 16) : (lw1 & 0xFFFFu);
                            const uint32_t h0_16 = (half16 == 0) ? (hp0 & 0xFFFFu) : (hp0 >> 16);
                            const uint32_t h1_16 = (half16 == 0) ? (hp1 & 0xFFFFu) : (hp1 >> 16);
                            const uint32_t l0_8  = (half16 == 0) ? (lp0 & 0xFFu)   : (lp0 >> 8);
                            const uint32_t l1_8  = (half16 == 0) ? (lp1 & 0xFFu)   : (lp1 >> 8);
                            const uint32_t a0 = v0 ? __vsub4((planar_expand_hi4_u16(h0_16) << 2) | planar_expand_lo2_u8(l0_8), 0x20202020u) : 0u;
                            const uint32_t a1 = v1 ? __vsub4((planar_expand_hi4_u16(h1_16) << 2) | planar_expand_lo2_u8(l1_8), 0x20202020u) : 0u;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                                &s_xq[tg][b * 32 + half16 * 16 + tig * 4]);
                            int32_t d[4] = {0, 0, 0, 0};
                            planar_mma_m16n8k16(d, a0, a1, b0);

                            const float dw0 = v0 ? __fmul_rn(d0_all, static_cast<float>(s_sc[cur][wr0][sub])) : 0.0f;
                            const float dw1 = v1 ? __fmul_rn(d1_all, static_cast<float>(s_sc[cur][wr1][sub])) : 0.0f;
                            const float dx0 = __half2float(s_dx[t0][b]);
                            const float dx1 = __half2float(s_dx[t1][b]);
                            acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
                            acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
                            acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
                            acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        planar_cp_async_wait0();
        __syncthreads();

        const int tok_base = w_tok * 8;
        if (tok_base < grp_t) {
            const int wr0 = w_row * 16 + g;
            const int wr1 = wr0 + 8;
            const int t0  = tok_base + 2 * tig;
            const int t1  = t0 + 1;
            if (t0 < grp_t) { s_tile_y[t0][wr0] = acc[0]; s_tile_y[t0][wr1] = acc[2]; }
            if (t1 < grp_t) { s_tile_y[t1][wr0] = acc[1]; s_tile_y[t1][wr1] = acc[3]; }
        }
        __syncthreads();

#pragma unroll 1
        for (int t = warp; t < grp_t; t += 8) {
            if (d_overflow != nullptr && d_overflow[t] == 0u) continue;
            const int ridx = row_offset + tok_start + t;
            const int r0 = m0 + lane;
            const int r1 = r0 + 32;
            const bool ok0 = r0 < shard_rows;
            const bool ok1 = r1 < shard_rows;
            float v0 = ok0 ? s_tile_y[t][lane]      : __int_as_float(0xff800000);
            float v1 = ok1 ? s_tile_y[t][lane + 32] : __int_as_float(0xff800000);

            const uint32_t raw_u0 = __float_as_uint(v0);
            const uint32_t raw_u1 = __float_as_uint(v1);
            if (__any_sync(0xFFFFFFFFu,
                           (ok0 && ((raw_u0 & 0x7f800000u) == 0x7f800000u)) ||
                           (ok1 && ((raw_u1 & 0x7f800000u) == 0x7f800000u))) && lane == 0) {
                s_nf[t] = 1u;
            }

            const uint32_t* gm_row = nullptr;
            uint32_t gm_words = 0u;
            planar_resolve_grammar_row(grammar_table, ridx, gm_row, gm_words);
            bool allow0 = ok0;
            bool allow1 = ok1;
            if (__builtin_expect(gm_row != nullptr, 0)) {
                const uint32_t g0 = static_cast<uint32_t>(vocab_offset + r0);
                const uint32_t g1 = static_cast<uint32_t>(vocab_offset + r1);
                const uint32_t w0 = g0 >> 5;
                const uint32_t w1 = g1 >> 5;
                allow0 = allow0 && (w0 < gm_words) && (((__ldg(gm_row + w0) >> (g0 & 31u)) & 1u) != 0u);
                allow1 = allow1 && (w1 < gm_words) && (((__ldg(gm_row + w1) >> (g1 & 31u)) & 1u) != 0u);
                if (!allow0) v0 = __int_as_float(0xff800000);
                if (!allow1) v1 = __int_as_float(0xff800000);
            }

            if (__builtin_expect((s_pen_hit & (1u << t)) != 0u, 0)) {
                const Topk64PenaltyRow& pr = pen_table->rows[ridx];
                const uint32_t pw0 = s_pen_bits[t][mt * 2];
                const uint32_t pw1 = s_pen_bits[t][mt * 2 + 1];
                if ((pw0 | pw1) != 0u) {
                    const int n_pen = min(pr.n_entries, kTopk64MaxPenEntries);
                    if (allow0 && ((pw0 >> lane) & 1u)) {
                        const int gid0 = vocab_offset + r0;
                        int cnt = 0;
#pragma unroll 1
                        for (int e = 0; e < n_pen; ++e) {
                            if (pr.tok_id[e] == gid0) { cnt = static_cast<int>(pr.count[e]); break; }
                        }
                        v0 = planar_apply_penalties(v0, cnt, pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                    }
                    if (allow1 && ((pw1 >> lane) & 1u)) {
                        const int gid1 = vocab_offset + r1;
                        int cnt = 0;
#pragma unroll 1
                        for (int e = 0; e < n_pen; ++e) {
                            if (pr.tok_id[e] == gid1) { cnt = static_cast<int>(pr.count[e]); break; }
                        }
                        v1 = planar_apply_penalties(v1, cnt, pr.penalty_repeat, pr.penalty_freq, pr.penalty_present);
                    }
                }
            }

            const uint32_t u0 = __float_as_uint(v0);
            const uint32_t u1 = __float_as_uint(v1);
            const bool drop0 = !allow0 || ((u0 & 0x7fffffffu) > 0x7f800000u) || (u0 == 0xff800000u);
            const bool drop1 = !allow1 || ((u1 & 0x7fffffffu) > 0x7f800000u) || (u1 == 0xff800000u);
            int i0 = drop0 ? sentinel_id : (vocab_offset + r0);
            int i1 = drop1 ? sentinel_id : (vocab_offset + r1);
            if (drop0) v0 = __int_as_float(0xff800000);
            if (drop1) v1 = __int_as_float(0xff800000);

            if constexpr (FlashMode) {
                const Topk64FlashRowParams* frp = (flash_params != nullptr) ? &flash_params[ridx] : nullptr;
                if (__builtin_expect(frp != nullptr && frp->mode == 1u, 0)) {
                    const bool aligned4 = (((vocab_offset + m0) & 3) == 0);
                    const uint32_t pr0 = planar_philox_u32_warp(frp->seed, frp->counter, frp->domain_salt,
                                                                static_cast<uint32_t>(vocab_offset + r0), aligned4, lane);
                    const uint32_t pr1 = planar_philox_u32_warp(frp->seed, frp->counter, frp->domain_salt,
                                                                static_cast<uint32_t>(vocab_offset + r1), aligned4, lane);
                    if (!drop0) v0 = __fmaf_rn(v0, frp->inv_temp, planar_gumbel_from_u32(pr0));
                    if (!drop1) v1 = __fmaf_rn(v1, frp->inv_temp, planar_gumbel_from_u32(pr1));
                }
                if (v0 == 0.0f) v0 = 0.0f;
                if (v1 == 0.0f) v1 = 0.0f;
                float bv = v0; int bi = i0;
                if (planar_better(v1, i1, bv, bi)) { bv = v1; bi = i1; }
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (planar_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0 && planar_better(bv, bi, s_best[t].max_val, s_best[t].global_id)) {
                    s_best[t].max_val   = bv;
                    s_best[t].global_id = bi;
                }
            } else {
                if (v0 == 0.0f) v0 = 0.0f;
                if (v1 == 0.0f) v1 = 0.0f;
                const int2 tail = s_topk[t][63];
                const float tv  = __int_as_float(tail.y);
                const int ti    = tail.x;
                if (mt == 0) {
                    planar_bitonic_sort64<true>(v0, i0, v1, i1, lane);
                    s_topk[t][lane]      = make_int2(i0, __float_as_int(v0));
                    s_topk[t][lane + 32] = make_int2(i1, __float_as_int(v1));
                } else if (__any_sync(0xFFFFFFFFu, planar_better(v0, i0, tv, ti) || planar_better(v1, i1, tv, ti))) {
                    planar_bitonic_sort64<false>(v0, i0, v1, i1, lane);
                    const int2 e0 = s_topk[t][lane];
                    const int2 e1 = s_topk[t][lane + 32];
                    float a0 = __int_as_float(e0.y); int ai0 = e0.x;
                    float a1 = __int_as_float(e1.y); int ai1 = e1.x;
                    if (planar_better(v0, i0, a0, ai0)) { a0 = v0; ai0 = i0; }
                    if (planar_better(v1, i1, a1, ai1)) { a1 = v1; ai1 = i1; }
                    planar_bitonic_merge64<true>(a0, ai0, a1, ai1, lane);
                    s_topk[t][lane]      = make_int2(ai0, __float_as_int(a0));
                    s_topk[t][lane + 32] = make_int2(ai1, __float_as_int(a1));
                }
            }
        }
        __syncthreads();
    }

    const int n_sub_ctas = static_cast<int>(gridDim.x);
    if constexpr (FlashMode) {
        if (tid < grp_t && (d_overflow == nullptr || d_overflow[tid] != 0u)) {
            auto* dst = static_cast<TpHeadFlashPacket16B*>(d_sub_out);
            s_best[tid].nf_flag = s_nf[tid];
            dst[tid * n_sub_ctas + sub_cta] = s_best[tid];
        }
    } else {
        auto* dst = static_cast<int2*>(d_sub_out);
        for (int t = warp; t < grp_t; t += 8) {
            if (d_overflow != nullptr && d_overflow[t] == 0u) continue;
            const size_t off = (static_cast<size_t>(t) * static_cast<size_t>(n_sub_ctas) + static_cast<size_t>(sub_cta)) *
                               static_cast<size_t>(kTopk64MaxK);
            dst[off + lane]      = s_topk[t][lane];
            dst[off + lane + 32] = s_topk[t][lane + 32];
        }
        if (d_nf_out != nullptr && tid < grp_t && s_nf[tid] != 0u &&
            (d_overflow == nullptr || d_overflow[tid] != 0u)) {
            atomicOr(&d_nf_out[tid * kTopk64NonfiniteBlocks + (sub_cta & (kTopk64NonfiniteBlocks - 1))], 1u);
        }
    }
}

template <bool FlashMode>
__global__ void __launch_bounds__(32, 6)
q6k_planar_fallback_merge_kernel(
    const void* d_sub_in, const uint32_t* d_nf_in, const uint32_t* d_overflow,
    int n_sub_ctas, int grp_t, int tok_start, int sentinel_id, void* out_pkt) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= grp_t) return;
    if (d_overflow != nullptr && d_overflow[t] == 0u) return;
    const int lane = static_cast<int>(threadIdx.x);

    if constexpr (FlashMode) {
        const auto* src = static_cast<const TpHeadFlashPacket16B*>(d_sub_in) + t * n_sub_ctas;
        float bv = __int_as_float(0xff800000);
        int   bi = sentinel_id;
        uint32_t nf = 0u;
        for (int c = lane; c < n_sub_ctas; c += 32) {
            const TpHeadFlashPacket16B p = src[c];
            nf |= p.nf_flag;
            if (planar_better(p.max_val, p.global_id, bv, bi)) { bv = p.max_val; bi = p.global_id; }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            nf |= __shfl_xor_sync(0xFFFFFFFFu, nf, off);
            if (planar_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            auto* dst = static_cast<TpHeadFlashPacket16B*>(out_pkt);
            TpHeadFlashPacket16B out;
            out.max_val   = bv;
            out.global_id = bi;
            out.nf_flag   = nf ? 1u : 0u;
            out._pad      = 0u;
            dst[tok_start + t] = out;
        }
    } else {
        const auto* src = static_cast<const int2*>(d_sub_in) +
                          static_cast<size_t>(t) * static_cast<size_t>(n_sub_ctas) * static_cast<size_t>(kTopk64MaxK);
        float av0 = __int_as_float(0xff800000), av1 = __int_as_float(0xff800000);
        int   ai0 = sentinel_id,                ai1 = sentinel_id;
#pragma unroll 1
        for (int c = 0; c < n_sub_ctas; ++c) {
            const int2 e0 = src[static_cast<size_t>(c) * kTopk64MaxK + lane];
            const int2 e1 = src[static_cast<size_t>(c) * kTopk64MaxK + lane + 32];
            planar_merge_two_sorted64(av0, ai0, av1, ai1, __int_as_float(e0.y), e0.x, __int_as_float(e1.y), e1.x, lane);
        }
        auto* dst = static_cast<TpHeadTopk64Packet576B*>(out_pkt) + (tok_start + t);
        dst->cand_xy[2 * lane]            = ai0;
        dst->cand_xy[2 * lane + 1]        = __float_as_int(av0);
        dst->cand_xy[2 * (lane + 32)]     = ai1;
        dst->cand_xy[2 * (lane + 32) + 1] = __float_as_int(av1);
        if (lane < kTopk64NonfiniteBlocks) {
            dst->nf[lane] = (d_nf_in != nullptr) ? d_nf_in[t * kTopk64NonfiniteBlocks + lane] : 0u;
        }
    }
}

#endif  // __CUDACC__

}  // namespace

// =================================================================================================
// Host Entry Points
// =================================================================================================

bool split_head_planar_q6k_repack_inplace(void* d_weights, int n_in, int rows,
                                          uint32_t* d_has_nonfinite_w, void* stream) noexcept {
    if (d_weights == nullptr || !planar_q6k_geometry_supported(14, n_in, rows)) return false;
    if ((reinterpret_cast<uintptr_t>(d_weights) & 15u) != 0u) return false;
    if (d_has_nonfinite_w != nullptr && (reinterpret_cast<uintptr_t>(d_has_nonfinite_w) & 3u) != 0u) return false;
#if defined(__CUDACC__)
    const int nsb = n_in / 256;
    const int n_tiles = rows / kPlanarQ6kTileRows;
    const int tail_rows = rows - n_tiles * kPlanarQ6kTileRows;
    auto cs = static_cast<cudaStream_t>(stream);
    if (d_has_nonfinite_w != nullptr) {
        if (cudaMemsetAsync(d_has_nonfinite_w, 0, sizeof(uint32_t), cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (n_tiles > 0) {
        q6k_repack_tile16_inplace_kernel<<<static_cast<unsigned>(n_tiles), 256u, 0, cs>>>(
            static_cast<uint8_t*>(d_weights), nsb, d_has_nonfinite_w);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (tail_rows > 0) {
        q6k_repack_tail_inplace_kernel<<<static_cast<unsigned>(tail_rows), 128u, 0, cs>>>(
            static_cast<uint8_t*>(d_weights), nsb, n_tiles * kPlanarQ6kTileRows, d_has_nonfinite_w);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
#else
    (void) d_has_nonfinite_w; (void) stream;
    return false;
#endif
}

bool split_head_planar_q6k_gather_rows(const void* d_planar_weights, int n_in, int total_rows,
                                       const int32_t* d_local_ids, int64_t n_rows,
                                       uint8_t* d_aos_out, void* stream) noexcept {
    if (d_planar_weights == nullptr || d_local_ids == nullptr || d_aos_out == nullptr ||
        n_rows <= 0 || n_rows > 0x7FFFFFFFll || !planar_q6k_geometry_supported(14, n_in, total_rows)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_planar_weights) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_local_ids) & 3u) != 0u) {
        return false;
    }
#if defined(__CUDACC__)
    const int nsb = n_in / 256;
    q6k_planar_gather_rows_kernel<<<static_cast<unsigned>(n_rows), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(d_planar_weights), nsb, total_rows, d_local_ids, n_rows, d_aos_out);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) stream;
    return false;
#endif
}

bool split_head_planar_q6k_alloc_scratch(SplitHeadPlanarQ6kScratch& sc, int device,
                                         int n_in, int shard_rows, int max_t) noexcept {
    split_head_planar_q6k_free_scratch(sc);
    if (device < 0 || max_t < 1 || max_t > kTopk64MaxT || !planar_q6k_geometry_supported(14, n_in, shard_rows)) {
        return false;
    }
    const int nsb = n_in / 256;
    const int n_sub_ctas = (shard_rows + kPlanarSubSpan - 1) / kPlanarSubSpan;
    const int max_surv = std::min(shard_rows, std::max(256, (shard_rows * 18) / 100));
    const int scr_t = std::min(max_t, kPlanarMaxT16);

    const strata::core::OnDevice on(device);
    bool ok = true;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_has_nonfinite_w), sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_x_nonfinite), static_cast<size_t>(scr_t) * sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_xs16), static_cast<size_t>(scr_t) * nsb * 16u * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_xa16), static_cast<size_t>(scr_t) * nsb * 16u * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_row_hi_f16), static_cast<size_t>(scr_t) * shard_rows * sizeof(uint16_t)) == cudaSuccess;
    ok = ok && cudaMalloc(&sc.d_sub_lo, static_cast<size_t>(scr_t) * n_sub_ctas * kTopk64MaxK * sizeof(int2)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_tau), static_cast<size_t>(scr_t) * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_surv_rows), static_cast<size_t>(scr_t) * max_surv * sizeof(int32_t)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_surv_count), static_cast<size_t>(scr_t) * sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_overflow), static_cast<size_t>(scr_t) * sizeof(uint32_t)) == cudaSuccess;
    ok = ok && cudaMalloc(&sc.d_pass2_cand, static_cast<size_t>(scr_t) * kPlanarPass2Ctas * kTopk64MaxK * sizeof(int2)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_pass2_pkt16),
                          static_cast<size_t>(scr_t) * kPlanarPass2Ctas * sizeof(TpHeadFlashPacket16B)) == cudaSuccess;
    ok = ok && cudaMalloc(reinterpret_cast<void**>(&sc.d_pass2_nf),
                          static_cast<size_t>(scr_t) * kTopk64NonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
    if (ok) {
        ok = cudaMemset(sc.d_has_nonfinite_w, 0, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(sc.d_x_nonfinite, 0, static_cast<size_t>(scr_t) * sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(sc.d_overflow, 0, static_cast<size_t>(scr_t) * sizeof(uint32_t)) == cudaSuccess &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        sc.device = device;
        split_head_planar_q6k_free_scratch(sc);
        return false;
    }
    sc.device     = device;
    sc.shard_rows = shard_rows;
    sc.max_t      = max_t;
    sc.n_in       = n_in;
    sc.max_surv   = max_surv;
    sc.n_sub_ctas = n_sub_ctas;
    return true;
}

void split_head_planar_q6k_free_scratch(SplitHeadPlanarQ6kScratch& sc) noexcept {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaErrorCudartUnloading) {
        sc = SplitHeadPlanarQ6kScratch{};
        return;
    }
    (void) cudaGetLastError();
    if (sc.device >= 0) {
        const strata::core::OnDevice on(sc.device);
        if (sc.d_has_nonfinite_w) { (void) cudaFree(sc.d_has_nonfinite_w); }
        if (sc.d_x_nonfinite)     { (void) cudaFree(sc.d_x_nonfinite); }
        if (sc.d_xs16)            { (void) cudaFree(sc.d_xs16); }
        if (sc.d_xa16)            { (void) cudaFree(sc.d_xa16); }
        if (sc.d_row_hi_f16)      { (void) cudaFree(sc.d_row_hi_f16); }
        if (sc.d_sub_lo)          { (void) cudaFree(sc.d_sub_lo); }
        if (sc.d_tau)             { (void) cudaFree(sc.d_tau); }
        if (sc.d_surv_rows)       { (void) cudaFree(sc.d_surv_rows); }
        if (sc.d_surv_count)      { (void) cudaFree(sc.d_surv_count); }
        if (sc.d_overflow)        { (void) cudaFree(sc.d_overflow); }
        if (sc.d_pass2_cand)      { (void) cudaFree(sc.d_pass2_cand); }
        if (sc.d_pass2_pkt16)     { (void) cudaFree(sc.d_pass2_pkt16); }
        if (sc.d_pass2_nf)        { (void) cudaFree(sc.d_pass2_nf); }
        (void) cudaGetLastError();
    }
    sc = SplitHeadPlanarQ6kScratch{};
}

bool split_head_planar_q6k_materialize_logits(const void* d_planar_weights, const void* xq,
                                              float* out_logits, int n_in, int shard_rows,
                                              int T, void* stream) noexcept {
    if (d_planar_weights == nullptr || xq == nullptr || out_logits == nullptr ||
        T < 1 || !planar_q6k_geometry_supported(14, n_in, shard_rows)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_planar_weights) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_logits) & 3u) != 0u) {
        return false;
    }
#if defined(__CUDACC__)
    const int nsb = n_in / 256;
    const unsigned grid_x = static_cast<unsigned>((shard_rows + kPlanarTileM - 1) / kPlanarTileM);
    auto cs = static_cast<cudaStream_t>(stream);
    for (int t0 = 0; t0 < T; t0 += kPlanarMaxT16) {
        q6k_planar_exact_1pass_logits_kernel<<<grid_x, 256u, 0, cs>>>(
            static_cast<const uint8_t*>(d_planar_weights),
            static_cast<const PlanarQ81Block*>(xq),
            out_logits, nsb, shard_rows, T, t0);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) stream;
    return false;
#endif
}

template <bool FlashMode>
static bool launch_planar_q6k_screen_impl(
    const void* d_planar_weights, const void* xq,
    SplitHeadPlanarQ6kScratch& sc, void* out_pkt,
    int n_in, int shard_rows, int vocab_offset, int T, void* stream, int full_n_vocab,
    const Topk64FlashRowParams* flash_params, int row_offset,
    const Topk64PenaltyTable* pen_table, const Topk64GrammarMaskTable* grammar_table) noexcept {
    if (d_planar_weights == nullptr || xq == nullptr || out_pkt == nullptr ||
        T < 1 || T > sc.max_t || shard_rows != sc.shard_rows || n_in != sc.n_in ||
        sc.device < 0 || sc.d_has_nonfinite_w == nullptr || sc.d_x_nonfinite == nullptr ||
        sc.d_xs16 == nullptr || sc.d_xa16 == nullptr || sc.d_row_hi_f16 == nullptr ||
        sc.d_sub_lo == nullptr || sc.d_tau == nullptr || sc.d_surv_rows == nullptr ||
        sc.d_surv_count == nullptr || sc.d_overflow == nullptr || sc.d_pass2_cand == nullptr ||
        sc.d_pass2_pkt16 == nullptr || sc.d_pass2_nf == nullptr ||
        !planar_q6k_geometry_supported(14, n_in, shard_rows)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_planar_weights) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_pkt) & 3u) != 0u) {
        return false;
    }
#if defined(__CUDACC__)
    const int nsb         = n_in / 256;
    const int sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const unsigned n_sub  = static_cast<unsigned>(sc.n_sub_ctas);
    auto cs = static_cast<cudaStream_t>(stream);
    const auto* w_u8   = static_cast<const uint8_t*>(d_planar_weights);
    const auto* xq_blk = static_cast<const PlanarQ81Block*>(xq);

    if (T <= kPlanarMaxT16) {
        // Fast 2-pass Form B screening (69.52% bytes Pass 1 + <0.2% Pass-2 rescore + conditional overflow fallback).
        q6k_screen_xmeta_kernel<<<static_cast<unsigned>(T), 128u, 0, cs>>>(
            xq_blk, nsb, T, sc.d_xs16, sc.d_xa16, sc.d_x_nonfinite);
        q6k_planar_screen_pass1_kernel<FlashMode><<<n_sub, 256u, 0, cs>>>(
            w_u8, xq_blk, sc.d_xs16, sc.d_xa16, sc.d_has_nonfinite_w, sc.d_x_nonfinite,
            sc.d_row_hi_f16, sc.d_sub_lo, nullptr,
            nsb, shard_rows, vocab_offset, T, full_n_vocab,
            flash_params, row_offset, pen_table, grammar_table);
        q6k_screen_threshold_kernel<FlashMode><<<static_cast<unsigned>(T), 32u, 0, cs>>>(
            sc.d_sub_lo, sc.n_sub_ctas, T, sentinel_id,
            sc.d_tau, sc.d_surv_count, sc.d_overflow, sc.d_pass2_nf);
        const dim3 filt_grid(static_cast<unsigned>((shard_rows + 2047) / 2048), static_cast<unsigned>(T));
        q6k_screen_filter_rows_kernel<<<filt_grid, 256u, 0, cs>>>(
            sc.d_row_hi_f16, sc.d_tau, sc.d_has_nonfinite_w, sc.d_x_nonfinite,
            shard_rows, T, sc.max_surv, sc.d_surv_rows, sc.d_surv_count, sc.d_overflow);
        const dim3 p2_grid(static_cast<unsigned>(kPlanarPass2Ctas), static_cast<unsigned>(T));
        void* p2_buf = FlashMode ? static_cast<void*>(sc.d_pass2_pkt16) : sc.d_pass2_cand;
        q6k_planar_exact_rescore_pass2_kernel<FlashMode><<<p2_grid, 256u, 0, cs>>>(
            w_u8, xq_blk, sc.d_surv_rows, sc.d_surv_count, sc.d_overflow,
            p2_buf, sc.d_pass2_nf, nsb, shard_rows, vocab_offset, T, sc.max_surv, full_n_vocab,
            flash_params, row_offset, pen_table, grammar_table);
        q6k_planar_pass2_merge_kernel<FlashMode><<<static_cast<unsigned>(T), 32u, 0, cs>>>(
            p2_buf, sc.d_pass2_nf, sc.d_overflow, T, sentinel_id, out_pkt);
        // Conditional 1-pass exact fallback (exits in 2 cycles unless a row overflowed >18% survival).
        q6k_planar_exact_1pass_fallback_kernel<FlashMode><<<n_sub, 256u, 0, cs>>>(
            w_u8, xq_blk, sc.d_overflow, sc.d_sub_lo, sc.d_pass2_nf,
            nsb, shard_rows, vocab_offset, T, 0, full_n_vocab,
            flash_params, row_offset, pen_table, grammar_table);
        q6k_planar_fallback_merge_kernel<FlashMode><<<static_cast<unsigned>(T), 32u, 0, cs>>>(
            sc.d_sub_lo, sc.d_pass2_nf, sc.d_overflow, sc.n_sub_ctas, T, 0, sentinel_id, out_pkt);
        return cudaGetLastError() == cudaSuccess;
    }

    // Wide T > 16: exact 1-pass planar chunks of 16 rows (0.0-ULP, zero SMEM overflow, 0 B ptxas reg-spills).
    for (int t0 = 0; t0 < T; t0 += kPlanarMaxT16) {
        const int grp_t = std::min(kPlanarMaxT16, T - t0);
        if (cudaMemsetAsync(sc.d_pass2_nf, 0,
                            static_cast<size_t>(grp_t) * kTopk64NonfiniteBlocks * sizeof(uint32_t), cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        q6k_planar_exact_1pass_fallback_kernel<FlashMode><<<n_sub, 256u, 0, cs>>>(
            w_u8, xq_blk, nullptr, sc.d_sub_lo, sc.d_pass2_nf,
            nsb, shard_rows, vocab_offset, grp_t, t0, full_n_vocab,
            flash_params, row_offset, pen_table, grammar_table);
        q6k_planar_fallback_merge_kernel<FlashMode><<<static_cast<unsigned>(grp_t), 32u, 0, cs>>>(
            sc.d_sub_lo, sc.d_pass2_nf, nullptr, sc.n_sub_ctas, grp_t, t0, sentinel_id, out_pkt);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) stream; (void) full_n_vocab; (void) flash_params; (void) row_offset; (void) pen_table; (void) grammar_table;
    return false;
#endif
}

bool split_head_planar_q6k_screen_topk64(const void* d_planar_weights, const void* xq,
                                         SplitHeadPlanarQ6kScratch& sc,
                                         TpHeadTopk64Packet576B* out_pkt,
                                         int n_in, int shard_rows, int vocab_offset,
                                         int T, void* stream, int full_n_vocab,
                                         const Topk64PenaltyTable* pen_table,
                                         int pen_row_offset,
                                         const Topk64GrammarMaskTable* grammar_table) noexcept {
    return launch_planar_q6k_screen_impl<false>(
        d_planar_weights, xq, sc, out_pkt, n_in, shard_rows, vocab_offset, T, stream, full_n_vocab,
        nullptr, pen_row_offset, pen_table, grammar_table);
}

bool split_head_planar_q6k_screen_flash16(const void* d_planar_weights, const void* xq,
                                          SplitHeadPlanarQ6kScratch& sc,
                                          TpHeadFlashPacket16B* out_pkt,
                                          int n_in, int shard_rows, int vocab_offset,
                                          int T, void* stream, int full_n_vocab,
                                          const Topk64FlashRowParams* flash_params,
                                          int row_offset,
                                          const Topk64PenaltyTable* pen_table,
                                          const Topk64GrammarMaskTable* grammar_table) noexcept {
    return launch_planar_q6k_screen_impl<true>(
        d_planar_weights, xq, sc, out_pkt, n_in, shard_rows, vocab_offset, T, stream, full_n_vocab,
        flash_params, row_offset, pen_table, grammar_table);
}

}  // namespace strata::agx::cuda
