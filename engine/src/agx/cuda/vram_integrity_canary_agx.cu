// src/agx/cuda/vram_integrity_canary_agx.cu - Layer 1 & Layer 2 Non-ECC VRAM Integrity Kernels.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (zero -use_fast_math so
// IEEE-754 non-finite bit tests are exact; zero STACK and zero ptxas local reg-spills on sm_86 and sm_89):
//   1. vram_crc32_slabs_batch_kernel:
//      Vectorized uint4 (128-bit) coalesced warp-reduced GPU IEEE 802.3 CRC-32 across all registered
//      dense/LoRA weight slabs in ONE batched launch (< 0.4 ms on Ada/Ampere).
//   2. vram_canary_page_init_kernel / vram_canary_page_verify_kernel:
//      4 MiB per-GPU walking-bit / checkerboard / March canary page initializer and verifier
//      computing exact IEEE-CRC32 + exact XOR diff bitmask + first corrupted word index.
//   3. vram_stage_nonfinite_scan_kernel:
//      CUDA-Graph-capturable vectorized float4 IEEE-754 NaN/Inf detector across pipeline stage
//      hidden/logit outputs writing 16 mapped pinned words (zero atomics, zero prior reset).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/vram_integrity_canary.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ uint32_t canary_pattern_word_dev(uint32_t word_idx, uint32_t total_words,
                                                            uint32_t seed_salt) noexcept {
    const uint32_t q = total_words >> 2;
    const uint32_t zone = (q > 0u) ? (word_idx / q) : 0u;
    if (zone == 0u) {
        return ((word_idx & 1u) == 0u) ? 0xAA55AA55u : 0x55AA55AAu;
    }
    if (zone == 1u) {
        return ((word_idx & 1u) == 0u) ? 0x55AA55AAu : 0xAA55AA55u;
    }
    if (zone == 2u) {
        const uint32_t bit = 1u << ((word_idx >> 1) & 31u);
        return ((word_idx & 1u) == 0u) ? bit : ~bit;
    }
    const uint32_t mix = (0xA5A55A5Au ^ (word_idx * 0x9E3779B9u) ^ seed_salt);
    const uint32_t rot = word_idx & 31u;
    return (rot == 0u) ? mix : ((mix << rot) | (mix >> (32u - rot)));
}

__device__ __forceinline__ uint32_t crc32_step_u32_smem(uint32_t c, uint32_t w,
                                                        const uint32_t* __restrict__ s_tab) noexcept {
    c = (c >> 8) ^ s_tab[(c ^ (w & 0xFFu)) & 0xFFu];
    c = (c >> 8) ^ s_tab[(c ^ ((w >> 8) & 0xFFu)) & 0xFFu];
    c = (c >> 8) ^ s_tab[(c ^ ((w >> 16) & 0xFFu)) & 0xFFu];
    c = (c >> 8) ^ s_tab[(c ^ (w >> 24)) & 0xFFu];
    return c;
}

__device__ __forceinline__ uint32_t crc32_step_uint4_smem(uint32_t c, uint4 v,
                                                          const uint32_t* __restrict__ s_tab) noexcept {
    c = crc32_step_u32_smem(c, v.x, s_tab);
    c = crc32_step_u32_smem(c, v.y, s_tab);
    c = crc32_step_u32_smem(c, v.z, s_tab);
    c = crc32_step_u32_smem(c, v.w, s_tab);
    return c;
}

__device__ __forceinline__ uint32_t crc32_mul_m4080_smem(uint32_t acc,
                                                         const uint32_t s_m4080[4][256]) noexcept {
    return s_m4080[0][acc & 0xFFu]
         ^ s_m4080[1][(acc >> 8) & 0xFFu]
         ^ s_m4080[2][(acc >> 16) & 0xFFu]
         ^ s_m4080[3][acc >> 24];
}

__device__ __forceinline__ uint32_t gf2_mat_vec_smem(const uint32_t* __restrict__ mat32, uint32_t v) noexcept {
    uint32_t sum = 0u;
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
        sum ^= (0u - (v & 1u)) & mat32[i];
        v >>= 1;
    }
    return sum;
}

// Warp-level + block-level GF(2) reduction of 256 per-thread raw CRCs (each covering 16B stride within 4096B tiles)
// into ONE exact contiguous raw IEEE-CRC32 for the entire CTA tile range.
__device__ __forceinline__ uint32_t cta_reduce_crc32_4096(uint32_t acc,
                                                          const uint32_t s_pow_mat[8][32],
                                                          uint32_t s_warp_crc[8]) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 5-stage warp tree combine over 32 lanes (distances 16, 32, 64, 128, 256 bytes)
    {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        acc = gf2_mat_vec_smem(s_pow_mat[0], acc) ^ other;
    }
    {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc = gf2_mat_vec_smem(s_pow_mat[1], acc) ^ other;
    }
    {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc = gf2_mat_vec_smem(s_pow_mat[2], acc) ^ other;
    }
    {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, acc, 8);
        acc = gf2_mat_vec_smem(s_pow_mat[3], acc) ^ other;
    }
    {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, acc, 16);
        acc = gf2_mat_vec_smem(s_pow_mat[4], acc) ^ other;
    }

    if (lane == 0) {
        s_warp_crc[warp] = acc;
    }
    __syncthreads();

    uint32_t out = 0u;
    if (warp == 0) {
        uint32_t wv = (lane < 8) ? s_warp_crc[lane] : 0u;
        {
            const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, wv, 1);
            wv = gf2_mat_vec_smem(s_pow_mat[5], wv) ^ other;
        }
        {
            const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, wv, 2);
            wv = gf2_mat_vec_smem(s_pow_mat[6], wv) ^ other;
        }
        {
            const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, wv, 4);
            wv = gf2_mat_vec_smem(s_pow_mat[7], wv) ^ other;
        }
        out = wv;
    }
    return out;
}

// =================================================================================================
// Kernel 1: Batched Vectorized uint4 Warp-Reduced GPU IEEE-CRC32 across Immutable Weight Slabs
// =================================================================================================
__global__ void __launch_bounds__(256, 4)
vram_crc32_slabs_batch_kernel(const VramCtaSlabWork* __restrict__ works,
                              int n_works,
                              const VramCrc32Tables* __restrict__ tables,
                              uint32_t* __restrict__ out_partials) {
    const int wid = static_cast<int>(blockIdx.x);
    if (wid >= n_works) return;

    __shared__ uint32_t s_crc_tab[256];
    __shared__ uint32_t s_m4080[4][256];
    __shared__ uint32_t s_pow_mat[8][32];
    __shared__ uint32_t s_warp_crc[8];

    const int tid = static_cast<int>(threadIdx.x);
    s_crc_tab[tid] = tables->crc_tab[tid];
    s_m4080[0][tid] = tables->m4080[0][tid];
    s_m4080[1][tid] = tables->m4080[1][tid];
    s_m4080[2][tid] = tables->m4080[2][tid];
    s_m4080[3][tid] = tables->m4080[3][tid];
    s_pow_mat[tid >> 5][tid & 31] = tables->pow_mat[tid >> 5][tid & 31];
    __syncthreads();

    const VramCtaSlabWork w = works[wid];
    if (w.mode == 0u) {
        uint32_t acc = 0u;
        const uint8_t* const base = w.ptr;
        const uint64_t t0 = w.len_or_t0;
        const uint64_t t1 = w.tile_end;
        for (uint64_t tile = t0; tile < t1; ++tile) {
            const uint4 v = reinterpret_cast<const uint4*>(base + (tile << 12))[tid];
            acc = crc32_mul_m4080_smem(acc, s_m4080);
            acc = crc32_step_uint4_smem(acc, v, s_crc_tab);
        }
        const uint32_t cta_crc = cta_reduce_crc32_4096(acc, s_pow_mat, s_warp_crc);
        if (tid == 0) {
            out_partials[w.slot_idx] = cta_crc;
        }
    } else {
        // Mode 1: scalar head (0..15 B) or tail (0..4095 B) exact byte slice
        if (tid == 0) {
            uint32_t c = 0u;
            const uint8_t* const p = w.ptr;
            const uint64_t n = w.len_or_t0;
            for (uint64_t i = 0; i < n; ++i) {
                c = (c >> 8) ^ s_crc_tab[(c ^ static_cast<uint32_t>(p[i])) & 0xFFu];
            }
            out_partials[w.slot_idx] = c;
        }
    }
}

// =================================================================================================
// Kernel 2: 4 MiB Per-GPU Walking-Bit / Checkerboard / March Canary Page Initializer
// =================================================================================================
__global__ void __launch_bounds__(256, 4)
vram_canary_page_init_kernel(uint4* __restrict__ page_u4, uint32_t total_u4, uint32_t seed_salt) {
    const uint32_t total_words = total_u4 << 2;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_u4; idx += stride) {
        const uint32_t w0 = idx << 2;
        uint4 v;
        v.x = canary_pattern_word_dev(w0 + 0u, total_words, seed_salt);
        v.y = canary_pattern_word_dev(w0 + 1u, total_words, seed_salt);
        v.z = canary_pattern_word_dev(w0 + 2u, total_words, seed_salt);
        v.w = canary_pattern_word_dev(w0 + 3u, total_words, seed_salt);
        page_u4[idx] = v;
    }
}

// =================================================================================================
// Kernel 3: 4 MiB Canary Page Simultaneous IEEE-CRC32 + Bit-Exact Pattern / XOR-Mask Verifier
// =================================================================================================
__global__ void __launch_bounds__(256, 4)
vram_canary_page_verify_kernel(const uint8_t* __restrict__ page_bytes,
                               uint32_t total_tiles,
                               uint32_t seed_salt,
                               const VramCrc32Tables* __restrict__ tables,
                               uint32_t* __restrict__ out_partials,
                               VramCanaryPageCheck* __restrict__ out_checks) {
    __shared__ uint32_t s_crc_tab[256];
    __shared__ uint32_t s_m4080[4][256];
    __shared__ uint32_t s_pow_mat[8][32];
    __shared__ uint32_t s_warp_crc[8];

    const int tid = static_cast<int>(threadIdx.x);
    s_crc_tab[tid] = tables->crc_tab[tid];
    s_m4080[0][tid] = tables->m4080[0][tid];
    s_m4080[1][tid] = tables->m4080[1][tid];
    s_m4080[2][tid] = tables->m4080[2][tid];
    s_m4080[3][tid] = tables->m4080[3][tid];
    s_pow_mat[tid >> 5][tid & 31] = tables->pow_mat[tid >> 5][tid & 31];
    __syncthreads();

    const uint32_t n_ctas = gridDim.x;
    const uint32_t b = blockIdx.x;
    const uint32_t t0 = (total_tiles * b) / n_ctas;
    const uint32_t t1 = (total_tiles * (b + 1u)) / n_ctas;
    const uint32_t total_words = total_tiles * 1024u;

    uint32_t acc = 0u;
    uint32_t local_bad_words = 0u;
    uint32_t local_xor_mask = 0u;
    uint32_t local_first_idx = 0xFFFFFFFFu;
    uint32_t local_exp_word = 0u;
    uint32_t local_act_word = 0u;

    for (uint32_t tile = t0; tile < t1; ++tile) {
        const uint4 v = reinterpret_cast<const uint4*>(page_bytes + (static_cast<size_t>(tile) << 12))[tid];
        acc = crc32_mul_m4080_smem(acc, s_m4080);
        acc = crc32_step_uint4_smem(acc, v, s_crc_tab);

        const uint32_t w0 = tile * 1024u + static_cast<uint32_t>(tid) * 4u;
        const uint32_t e0 = canary_pattern_word_dev(w0 + 0u, total_words, seed_salt);
        const uint32_t e1 = canary_pattern_word_dev(w0 + 1u, total_words, seed_salt);
        const uint32_t e2 = canary_pattern_word_dev(w0 + 2u, total_words, seed_salt);
        const uint32_t e3 = canary_pattern_word_dev(w0 + 3u, total_words, seed_salt);

        const uint32_t d0 = v.x ^ e0;
        const uint32_t d1 = v.y ^ e1;
        const uint32_t d2 = v.z ^ e2;
        const uint32_t d3 = v.w ^ e3;
        if ((d0 | d1 | d2 | d3) != 0u) {
            if (d0 != 0u) {
                ++local_bad_words;
                local_xor_mask |= d0;
                if (w0 + 0u < local_first_idx) { local_first_idx = w0 + 0u; local_exp_word = e0; local_act_word = v.x; }
            }
            if (d1 != 0u) {
                ++local_bad_words;
                local_xor_mask |= d1;
                if (w0 + 1u < local_first_idx) { local_first_idx = w0 + 1u; local_exp_word = e1; local_act_word = v.y; }
            }
            if (d2 != 0u) {
                ++local_bad_words;
                local_xor_mask |= d2;
                if (w0 + 2u < local_first_idx) { local_first_idx = w0 + 2u; local_exp_word = e2; local_act_word = v.z; }
            }
            if (d3 != 0u) {
                ++local_bad_words;
                local_xor_mask |= d3;
                if (w0 + 3u < local_first_idx) { local_first_idx = w0 + 3u; local_exp_word = e3; local_act_word = v.w; }
            }
        }
    }

    const uint32_t cta_crc = cta_reduce_crc32_4096(acc, s_pow_mat, s_warp_crc);
    if (tid == 0) {
        out_partials[b] = cta_crc;
    }

    // Fast path: 0 corrupted words in this CTA -> single non-atomic per-CTA write (zero PCIe atomics).
    if (__syncthreads_or(local_bad_words != 0u) == 0) {
        if (tid == 0) {
            out_checks[b].corrupt_words      = 0u;
            out_checks[b].word_xor_diff_mask = 0u;
            out_checks[b].first_bad_word_idx = 0xFFFFFFFFu;
            out_checks[b].expected_word      = 0u;
            out_checks[b].actual_word        = 0u;
        }
        return;
    }

    // Fault path: per-CTA warp + SMEM reduction writing non-atomically to out_checks[b].
    // Zero device-scope atomics on host-mapped pinned memory (safe even when HostNativeAtomicSupported==0)
    // and zero WAW races on expected_word/actual_word; host folds <= 64 CTA entries cleanly.
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_bad_words += __shfl_down_sync(0xFFFFFFFFu, local_bad_words, off);
        local_xor_mask  |= __shfl_down_sync(0xFFFFFFFFu, local_xor_mask, off);
        const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, local_first_idx, off);
        const uint32_t o_exp = __shfl_down_sync(0xFFFFFFFFu, local_exp_word, off);
        const uint32_t o_act = __shfl_down_sync(0xFFFFFFFFu, local_act_word, off);
        if (o_idx < local_first_idx) {
            local_first_idx = o_idx;
            local_exp_word  = o_exp;
            local_act_word  = o_act;
        }
    }

    __shared__ uint32_t s_bad[8];
    __shared__ uint32_t s_xor[8];
    __shared__ uint32_t s_idx[8];
    __shared__ uint32_t s_exp[8];
    __shared__ uint32_t s_act[8];
    if (lane == 0) {
        s_bad[warp] = local_bad_words;
        s_xor[warp] = local_xor_mask;
        s_idx[warp] = local_first_idx;
        s_exp[warp] = local_exp_word;
        s_act[warp] = local_act_word;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t w_bad = (lane < 8) ? s_bad[lane] : 0u;
        uint32_t w_xor = (lane < 8) ? s_xor[lane] : 0u;
        uint32_t w_idx = (lane < 8) ? s_idx[lane] : 0xFFFFFFFFu;
        uint32_t w_exp = (lane < 8) ? s_exp[lane] : 0u;
        uint32_t w_act = (lane < 8) ? s_act[lane] : 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            w_bad += __shfl_down_sync(0xFFFFFFFFu, w_bad, off);
            w_xor |= __shfl_down_sync(0xFFFFFFFFu, w_xor, off);
            const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, w_idx, off);
            const uint32_t o_exp = __shfl_down_sync(0xFFFFFFFFu, w_exp, off);
            const uint32_t o_act = __shfl_down_sync(0xFFFFFFFFu, w_act, off);
            if (o_idx < w_idx) {
                w_idx = o_idx;
                w_exp = o_exp;
                w_act = o_act;
            }
        }
        if (lane == 0) {
            out_checks[b].corrupt_words      = w_bad;
            out_checks[b].word_xor_diff_mask = w_xor;
            out_checks[b].first_bad_word_idx = w_idx;
            out_checks[b].expected_word      = w_exp;
            out_checks[b].actual_word        = w_act;
        }
    }
}

// =================================================================================================
// Kernel 4: Layer-2 Fast Vectorized float4 IEEE-754 Non-Finite (NaN/Inf) Stage Output Scanner
// =================================================================================================
__device__ __forceinline__ void check_f32_nf(float fv, uint32_t idx,
                                             uint32_t& nan_cnt, uint32_t& inf_cnt,
                                             uint32_t& first_bad) noexcept {
    const uint32_t bits = __float_as_uint(fv);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            ++nan_cnt;
        } else {
            ++inf_cnt;
        }
        if (idx < first_bad) first_bad = idx;
    }
}

// Grid: (kVramStageNfBlocks=16, 1), Block: 256 threads.
// Unconditionally writes all 16 output entries -> zero prior reset, zero atomics, 100% CUDA Graph safe.
__global__ void __launch_bounds__(256, 4)
vram_stage_nonfinite_scan_kernel(const float* __restrict__ buf_a, uint32_t n_a,
                                 const float* __restrict__ buf_b, uint32_t n_b,
                                 VramStageNfBlockOut* __restrict__ out_blocks) {
    const uint32_t b = blockIdx.x;
    const uint32_t n_blocks = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    uint32_t nan_cnt = 0u;
    uint32_t inf_cnt = 0u;
    uint32_t first_bad = 0xFFFFFFFFu;

    if (buf_a != nullptr && n_a > 0u) {
        const uint32_t n4 = n_a >> 2;
        const uint32_t lo4 = static_cast<uint32_t>((static_cast<uint64_t>(n4) * b) / n_blocks);
        const uint32_t hi4 = static_cast<uint32_t>((static_cast<uint64_t>(n4) * (b + 1u)) / n_blocks);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(buf_a) & 15u) == 0u;
        if (aligned16) {
            const float4* const p4 = reinterpret_cast<const float4*>(buf_a);
            for (uint32_t i = lo4 + tid; i < hi4; i += blockDim.x) {
                const float4 v = p4[i];
                const uint32_t base_i = i << 2;
                check_f32_nf(v.x, base_i + 0u, nan_cnt, inf_cnt, first_bad);
                check_f32_nf(v.y, base_i + 1u, nan_cnt, inf_cnt, first_bad);
                check_f32_nf(v.z, base_i + 2u, nan_cnt, inf_cnt, first_bad);
                check_f32_nf(v.w, base_i + 3u, nan_cnt, inf_cnt, first_bad);
            }
        } else {
            const uint32_t lo = lo4 << 2;
            const uint32_t hi = hi4 << 2;
            for (uint32_t i = lo + tid; i < hi; i += blockDim.x) {
                check_f32_nf(buf_a[i], i, nan_cnt, inf_cnt, first_bad);
            }
        }
        if (b == n_blocks - 1u) {
            const uint32_t tail0 = n4 << 2;
            for (uint32_t i = tail0 + tid; i < n_a; i += blockDim.x) {
                check_f32_nf(buf_a[i], i, nan_cnt, inf_cnt, first_bad);
            }
        }
    }

    if (buf_b != nullptr && n_b > 0u) {
        const uint32_t n4 = n_b >> 2;
        const uint32_t lo4 = static_cast<uint32_t>((static_cast<uint64_t>(n4) * b) / n_blocks);
        const uint32_t hi4 = static_cast<uint32_t>((static_cast<uint64_t>(n4) * (b + 1u)) / n_blocks);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(buf_b) & 15u) == 0u;
        if (aligned16) {
            const float4* const p4 = reinterpret_cast<const float4*>(buf_b);
            for (uint32_t i = lo4 + tid; i < hi4; i += blockDim.x) {
                const float4 v = p4[i];
                const uint32_t base_i = n_a + (i << 2);
                check_f32_nf(v.x, base_i + 0u, nan_cnt, inf_cnt, first_bad);
                check_f32_nf(v.y, base_i + 1u, nan_cnt, inf_cnt, first_bad);
                check_f32_nf(v.z, base_i + 2u, nan_cnt, inf_cnt, first_bad);
                check_f32_nf(v.w, base_i + 3u, nan_cnt, inf_cnt, first_bad);
            }
        } else {
            const uint32_t lo = lo4 << 2;
            const uint32_t hi = hi4 << 2;
            for (uint32_t i = lo + tid; i < hi; i += blockDim.x) {
                check_f32_nf(buf_b[i], n_a + i, nan_cnt, inf_cnt, first_bad);
            }
        }
        if (b == n_blocks - 1u) {
            const uint32_t tail0 = n4 << 2;
            for (uint32_t i = tail0 + tid; i < n_b; i += blockDim.x) {
                check_f32_nf(buf_b[i], n_a + i, nan_cnt, inf_cnt, first_bad);
            }
        }
    }

    // Fast path: all finite -> single word pair write with zero warp/shared work.
    if (__syncthreads_or((nan_cnt | inf_cnt) != 0u) == 0) {
        if (tid == 0u) {
            out_blocks[b].counts_and_flags = 0u;
            out_blocks[b].first_bad_idx = 0xFFFFFFFFu;
        }
        return;
    }

    // Warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nan_cnt += __shfl_down_sync(0xFFFFFFFFu, nan_cnt, off);
        inf_cnt += __shfl_down_sync(0xFFFFFFFFu, inf_cnt, off);
        const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, first_bad, off);
        if (o_idx < first_bad) first_bad = o_idx;
    }

    __shared__ uint32_t s_nan[8];
    __shared__ uint32_t s_inf[8];
    __shared__ uint32_t s_idx[8];
    if (lane == 0u) {
        s_nan[warp] = nan_cnt;
        s_inf[warp] = inf_cnt;
        s_idx[warp] = first_bad;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wn = (lane < 8u) ? s_nan[lane] : 0u;
        uint32_t wi = (lane < 8u) ? s_inf[lane] : 0u;
        uint32_t wx = (lane < 8u) ? s_idx[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wn += __shfl_down_sync(0xFFFFFFFFu, wn, off);
            wi += __shfl_down_sync(0xFFFFFFFFu, wi, off);
            const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, wx, off);
            if (o_idx < wx) wx = o_idx;
        }
        if (lane == 0u) {
            const uint32_t sat_n = (wn > 0x7FFFu) ? 0x7FFFu : wn;
            const uint32_t sat_i = (wi > 0x7FFFu) ? 0x7FFFu : wi;
            const uint32_t flags = ((wn > 0u) ? 1u : 0u) | ((wi > 0u) ? 2u : 0u) |
                                   (sat_n << 2) | (sat_i << 17);
            out_blocks[b].counts_and_flags = flags;
            out_blocks[b].first_bad_idx = wx;
        }
    }
}

}  // namespace

// =================================================================================================
// Host Launch Wrappers
// =================================================================================================

bool vram_crc32_slabs_batch_agx(const VramCtaSlabWork* d_works, int n_works,
                                const VramCrc32Tables* d_tables, uint32_t* m_partials,
                                void* stream) noexcept {
    if (d_works == nullptr || d_tables == nullptr || m_partials == nullptr || n_works <= 0) {
        return false;
    }
    vram_crc32_slabs_batch_kernel<<<static_cast<unsigned>(n_works), 256u, 0u, static_cast<cudaStream_t>(stream)>>>(
        d_works, n_works, d_tables, m_partials);
    return cudaGetLastError() == cudaSuccess;
}

bool vram_canary_page_init_agx(void* d_page, size_t page_bytes, uint32_t seed_salt, void* stream) noexcept {
    if (d_page == nullptr || (reinterpret_cast<uintptr_t>(d_page) & 15u) != 0u ||
        page_bytes < 4096u || (page_bytes & 4095u) != 0u) return false;
    const uint32_t total_u4 = static_cast<uint32_t>(page_bytes >> 4);
    const unsigned grid = (total_u4 + 255u) / 256u;
    const unsigned capped_grid = (grid > 512u) ? 512u : grid;
    vram_canary_page_init_kernel<<<capped_grid, 256u, 0u, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint4*>(d_page), total_u4, seed_salt);
    return cudaGetLastError() == cudaSuccess;
}

bool vram_canary_page_verify_agx(const void* d_page, size_t page_bytes, uint32_t seed_salt,
                                 const VramCrc32Tables* d_tables, uint32_t* m_partials,
                                 int n_ctas, VramCanaryPageCheck* m_check, void* stream) noexcept {
    if (d_page == nullptr || (reinterpret_cast<uintptr_t>(d_page) & 15u) != 0u ||
        d_tables == nullptr || m_partials == nullptr || m_check == nullptr) return false;
    if (page_bytes < 4096u || (page_bytes & 4095u) != 0u || n_ctas <= 0) return false;
    const uint32_t total_tiles = static_cast<uint32_t>(page_bytes >> 12);
    const uint32_t eff_ctas = (static_cast<uint32_t>(n_ctas) > total_tiles) ? total_tiles : static_cast<uint32_t>(n_ctas);
    vram_canary_page_verify_kernel<<<eff_ctas, 256u, 0u, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(d_page), total_tiles, seed_salt, d_tables, m_partials, m_check);
    return cudaGetLastError() == cudaSuccess;
}

bool vram_stage_nonfinite_scan_agx(const float* d_buf_a, uint32_t n_a,
                                   const float* d_buf_b, uint32_t n_b,
                                   VramStageNfBlockOut* m_out_blocks, void* stream) noexcept {
    if (m_out_blocks == nullptr || (n_a == 0u && n_b == 0u)) return false;
    vram_stage_nonfinite_scan_kernel<<<kVramStageNfBlocks, 256u, 0u, static_cast<cudaStream_t>(stream)>>>(
        d_buf_a, n_a, d_buf_b, n_b, m_out_blocks);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
