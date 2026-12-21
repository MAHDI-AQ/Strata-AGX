// src/kernels/cuda/dense_bm64_topk64.cuh - Zero-DRAM Split-Head BM=64 cp.async Top-64 Epilogue (Q6_K & Q5_K, sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside namespace strata::kernels in dense_i8_tc.cu under #ifdef STRATA_Q4_OPT.
// Eliminates full-vocab FP32 logits DRAM write+read (y = nullptr) on split-head decode verify
// by fusing per-subblock Warp Bitonic Top-64 reduction directly into the BM=64 cp.async.cg INT8 TC
// Q6_K (IQ3_XXS head) and Q5_K (Q3_K_XXS head) epilogues, followed by an L2-resident 8-way warp merge
// per kDistSplitBlockSpan = 4096 vocab block into [T, nb_half, k_stride] int2 (global_vocab_id, float_bits):
//   - 0-ULP bit-exact vs BM=64 FP32 logits + sample_dist_split_part_slots (incl. ties, -0/+0, NaN, +Inf, -Inf)
//   - P = 8 sub-blocks/4096-span (512 rows = 8 x BM=64 tiles/CTA -> 248 CTAs on 124,160 half-vocab = 96.9% 1-wave
//     on 128-SM sm_89 and full saturation on 82-SM sm_86; <= 1.5 MiB L2-resident sub_cand at T=12)
//   - PreferredSharedMemoryCarveout = 100 configured once per device outside capture (2-3 CTAs/SM, 0 spills sm_86/sm_89)
//   - Optional nf_half [T * 16] uint32_t matches logits_nonfinite_rows (graph-capturable on VRAM & mapped host memory)
#pragma once

#ifdef STRATA_Q4_OPT

#if !defined(__HIPCC__)

namespace {

constexpr int kTopk64BlockSpan = 4096;
constexpr int kTopk64SubParts = 8;        // 8 CTAs per 4096-row span -> 512 rows = 8 x BM=64 tiles per CTA
constexpr int kTopk64TilesPerSub = 8;     // 8 * 64 = 512 rows per sub-block
constexpr int kTopk64SubSpan = 512;
constexpr int kTopk64MaxK = 64;
constexpr int kTopk64MaxBlocks = 64;
constexpr int kTopk64MaxT = 16;
constexpr int kTopk64NonfiniteBlocks = 16;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Exact strict total order matching sampler_dist_split_part_slots_kernel (sampler.cu:461):
// higher FP32 logit wins; ties broken by smaller global vocab id. Inputs are pre-sanitized (no NaN).
__device__ __forceinline__ bool topk64_better(float av, int ai, float bv, int bi) {
    return (av > bv) || ((av == bv) && (ai < bi));
}

__device__ __forceinline__ void topk64_cas(float& v, int& id, int xor_mask, bool keep_better) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, xor_mask);
    const int oi = __shfl_xor_sync(0xFFFFFFFFu, id, xor_mask);
    const bool take = keep_better ? topk64_better(ov, oi, v, id) : topk64_better(v, id, ov, oi);
    if (take) {
        v = ov;
        id = oi;
    }
}

// 6-stage bitonic merge of a 64-element bitonic sequence distributed across 1 warp:
//   index lane      -> (v0, i0)
//   index lane + 32 -> (v1, i1)
// Output is sorted DESCENDING if Desc == true (idx 0 = best), ASCENDING if Desc == false (idx 0 = worst).
template <bool Desc>
__device__ __forceinline__ void warp_bitonic_merge64(float& v0, int& i0, float& v1, int& i1, int lane) {
    const bool swap32 = Desc ? topk64_better(v1, i1, v0, i0) : topk64_better(v0, i0, v1, i1);
    if (swap32) {
        const float tv = v0; v0 = v1; v1 = tv;
        const int ti = i0; i0 = i1; i1 = ti;
    }
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const bool keep_better = Desc ? ((lane & j) == 0) : ((lane & j) != 0);
        topk64_cas(v0, i0, j, keep_better);
        topk64_cas(v1, i1, j, keep_better);
    }
}

// Full 64-element in-register warp bitonic sort (0 SMEM bank conflicts, 0 spills).
template <bool Desc>
__device__ __forceinline__ void warp_bitonic_sort64(float& v0, int& i0, float& v1, int& i1, int lane) {
#pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool dir_desc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            const bool keep_better = (dir_desc == ((lane & j) == 0));
            topk64_cas(v0, i0, j, keep_better);
            topk64_cas(v1, i1, j, keep_better);
        }
    }
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        const bool lo_in_pair = ((lane & j) == 0);
        topk64_cas(v0, i0, j, lo_in_pair);
        topk64_cas(v1, i1, j, !lo_in_pair);
    }
    warp_bitonic_merge64<Desc>(v0, i0, v1, i1, lane);
}

// Exact transcription of sampler.cu:apply_penalties (`llama_sampler_penalties_apply`):
// repeat multiplies non-positive logits and divides positive ones; presence is boolean (count > 0).
__device__ __forceinline__ float topk64_apply_penalties(
    float logit, int count, float penalty_repeat, float penalty_freq, float penalty_present) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= penalty_repeat;
    else               logit /= penalty_repeat;
    logit -= (float) count * penalty_freq + (count > 0 ? 1.0f : 0.0f) * penalty_present;
    return logit;
}

// Build a block-local 512-bit/token membership bitmap in SMEM (`BN * 64` bytes) for this CTA's
// 512-row vocab span `[sub_start_global, sub_start_global + 512)`. Zero SMEM/global overhead when
// `pen_table == nullptr || pen_table->active_mask == 0u`.
template <int BN>
__device__ __forceinline__ void topk64_load_pen_bitmap(
    const Topk64PenaltyTable* __restrict__ pen_table,
    int pen_row_offset, int T, int sub_start_global,
    int tid, int warp, int lane,
    uint32_t (&s_pen_bits)[BN][16], uint32_t& s_pen_hit_mask) {
    if (pen_table == nullptr) return;
    const uint32_t amask = pen_table->active_mask;
    if (tid == 0) s_pen_hit_mask = 0u;
    if (amask != 0u) {
        for (int i = tid; i < BN * 16; i += 256) {
            s_pen_bits[i >> 4][i & 15] = 0u;
        }
        __syncthreads();
        for (int t = warp; t < T; t += 8) {
            const int ridx = pen_row_offset + t;
            if (ridx < 0 || ridx >= kTopk64MaxPenRows || ((amask & (1u << ridx)) == 0u)) continue;
            const Topk64PenaltyRow& pr = pen_table->rows[ridx];
            const int n = min(pr.n_entries, kTopk64MaxPenEntries);
            uint32_t hit = 0u;
            if (lane < n) {
                const int tok = pr.tok_id[lane];
                if (tok >= sub_start_global && (tok - sub_start_global) < kTopk64SubSpan) {
                    const int loc = tok - sub_start_global;
                    atomicOr(&s_pen_bits[t][loc >> 5], 1u << (loc & 31));
                    hit = 1u;
                }
            }
            if (lane + 32 < n) {
                const int tok = pr.tok_id[lane + 32];
                if (tok >= sub_start_global && (tok - sub_start_global) < kTopk64SubSpan) {
                    const int loc = tok - sub_start_global;
                    atomicOr(&s_pen_bits[t][loc >> 5], 1u << (loc & 31));
                    hit = 1u;
                }
            }
            if (__any_sync(0xFFFFFFFFu, hit != 0u) && lane == 0) {
                atomicOr(&s_pen_hit_mask, 1u << t);
            }
        }
    }
    __syncthreads();
}

// Merge 64 newly computed FP32 logits (tile [m0, m0 + 64)) into the warp's running descending Top-64 list
// in `s_topk_row[64]`, while accumulating exact non-finite detection (NaN, +Inf, -Inf) on RAW logits into `nf_acc`
// and applying exact sampler.cu penalties (when `pen_row != nullptr`) right before the Warp Bitonic Sort.
__device__ __forceinline__ void warp_update_topk64(
    int2* __restrict__ s_topk_row,
    const float* __restrict__ s_tile_y_row,
    uint32_t& nf_acc,
    int m0, int half_rows, int vocab_offset, int sentinel_id,
    bool first_tile, int lane,
    const Topk64PenaltyRow* __restrict__ pen_row,
    const uint32_t* __restrict__ s_pen_bits_row,
    int mt) {
    const int r0 = m0 + lane;
    const int r1 = r0 + 32;
    const bool ok0 = r0 < half_rows;
    const bool ok1 = r1 < half_rows;
    float v0 = ok0 ? s_tile_y_row[lane] : __int_as_float(0xff800000);
    float v1 = ok1 ? s_tile_y_row[lane + 32] : __int_as_float(0xff800000);

    // Exact IEEE-754 exponent-all-ones test on RAW logits matching logits_nonfinite_rows (NaN, +Inf, -Inf).
    const uint32_t raw_u0 = __float_as_uint(v0);
    const uint32_t raw_u1 = __float_as_uint(v1);
    const int bad = (ok0 && ((raw_u0 & 0x7f800000u) == 0x7f800000u)) ||
                    (ok1 && ((raw_u1 & 0x7f800000u) == 0x7f800000u));
    if (__any_sync(0xFFFFFFFFu, bad)) nf_acc = 1u;

    // Apply repeat/frequency/presence penalties 0-ULP identically to sampler.cu before sorting.
    if (__builtin_expect(pen_row != nullptr, 0)) {
        const uint32_t w0 = s_pen_bits_row[mt * 2];
        const uint32_t w1 = s_pen_bits_row[mt * 2 + 1];
        if ((w0 | w1) != 0u) {
            const int n_pen = min(pen_row->n_entries, kTopk64MaxPenEntries);
            if (ok0 && ((w0 >> lane) & 1u)) {
                const int gid0 = vocab_offset + r0;
                int cnt = 0;
                for (int e = 0; e < n_pen; ++e) {
                    if (pen_row->tok_id[e] == gid0) { cnt = (int) pen_row->count[e]; break; }
                }
                v0 = topk64_apply_penalties(v0, cnt, pen_row->penalty_repeat,
                                            pen_row->penalty_freq, pen_row->penalty_present);
            }
            if (ok1 && ((w1 >> lane) & 1u)) {
                const int gid1 = vocab_offset + r1;
                int cnt = 0;
                for (int e = 0; e < n_pen; ++e) {
                    if (pen_row->tok_id[e] == gid1) { cnt = (int) pen_row->count[e]; break; }
                }
                v1 = topk64_apply_penalties(v1, cnt, pen_row->penalty_repeat,
                                            pen_row->penalty_freq, pen_row->penalty_present);
            }
        }
    }

    // Exclude OOB, NaN, and -Inf (after penalties); preserve +Inf and all finite floats (incl. -0.0f / +0.0f).
    const uint32_t u0 = __float_as_uint(v0);
    const uint32_t u1 = __float_as_uint(v1);
    const bool drop0 = !ok0 || ((u0 & 0x7fffffffu) > 0x7f800000u) || (u0 == 0xff800000u);
    const bool drop1 = !ok1 || ((u1 & 0x7fffffffu) > 0x7f800000u) || (u1 == 0xff800000u);
    int i0 = drop0 ? sentinel_id : (vocab_offset + r0);
    int i1 = drop1 ? sentinel_id : (vocab_offset + r1);
    if (drop0) v0 = __int_as_float(0xff800000);
    if (drop1) v1 = __int_as_float(0xff800000);

    if (first_tile) {
        warp_bitonic_sort64<true>(v0, i0, v1, i1, lane);
        s_topk_row[lane] = make_int2(i0, __float_as_int(v0));
        s_topk_row[lane + 32] = make_int2(i1, __float_as_int(v1));
        return;
    }

    // Fast skip when no candidate in this 64-row tile beats the current 64th-best entry.
    const int2 tail = s_topk_row[63];
    const float tv = __int_as_float(tail.y);
    const int ti = tail.x;
    const bool beat = topk64_better(v0, i0, tv, ti) || topk64_better(v1, i1, tv, ti);
    if (!__any_sync(0xFFFFFFFFu, beat)) return;

    // Sort new 64 candidates ASCENDING so B_asc[idx] == B_desc[63 - idx].
    warp_bitonic_sort64<false>(v0, i0, v1, i1, lane);

    // Batcher's Bitonic Half-Cleaner: C[idx] = better(A_desc[idx], B_asc[idx]) holds exact Top-64 in bitonic order.
    const int2 e0 = s_topk_row[lane];
    const int2 e1 = s_topk_row[lane + 32];
    float a0 = __int_as_float(e0.y);
    int ai0 = e0.x;
    float a1 = __int_as_float(e1.y);
    int ai1 = e1.x;
    if (topk64_better(v0, i0, a0, ai0)) { a0 = v0; ai0 = i0; }
    if (topk64_better(v1, i1, a1, ai1)) { a1 = v1; ai1 = i1; }

    warp_bitonic_merge64<true>(a0, ai0, a1, ai1, lane);
    s_topk_row[lane] = make_int2(ai0, __float_as_int(a0));
    s_topk_row[lane + 32] = make_int2(ai1, __float_as_int(a1));
}

#endif  // __CUDA_ARCH__ >= 800

// Graph-capturable zero kernel safe on both device VRAM and mapped pinned host memory (m_nf_).
__global__ void __launch_bounds__(256)
dense_i8_tc_zero_u32_kernel(uint32_t* __restrict__ dst, int n) {
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) dst[i] = 0u;
}

// ---- Q6_K BM=64 BN=8 Zero-DRAM Top-64 Kernel (T=1..8, 256 threads, 34.6 KiB SMEM -> 2 CTAs/SM w/ 100 KiB carveout) ----
__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q6k_bm64_topk64_t8_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    int n_in, int half_rows, int vocab_offset, int T, int k_stride, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 8;

    const int sub_p = (int) blockIdx.x;   // 0..7
    const int blk = (int) blockIdx.y;     // 0..nb_half-1
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tile: 0, 16, 32, 48)
    const int kw = warp & 1;       // 0..1 (n=0 or n=1: 4 sub-blocks each)
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) half_rows * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[2][BM][224];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            __half dx[BN * 8];
        } x;
        float red[BN][BM];   // 2048 B: kw=1 writes, kw=0 adds in-place -> row-major [tok][row] for epilogue!
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN][16];
    __shared__ uint32_t s_pen_hit_mask;
    topk64_load_pen_bitmap<BN>(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit_mask);

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..13 active
    uint32_t nf_acc = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(smem), "l"(src), "r"(z) : "memory");
                }
            }
        };

        const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
        const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

        float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            load_q81_chunk_to_smem<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if (m0 + mw * 16 < half_rows) {
                const int c2 = chunk << 1;
                eval_q6k_smem_nrange<1>(
                    &sw[cur][lr0][(off0_base + c2) & 15],
                    &sw[cur][lr1][(off1_base + c2) & 15],
                    v0, v1, u.x.xq, u.x.dx, 0, kw, kw + 1, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        if (kw == 1) {
            u.red[t0][lr0] = acc[0][0];
            u.red[t1][lr0] = acc[0][1];
            u.red[t0][lr1] = acc[0][2];
            u.red[t1][lr1] = acc[0][3];
        }
        __syncthreads();
        if (kw == 0) {
            u.red[t0][lr0] = acc[0][0] + u.red[t0][lr0];
            u.red[t1][lr0] = acc[0][1] + u.red[t1][lr0];
            u.red[t0][lr1] = acc[0][2] + u.red[t0][lr1];
            u.red[t1][lr1] = acc[0][3] + u.red[t1][lr1];
        }
        __syncthreads();

        if (warp < T) {
            const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ((s_pen_hit_mask >> warp) & 1u))
                                                ? &pen_table->rows[pen_row_offset + warp]
                                                : nullptr;
            warp_update_topk64(s_topk[warp], u.red[warp], nf_acc, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r, s_pen_bits[warp], mt);
        }
        __syncthreads();
    }

    if (warp < T) {
        int2* dst = sub_cand + ((size_t) (warp * nb_half + blk) * (size_t) kTopk64SubParts + (size_t) sub_p) *
                                   (size_t) k_stride;
        if (lane < k_stride) dst[lane] = s_topk[warp][lane];
        if (lane + 32 < k_stride) dst[lane + 32] = s_topk[warp][lane + 32];
        if (nf_half != nullptr && lane == 0 && nf_acc != 0u) {
            nf_half[(size_t) warp * (size_t) kTopk64NonfiniteBlocks + (size_t) (blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset; (void) n_in;
    (void) half_rows; (void) vocab_offset; (void) T; (void) k_stride; (void) nb_half; (void) sentinel_id;
#endif
}

// ---- Q6_K BM=64 BN=16 Zero-DRAM Top-64 Kernel (T=9..16, 256 threads, 41.3 KiB SMEM -> 2 CTAs/SM w/ 100 KiB carveout) ----
__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q6k_bm64_topk64_t16_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    int n_in, int half_rows, int vocab_offset, int T, int k_stride, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = (int) blockIdx.x;   // 0..7
    const int blk = (int) blockIdx.y;     // 0..nb_half-1
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tile: 0, 16, 32, 48)
    const int tw = warp & 1;       // 0..1 (tok tile: 0, 8)
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) half_rows * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[2][BM][224];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            __half dx[BN * 8];
        } x;
        float tile_y[BN][BM];   // 4096 B <= 4352 B (zero extra SMEM!)
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN][16];
    __shared__ uint32_t s_pen_hit_mask;
    topk64_load_pen_bitmap<BN>(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit_mask);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    uint32_t nf_acc0 = 0u;
    uint32_t nf_acc1 = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= half_rows);

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 14) {
                const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool row_ok = row < half_rows;
                    const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(smem), "l"(src), "r"(z) : "memory");
                }
            }
        };

        const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
        const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

        float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            load_q81_chunk_to_smem<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    if (row < half_rows) {
                        const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < half_rows) && (tok_base < T)) {
                const int c2 = chunk << 1;
                eval_q6k_smem_nrange<1>(
                    &sw[cur][lr0][(off0_base + c2) & 15],
                    &sw[cur][lr1][(off1_base + c2) & 15],
                    v0, v1, u.x.xq, u.x.dx, tok_base, 0, 2, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig;
        const int t1 = t0 + 1;
        if (t0 < T) {
            u.tile_y[t0][lr0] = acc[0][0];
            u.tile_y[t0][lr1] = acc[0][2];
        }
        if (t1 < T) {
            u.tile_y[t1][lr0] = acc[0][1];
            u.tile_y[t1][lr1] = acc[0][3];
        }
        __syncthreads();

        if (warp < T) {
            const Topk64PenaltyRow* pen_r0 = (pen_table != nullptr && ((s_pen_hit_mask >> warp) & 1u))
                                                 ? &pen_table->rows[pen_row_offset + warp]
                                                 : nullptr;
            warp_update_topk64(s_topk[warp], u.tile_y[warp], nf_acc0, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r0, s_pen_bits[warp], mt);
        }
        if (warp + 8 < T) {
            const int t_hi = warp + 8;
            const Topk64PenaltyRow* pen_r1 = (pen_table != nullptr && ((s_pen_hit_mask >> t_hi) & 1u))
                                                 ? &pen_table->rows[pen_row_offset + t_hi]
                                                 : nullptr;
            warp_update_topk64(s_topk[t_hi], u.tile_y[t_hi], nf_acc1, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r1, s_pen_bits[t_hi], mt);
        }
        __syncthreads();
    }

    if (warp < T) {
        int2* dst = sub_cand + ((size_t) (warp * nb_half + blk) * (size_t) kTopk64SubParts + (size_t) sub_p) *
                                   (size_t) k_stride;
        if (lane < k_stride) dst[lane] = s_topk[warp][lane];
        if (lane + 32 < k_stride) dst[lane + 32] = s_topk[warp][lane + 32];
        if (nf_half != nullptr && lane == 0 && nf_acc0 != 0u) {
            nf_half[(size_t) warp * (size_t) kTopk64NonfiniteBlocks + (size_t) (blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
        }
    }
    if (warp + 8 < T) {
        const int t_hi = warp + 8;
        int2* dst = sub_cand + ((size_t) (t_hi * nb_half + blk) * (size_t) kTopk64SubParts + (size_t) sub_p) *
                                   (size_t) k_stride;
        if (lane < k_stride) dst[lane] = s_topk[t_hi][lane];
        if (lane + 32 < k_stride) dst[lane + 32] = s_topk[t_hi][lane + 32];
        if (nf_half != nullptr && lane == 0 && nf_acc1 != 0u) {
            nf_half[(size_t) t_hi * (size_t) kTopk64NonfiniteBlocks + (size_t) (blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset; (void) n_in;
    (void) half_rows; (void) vocab_offset; (void) T; (void) k_stride; (void) nb_half; (void) sentinel_id;
#endif
}

// ---- Q5_K BM=64 BN=8 Zero-DRAM Top-64 Kernel (T=1..8, 256 threads, 29.0 KiB SMEM -> 3 CTAs/SM w/ 100 KiB carveout) ----
__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q5k_bm64_topk64_t8_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    int n_in, int half_rows, int vocab_offset, int T, int k_stride, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 8;

    const int sub_p = (int) blockIdx.x;
    const int blk = (int) blockIdx.y;
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tiles 0, 16, 32, 48)
    const int kw = warp & 1;       // 0..1 (j=0..1 or j=2..3)
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 176u;

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
            float xs[BN * 8];
        } x;
        float red[BN][BM];
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN][16];
    __shared__ uint32_t s_pen_hit_mask;
    topk64_load_pen_bitmap<BN>(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit_mask);

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..10 active (11 * 16 = 176 B)
    uint32_t nf_acc = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 11) {
                const size_t coff = (size_t) chunk * 176u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool ok = row < half_rows;
                    const uint8_t* src = weights + (size_t) (ok ? row : 0) * rbytes + coff + (size_t) w_seg * 16u;
                    const int z = ok ? 16 : 0;
                    const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(smem), "l"(src), "r"(z) : "memory");
                }
            }
        };

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            load_q81_chunk_to_smem_xs<BN>(xq, u.x.xq, u.x.dx, u.x.xs, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if (m0 + mw * 16 < half_rows) {
                eval_q5k_smem_jrange(
                    sw[cur][lr0], sw[cur][lr1], v0, v1,
                    u.x.xq, u.x.dx, u.x.xs, 0, kw * 2, kw * 2 + 2, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        if (kw == 1) {
            u.red[t0][lr0] = acc[0];
            u.red[t1][lr0] = acc[1];
            u.red[t0][lr1] = acc[2];
            u.red[t1][lr1] = acc[3];
        }
        __syncthreads();
        if (kw == 0) {
            u.red[t0][lr0] = acc[0] + u.red[t0][lr0];
            u.red[t1][lr0] = acc[1] + u.red[t1][lr0];
            u.red[t0][lr1] = acc[2] + u.red[t0][lr1];
            u.red[t1][lr1] = acc[3] + u.red[t1][lr1];
        }
        __syncthreads();

        if (warp < T) {
            const Topk64PenaltyRow* pen_r = (pen_table != nullptr && ((s_pen_hit_mask >> warp) & 1u))
                                                ? &pen_table->rows[pen_row_offset + warp]
                                                : nullptr;
            warp_update_topk64(s_topk[warp], u.red[warp], nf_acc, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r, s_pen_bits[warp], mt);
        }
        __syncthreads();
    }

    if (warp < T) {
        int2* dst = sub_cand + ((size_t) (warp * nb_half + blk) * (size_t) kTopk64SubParts + (size_t) sub_p) *
                                   (size_t) k_stride;
        if (lane < k_stride) dst[lane] = s_topk[warp][lane];
        if (lane + 32 < k_stride) dst[lane + 32] = s_topk[warp][lane + 32];
        if (nf_half != nullptr && lane == 0 && nf_acc != 0u) {
            nf_half[(size_t) warp * (size_t) kTopk64NonfiniteBlocks + (size_t) (blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset; (void) n_in;
    (void) half_rows; (void) vocab_offset; (void) T; (void) k_stride; (void) nb_half; (void) sentinel_id;
#endif
}

// ---- Q5_K BM=64 BN=16 Zero-DRAM Top-64 Kernel (T=9..16, 256 threads, 36.0 KiB SMEM -> 2 CTAs/SM w/ 100 KiB carveout) ----
__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q5k_bm64_topk64_t16_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    int2* __restrict__ sub_cand, uint32_t* __restrict__ nf_half,
    const Topk64PenaltyTable* __restrict__ pen_table, int pen_row_offset,
    int n_in, int half_rows, int vocab_offset, int T, int k_stride, int nb_half, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 16;

    const int sub_p = (int) blockIdx.x;
    const int blk = (int) blockIdx.y;
    const int sub_start = blk * kTopk64BlockSpan + sub_p * kTopk64SubSpan;
    if (sub_start >= half_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tiles 0, 16, 32, 48)
    const int tw = warp & 1;       // 0..1 (tok tiles 0, 8)
    const int tok_base = tw * 8;
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 176u;

    __shared__ alignas(16) uint8_t sw[2][BM][176];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
            float xs[BN * 8];
        } x;
        float tile_y[BN][BM];   // 4096 B <= 5120 B (zero extra SMEM!)
    } u;
    __shared__ int2 s_topk[BN][kTopk64MaxK];
    __shared__ uint32_t s_pen_bits[BN][16];
    __shared__ uint32_t s_pen_hit_mask;
    topk64_load_pen_bitmap<BN>(pen_table, pen_row_offset, T, vocab_offset + sub_start,
                               tid, warp, lane, s_pen_bits, s_pen_hit_mask);

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    uint32_t nf_acc0 = 0u;
    uint32_t nf_acc1 = 0u;

#pragma unroll 1
    for (int mt = 0; mt < kTopk64TilesPerSub; ++mt) {
        const int m0 = sub_start + mt * BM;
        if (m0 >= half_rows) break;

        const int r0 = m0 + lr0;
        const int r1 = m0 + lr1;
        const bool v0 = r0 < half_rows;
        const bool v1 = r1 < half_rows;

        auto stage_w = [&](int chunk, int slot) {
            if (w_seg < 11) {
                const size_t coff = (size_t) chunk * 176u;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int row = m0 + lr;
                    const bool ok = row < half_rows;
                    const uint8_t* src = weights + (size_t) (ok ? row : 0) * rbytes + coff + (size_t) w_seg * 16u;
                    const int z = ok ? 16 : 0;
                    const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(smem), "l"(src), "r"(z) : "memory");
                }
            }
        };

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            load_q81_chunk_to_smem_xs<BN>(xq, u.x.xq, u.x.dx, u.x.xs, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < half_rows) && (tok_base < T)) {
                eval_q5k_smem_jrange(
                    sw[cur][lr0], sw[cur][lr1], v0, v1,
                    u.x.xq, u.x.dx, u.x.xs, tok_base, 0, 4, g, tig, acc);
            }
            __syncthreads();
        }

        const int t0 = tok_base + 2 * tig;
        const int t1 = t0 + 1;
        if (t0 < T) {
            u.tile_y[t0][lr0] = acc[0];
            u.tile_y[t0][lr1] = acc[2];
        }
        if (t1 < T) {
            u.tile_y[t1][lr0] = acc[1];
            u.tile_y[t1][lr1] = acc[3];
        }
        __syncthreads();

        if (warp < T) {
            const Topk64PenaltyRow* pen_r0 = (pen_table != nullptr && ((s_pen_hit_mask >> warp) & 1u))
                                                 ? &pen_table->rows[pen_row_offset + warp]
                                                 : nullptr;
            warp_update_topk64(s_topk[warp], u.tile_y[warp], nf_acc0, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r0, s_pen_bits[warp], mt);
        }
        if (warp + 8 < T) {
            const int t_hi = warp + 8;
            const Topk64PenaltyRow* pen_r1 = (pen_table != nullptr && ((s_pen_hit_mask >> t_hi) & 1u))
                                                 ? &pen_table->rows[pen_row_offset + t_hi]
                                                 : nullptr;
            warp_update_topk64(s_topk[t_hi], u.tile_y[t_hi], nf_acc1, m0, half_rows,
                               vocab_offset, sentinel_id, mt == 0, lane, pen_r1, s_pen_bits[t_hi], mt);
        }
        __syncthreads();
    }

    if (warp < T) {
        int2* dst = sub_cand + ((size_t) (warp * nb_half + blk) * (size_t) kTopk64SubParts + (size_t) sub_p) *
                                   (size_t) k_stride;
        if (lane < k_stride) dst[lane] = s_topk[warp][lane];
        if (lane + 32 < k_stride) dst[lane + 32] = s_topk[warp][lane + 32];
        if (nf_half != nullptr && lane == 0 && nf_acc0 != 0u) {
            nf_half[(size_t) warp * (size_t) kTopk64NonfiniteBlocks + (size_t) (blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
        }
    }
    if (warp + 8 < T) {
        const int t_hi = warp + 8;
        int2* dst = sub_cand + ((size_t) (t_hi * nb_half + blk) * (size_t) kTopk64SubParts + (size_t) sub_p) *
                                   (size_t) k_stride;
        if (lane < k_stride) dst[lane] = s_topk[t_hi][lane];
        if (lane + 32 < k_stride) dst[lane + 32] = s_topk[t_hi][lane + 32];
        if (nf_half != nullptr && lane == 0 && nf_acc1 != 0u) {
            nf_half[(size_t) t_hi * (size_t) kTopk64NonfiniteBlocks + (size_t) (blk & (kTopk64NonfiniteBlocks - 1))] = 1u;
        }
    }
#else
    (void) weights; (void) xq; (void) sub_cand; (void) nf_half; (void) pen_table; (void) pen_row_offset; (void) n_in;
    (void) half_rows; (void) vocab_offset; (void) T; (void) k_stride; (void) nb_half; (void) sentinel_id;
#endif
}

// L2-resident 8-way warp merge per (blk, t): collapses P <= 8 sorted 512-row sub-lists into one
// sorted kDistSplitBlockSpan = 4096 candidate list in cand_half[(t * nb_half + blk) * k_stride + r].
__global__ void __launch_bounds__(32)
dense_i8_tc_topk64_submerge_kernel(
    const int2* __restrict__ sub_cand, int2* __restrict__ cand_half,
    int half_rows, int nb_half, int k_stride, int sentinel_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int blk = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const int blk_rows = min(kTopk64BlockSpan, half_rows - blk * kTopk64BlockSpan);
    const int n_sub = (blk_rows + kTopk64SubSpan - 1) >> 9;   // ceil(blk_rows / 512), in [1..8]

    const int2* base = sub_cand + (size_t) (t * nb_half + blk) * (size_t) (kTopk64SubParts * k_stride);
    int2* dst = cand_half + (size_t) (t * nb_half + blk) * (size_t) k_stride;

    int pos = 0;
    int hi = sentinel_id;
    float hv = __int_as_float(0xff800000);
    if (lane < n_sub) {
        const int2 c = base[(size_t) lane * (size_t) k_stride];
        hi = c.x;
        hv = __int_as_float(c.y);
    }

    __shared__ int2 out_s[kTopk64MaxK];
    for (int r = 0; r < k_stride; ++r) {
        float bv = hv;
        int bi = hi;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (topk64_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_s[r] = make_int2(bi, __float_as_int(bv));
        if (bi < sentinel_id && lane < n_sub && hi == bi) {
            ++pos;
            if (pos < k_stride) {
                const int2 c = base[(size_t) lane * (size_t) k_stride + (size_t) pos];
                hi = c.x;
                hv = __int_as_float(c.y);
            } else {
                hi = sentinel_id;
                hv = __int_as_float(0xff800000);
            }
        }
    }
    __syncwarp();
    for (int r = lane; r < k_stride; r += 32) dst[r] = out_s[r];
#else
    (void) sub_cand; (void) cand_half; (void) half_rows; (void) nb_half; (void) k_stride; (void) sentinel_id;
#endif
}

struct Topk64SubScratch {
    std::mutex mu;
    std::atomic<int2*> buf{nullptr};
};

static Topk64SubScratch g_topk64_scratch[64];
// Immutable per-device 4.0 MiB buffer covers ALL T <= 16, nb_half <= 64 (half_rows <= 262,144),
// P = 8 sub-blocks, k_stride <= 64 — never reallocated so captured CUDA graph pointers stay valid forever.
constexpr size_t kTopk64ScratchElems =
    (size_t) kTopk64MaxT * (size_t) kTopk64MaxBlocks * (size_t) kTopk64SubParts * (size_t) kTopk64MaxK;

static bool dense_i8_tc_bm64_topk64_stream_capturing(cudaStream_t s) {
    if (s == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return st != cudaStreamCaptureStatusNone;
}

static bool dense_i8_tc_bm64_topk64_attrs_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        strata::core::ScopedCaptureRelaxed capture_guard;
        cudaFuncAttributes fa0{}, fa1{}, fa2{}, fa3{}, fa4{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, dense_i8_tc_q6k_bm64_topk64_t8_kernel) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa1, dense_i8_tc_q6k_bm64_topk64_t16_kernel) == cudaSuccess &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa2, dense_i8_tc_q5k_bm64_topk64_t8_kernel) == cudaSuccess &&
            fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa3, dense_i8_tc_q5k_bm64_topk64_t16_kernel) == cudaSuccess &&
            fa3.binaryVersion >= 80 && fa3.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa4, dense_i8_tc_topk64_submerge_kernel) == cudaSuccess &&
            fa4.binaryVersion >= 80 && fa4.ptxVersion >= 80;
        if (ok) {
            // Request 100 KiB SMEM carveout so 34-40 KiB static SMEM keeps >= 2 CTAs/SM on sm_86 & sm_89.
            (void) cudaFuncSetAttribute(dense_i8_tc_q6k_bm64_topk64_t8_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(dense_i8_tc_q6k_bm64_topk64_t16_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(dense_i8_tc_q5k_bm64_topk64_t8_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(dense_i8_tc_q5k_bm64_topk64_t16_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
            v = 1;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static int2* dense_i8_tc_bm64_topk64_get_scratch(int dev, bool allow_alloc) {
    if (dev < 0 || dev >= 64) return nullptr;
    Topk64SubScratch& sc = g_topk64_scratch[dev];
    int2* p = sc.buf.load(std::memory_order_acquire);
    if (p != nullptr || !allow_alloc) return p;
    std::lock_guard<std::mutex> lk(sc.mu);
    p = sc.buf.load(std::memory_order_relaxed);
    if (p != nullptr) return p;
    int2* alloc = nullptr;
    if (cudaMalloc(&alloc, kTopk64ScratchElems * sizeof(int2)) != cudaSuccess || alloc == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    sc.buf.store(alloc, std::memory_order_release);
    return alloc;
}

}  // namespace

#endif  // !__HIPCC__

bool dense_i8_tc_bm64_topk64_prepare(int ggml_type, int n_in, int half_rows, int max_t) {
#if !defined(__HIPCC__)
    if ((ggml_type != kTypeQ6_K && ggml_type != kTypeQ5_K) ||
        n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 || max_t < 1 || max_t > kTopk64MaxT) {
        return false;
    }
    const int nb_half = (half_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;
    if (!dense_i8_tc_supported()) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!dense_i8_tc_bm64_topk64_attrs_ok(dev)) return false;
    return dense_i8_tc_bm64_topk64_get_scratch(dev, /*allow_alloc=*/true) != nullptr;
#else
    (void) ggml_type; (void) n_in; (void) half_rows; (void) max_t;
    return false;
#endif
}

bool dense_i8_tc_bm64_topk64_ready(int ggml_type, int n_in, int half_rows, int T) {
#if !defined(__HIPCC__)
    if ((ggml_type != kTypeQ6_K && ggml_type != kTypeQ5_K) ||
        n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 || T < 1 || T > kTopk64MaxT) {
        return false;
    }
    const int nb_half = (half_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;
    if (!dense_i8_tc_supported()) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return dense_i8_tc_bm64_topk64_attrs_ok(dev) &&
           dense_i8_tc_bm64_topk64_get_scratch(dev, /*allow_alloc=*/false) != nullptr;
#else
    (void) ggml_type; (void) n_in; (void) half_rows; (void) T;
    return false;
#endif
}

bool dense_i8_tc_bm64_topk64_mmvq(int ggml_type, const void* w, const void* xq,
                                  void* cand_half, uint32_t* nf_half,
                                  int n_in, int half_rows, int vocab_offset,
                                  int T, int k_stride, void* stream, int full_n_vocab,
                                  const Topk64PenaltyTable* pen_table, int pen_row_offset) {
#if !defined(__HIPCC__)
    if ((ggml_type != kTypeQ6_K && ggml_type != kTypeQ5_K) ||
        w == nullptr || xq == nullptr || cand_half == nullptr ||
        n_in <= 0 || (n_in % 256) != 0 || half_rows <= 0 || vocab_offset < 0 ||
        T < 1 || T > kTopk64MaxT || k_stride < 1 || k_stride > kTopk64MaxK) {
        return false;
    }
    if (pen_table != nullptr && (pen_row_offset < 0 || pen_row_offset + T > kTopk64MaxPenRows)) {
        return false;
    }
    if (((uintptr_t) xq & 3u) != 0u) return false;
    if (ggml_type == kTypeQ6_K && (((uintptr_t) w & 1u) != 0u)) return false;
    if (ggml_type == kTypeQ5_K && (((uintptr_t) w & 15u) != 0u)) return false;

    const int nb_half = (half_rows + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
    if (nb_half < 1 || nb_half > kTopk64MaxBlocks) return false;
    if (!dense_i8_tc_supported()) return false;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!dense_i8_tc_bm64_topk64_attrs_ok(dev)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool capturing = dense_i8_tc_bm64_topk64_stream_capturing(s);
    int2* const sub_cand = dense_i8_tc_bm64_topk64_get_scratch(dev, /*allow_alloc=*/!capturing);
    if (sub_cand == nullptr) return false;

    const int min_sentinel = vocab_offset + half_rows;
    const int sentinel_id = (full_n_vocab >= min_sentinel) ? full_n_vocab : INT_MAX;
    const auto* w_u8 = static_cast<const uint8_t*>(w);
    const auto* xq_b = static_cast<const Q81Block*>(xq);
    auto* cand_i2 = static_cast<int2*>(cand_half);

    if (nf_half != nullptr) {
        dense_i8_tc_zero_u32_kernel<<<1u, 256u, 0, s>>>(nf_half, T * kTopk64NonfiniteBlocks);
    }

    const dim3 grid((unsigned) kTopk64SubParts, (unsigned) nb_half);
    if (ggml_type == kTypeQ6_K) {
        if (T <= 8) {
            dense_i8_tc_q6k_bm64_topk64_t8_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset,
                n_in, half_rows, vocab_offset, T, k_stride, nb_half, sentinel_id);
        } else {
            dense_i8_tc_q6k_bm64_topk64_t16_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset,
                n_in, half_rows, vocab_offset, T, k_stride, nb_half, sentinel_id);
        }
    } else {
        if (T <= 8) {
            dense_i8_tc_q5k_bm64_topk64_t8_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset,
                n_in, half_rows, vocab_offset, T, k_stride, nb_half, sentinel_id);
        } else {
            dense_i8_tc_q5k_bm64_topk64_t16_kernel<<<grid, 256u, 0, s>>>(
                w_u8, xq_b, sub_cand, nf_half, pen_table, pen_row_offset,
                n_in, half_rows, vocab_offset, T, k_stride, nb_half, sentinel_id);
        }
    }

    dense_i8_tc_topk64_submerge_kernel<<<dim3((unsigned) nb_half, (unsigned) T), 32u, 0, s>>>(
        sub_cand, cand_i2, half_rows, nb_half, k_stride, sentinel_id);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ggml_type; (void) w; (void) xq; (void) cand_half; (void) nf_half;
    (void) n_in; (void) half_rows; (void) vocab_offset; (void) T; (void) k_stride;
    (void) stream; (void) full_n_vocab; (void) pen_table; (void) pen_row_offset;
    return false;
#endif
}

#endif  // STRATA_Q4_OPT
