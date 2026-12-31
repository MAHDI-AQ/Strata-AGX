// src/agx/cuda/indirect_slot_map_agx.cu - Double-buffered IndirectSlotMapDesc CUDA helpers:
//   1. materialize_indirect_qsa_pools_agx (Sites #11/#12 -> feeds qsa_decode_attn_slots_indirect)
//   2. qsa_idx_snap_indirect_agx          (Site #6 -> per-run QSA indexer tail snapshot)
//   3. qsa_block_scores_indirect_tileb_agx (Site #9 + Rank 5A TileB R=2 0-ULP FP32 scorer)
//
// Self-contained -rdc=false CUDA TU compiled into `strata_kernels` (0 B ptxas reg-spills on sm_86 & sm_89).

#include "strata/agx/indirect_slot_map.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

constexpr int kIdxDim   = 128;
constexpr int kIdxHeads = 4;
constexpr int kIdxBlock = 4;
constexpr int kScoreWarps = 8;

__device__ __forceinline__ int32_t ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

// 1 CTA per stage-local QSA layer: gather d_row_pools[qi_l * kIndirectMaxT + t] = attn_pools[row_slot[t]].
__global__ void __launch_bounds__(32, 8)
materialize_indirect_qsa_pools_kernel(const IndirectSlotMapDesc* __restrict__ d_desc,
                                      const IndirectSlotTableDev* __restrict__ d_tbl,
                                      strata::kernels::QsaAttnPools* __restrict__ d_row_pools,
                                      int S) {
    const int qi_l = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(threadIdx.x);
    if (t >= S || qi_l >= d_tbl->n_qsa_stage) return;
    const int b = ind_ld_i8(d_desc->row_slot, t);
    if (b < 0 || b >= d_tbl->n_slots) return;
    d_row_pools[static_cast<size_t>(qi_l) * kIndirectMaxT + static_cast<size_t>(t)] =
        d_tbl->qsa[qi_l].attn_pools[b];
}

// Site #6: snapshot each unique active run's QSA indexer tail into tail_snap_b[(b * nQall + qi_l) * TS].
__global__ void __launch_bounds__(128, 4)
qsa_idx_snap_indirect_kernel(const IndirectSlotMapDesc* __restrict__ d_desc,
                             const IndirectSlotTableDev* __restrict__ d_tbl,
                             int qi_l, int64_t nQall, int64_t TS,
                             float* __restrict__ tail_snap_b) {
    const int r = static_cast<int>(blockIdx.x);
    const int n_runs = ind_ld_i32(&d_desc->n_runs);
    if (r >= n_runs || qi_l < 0 || qi_l >= d_tbl->n_qsa_stage || qi_l >= kIndirectMaxQsaStage) return;
    const int b = ind_ld_i8(d_desc->run_slot, r);
    if (b < 0 || b >= d_tbl->n_slots || b >= kIndirectMaxSlots) return;
    const float* src = d_tbl->qsa[qi_l].idx_tail[b];
    if (src == nullptr) return;
    float* dst = tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQall) +
                                static_cast<size_t>(qi_l)) * static_cast<size_t>(TS);
    const int tid = static_cast<int>(threadIdx.x);
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u &&
        (TS & 3) == 0) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const int64_t n4 = TS >> 2;
        for (int64_t i = tid; i < n4; i += 128) dst4[i] = src4[i];
    } else {
        for (int64_t i = tid; i < TS; i += 128) dst[i] = src[i];
    }
}

// Site #9 + Rank 5A TileB R=2: exact 0-ULP FP32 shared-indexer block scorer reading each slot's
// pooled/dead key block ONCE across up to 2 queries (q0, q1) sharing the same slot (2x BW cut).
// Exact same arithmetic and warp XOR-butterfly reduction order as upstream block_scores_multi_body.
__global__ void __launch_bounds__(kScoreWarps * 32, 2)
qsa_block_scores_indirect_tileb_kernel(const IndirectSlotMapDesc* __restrict__ d_desc,
                                       const IndirectSlotTableDev* __restrict__ d_tbl,
                                       int qi_l,
                                       const float* __restrict__ q_idx,
                                       const int32_t* __restrict__ steps,
                                       int64_t max_blocks,
                                       float* __restrict__ out) {
    __shared__ __align__(16) float qs[2 * kIdxHeads * kIdxDim];  // 4 KiB
    __shared__ int64_t s_nkv[2];
    __shared__ int64_t s_nbid[2];
    __shared__ int32_t s_qrow[2];
    __shared__ const float* s_pooled;
    __shared__ const float* s_dead;
    __shared__ const int32_t* s_pt;
    __shared__ int32_t s_total_pages;
    __shared__ int32_t s_npairs;

    const int pair_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        const int n_pairs = ind_ld_i32(&d_desc->n_idx_pairs);
        s_npairs = n_pairs;
        if (pair_idx < n_pairs) {
            const int b  = ind_ld_i8(d_desc->pair_slot, pair_idx);
            const int q0 = ind_ld_i8(d_desc->pair_q0, pair_idx);
            const int q1 = ind_ld_i8(d_desc->pair_q1, pair_idx);
            s_qrow[0] = q0;
            s_qrow[1] = q1;
            const bool slot_ok = (qi_l >= 0 && qi_l < d_tbl->n_qsa_stage && qi_l < kIndirectMaxQsaStage &&
                                  b >= 0 && b < d_tbl->n_slots && b < kIndirectMaxSlots);
            s_pooled = slot_ok ? d_tbl->qsa[qi_l].idx_pooled[b] : nullptr;
            s_dead   = slot_ok ? d_tbl->qsa[qi_l].idx_dead[b] : nullptr;
            s_pt     = slot_ok ? d_tbl->qsa[qi_l].page_table[b] : nullptr;
            s_total_pages = slot_ok ? d_tbl->qsa[qi_l].total_pages[b] : 0;
            s_nkv[0]  = (q0 >= 0) ? steps[static_cast<size_t>(q0) * strata::kernels::kStepCount + strata::kernels::kStepNKv] : 0;
            s_nbid[0] = (q0 >= 0) ? steps[static_cast<size_t>(q0) * strata::kernels::kStepCount + strata::kernels::kStepNBid] : -1;
            s_nkv[1]  = (q1 >= 0) ? steps[static_cast<size_t>(q1) * strata::kernels::kStepCount + strata::kernels::kStepNKv] : 0;
            s_nbid[1] = (q1 >= 0) ? steps[static_cast<size_t>(q1) * strata::kernels::kStepCount + strata::kernels::kStepNBid] : -1;
        } else {
            s_pooled = nullptr;
            s_dead   = nullptr;
            s_pt     = nullptr;
            s_qrow[0] = -1;
            s_qrow[1] = -1;
            s_nbid[0] = -1;
            s_nbid[1] = -1;
        }
    }
    __syncthreads();

    if (pair_idx >= s_npairs || s_pooled == nullptr || s_dead == nullptr || s_qrow[0] < 0) return;

    const int nq_pair = (s_qrow[1] >= 0) ? 2 : 1;
    const int64_t top = (nq_pair == 2 && s_nbid[1] > s_nbid[0]) ? s_nbid[1] : s_nbid[0];
    if (top < 0 || static_cast<int64_t>(blockIdx.x) * kScoreWarps > top) return;

    for (int qi = 0; qi < nq_pair; ++qi) {
        const float* qsrc = q_idx + static_cast<size_t>(s_qrow[qi]) * (kIdxHeads * kIdxDim);
        float* qdst = qs + static_cast<size_t>(qi) * (kIdxHeads * kIdxDim);
        for (int i = tid; i < kIdxHeads * kIdxDim; i += kScoreWarps * 32) qdst[i] = qsrc[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int64_t wstride = static_cast<int64_t>(gridDim.x) * kScoreWarps;
    const float* pooled = s_pooled;
    const float* dead = s_dead;
    const int32_t* pt = s_pt;
    const int32_t total_pages = s_total_pages;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);

    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * kScoreWarps + (tid >> 5);
         blk <= top && blk < max_blocks; blk += wstride) {
        float4 kp{0.0f, 0.0f, 0.0f, 0.0f};
        if (pt != nullptr) {
            const int32_t pb = pt[blk];
            if (pb >= 0 && pb < total_pages) {
                kp = *reinterpret_cast<const float4*>(pooled + static_cast<size_t>(pb) * kIdxDim + lane * 4);
            }
        } else {
            kp = *reinterpret_cast<const float4*>(pooled + static_cast<size_t>(blk) * kIdxDim + lane * 4);
        }

        for (int qi = 0; qi < nq_pair; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (blk > n_bid) continue;
            const float4 k4 = (blk == n_bid) ? kd : kp;
            const float* q = qs + static_cast<size_t>(qi) * (kIdxHeads * kIdxDim) + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * kIdxDim);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += (d > 0.0f) ? d : 0.0f;
            }
            if (lane == 0) {
                if (blk == n_bid && (s_nkv[qi] % kIdxBlock) != 0) score += 1e9f;
                out[static_cast<size_t>(s_qrow[qi]) * static_cast<size_t>(max_blocks) + static_cast<size_t>(blk)] = score;
            }
        }
    }
}

}  // namespace

bool materialize_indirect_qsa_pools_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    strata::kernels::QsaAttnPools* d_row_pools, int n_qsa_stage, int S, void* stream) noexcept {
    if (!d_desc || !d_tbl || !d_row_pools || !stream) return false;
    if (n_qsa_stage <= 0 || n_qsa_stage > kIndirectMaxQsaStage || S <= 0 || S > kIndirectMaxT) return false;
    materialize_indirect_qsa_pools_kernel<<<static_cast<unsigned>(n_qsa_stage), 32u, 0,
                                            static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_tbl, d_row_pools, S);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_idx_snap_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int64_t nQall, int64_t TS, float* tail_snap_b, int max_runs, void* stream) noexcept {
    if (!d_desc || !d_tbl || !tail_snap_b || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || nQall <= 0 || TS <= 0 ||
        max_runs <= 0 || max_runs > kIndirectMaxRuns) return false;
    qsa_idx_snap_indirect_kernel<<<static_cast<unsigned>(max_runs), 128u, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_tbl, qi_l, nQall, TS, tail_snap_b);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_block_scores_indirect_tileb_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, const float* q_idx, const int32_t* steps, int nq,
    int64_t max_blocks, const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept {
    if (!d_desc || !d_tbl || !q_idx || !steps || !scores || !stream) return false;
    if (qi_l < 0 || qi_l >= kIndirectMaxQsaStage || nq <= 0 || nq > kIndirectMaxT || max_blocks <= 0) return false;
    if (s.idx_dim != kIdxDim || s.idx_n_head != kIdxHeads || s.idx_block != kIdxBlock) return false;
    const unsigned bx = static_cast<unsigned>(
        std::min<int64_t>(256, std::max<int64_t>(1, (max_blocks + kScoreWarps - 1) / kScoreWarps)));
    const dim3 grid(bx, static_cast<unsigned>(nq), 1u);
    qsa_block_scores_indirect_tileb_kernel<<<grid, kScoreWarps * 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_tbl, qi_l, q_idx, steps, max_blocks, scores);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
