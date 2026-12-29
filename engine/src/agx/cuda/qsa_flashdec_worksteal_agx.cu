// src/agx/cuda/qsa_flashdec_worksteal_agx.cu - Skew-Resistant FlashDecoding Split-KV Dynamic
// Work-Stealing Scheduler for heterogeneous B=12..24 x T=1..32 decode & verify workloads.
//
// Architecture (100% CUDA-Graph-capture safe, 0 STACK / 0 LOCAL spills on sm_86 & sm_89):
//   1. qsa_worksteal_plan_kernel (1 CTA, < 2 us): reads per-slot active KV lengths L_b on GPU,
//      resets atomic work_cursor=0 on device, computes proportional split counts S_b weighted to
//      saturate num_sms (128 on RTX 4090 / 82 on RTX 3090), sorts rows longest-slot-first (LPT),
//      and emits flat 32-byte QsaWorkTile descriptors into L2-resident worklist[].
//   2. qsa_worksteal_worker_kernel<KV_MODE, INDIRECT> (fixed SM-bound persistent grid): steals
//      tiles dynamically via atomicAdd(&plan->work_cursor, 1), caches Q[G][HD] in SMEM across
//      consecutive tiles of the same (row, kv_head), executes exact FP32 online-softmax across
//      64-cell KV sub-tiles (FP16/BF16, INT8, Q4_0, K8V4, FP8), and writes to deterministic
//      tile.partial_slot (zero write races, zero atomics on partials).
//   3. lse_merge_agx_kernel (fixed dim3(n_head, n_q) grid): deterministic 2-pass FP32 LSE merge
//      in strict ascending split_idx = 0..S_r-1 order (bit-exact permutation invariance).

#include "strata/agx/qsa_flashdec_worksteal.hpp"
#include "strata/core/on_device.hpp"

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace strata::agx {
namespace {

using strata::kernels::block_q4_0;
using strata::kernels::kQsaAttnMaxSlots;
using strata::kernels::kStepCount;
using strata::kernels::kStepWidth;
using strata::kernels::KV_Q8_GROUP;
using strata::kernels::QK4_0;
using strata::kernels::QsaAttnPools;
using strata::kernels::QsaAttnPoolsRows;
using strata::kernels::QsaAttnSlotPools;
using strata::kernels::QsaShapes;
using strata::kernels::qsa_decode_attn_scratch_floats;
using strata::kernels::qsa_pools_fp8;

constexpr int kHD = 256;
constexpr int kG = static_cast<int>(strata::core::kCompiledGeometry.n_head /
                                    strata::core::kCompiledGeometry.n_head_kv);
static_assert(kG % 4 == 0 && kG <= 16, "qsa_flashdec_worksteal: G must be 4, 8, 12, or 16");
static_assert(kHD == strata::core::kCompiledGeometry.head_dim,
              "qsa_flashdec_worksteal: head_dim must match kCompiledGeometry");

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kKvModeFp8 = 5;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_WS_GRID_CONSTANT const
#else
#define STRATA_WS_GRID_CONSTANT const __grid_constant__
#endif

// Compact per-slot KV pointers packed by value (<= 2,568 B, safely under 4 KiB CUDA param cap).
struct WorkstealSlotPtrs {
    const void*     k;
    const void*     v;
    const uint16_t* ks;
    const uint16_t* vs;
    const int32_t*  pages;
};

struct alignas(16) WorkstealSlotPtrs64 {
    WorkstealSlotPtrs        p[kWorkstealMaxRows];
    strata::memory::KvFormat storage;
};
static_assert(sizeof(WorkstealSlotPtrs64) + 256 <= 3840, "WorkstealSlotPtrs64 must fit CUDA param limit");

__device__ __forceinline__ float ws_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ws_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float ws_read_bf16(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float ws_read_f16_or_bf16(uint16_t bits, strata::memory::KvFormat storage) {
    if (storage == strata::memory::KvFormat::Bf16) return ws_read_bf16(bits);
    return __half2float(__ushort_as_half(bits));
}

template <bool FP8>
__device__ __forceinline__ float ws_q8_code(int8_t c) {
    if constexpr (FP8) return strata::kernels::kv_fp8_to_f32(static_cast<uint8_t>(c));
    else return static_cast<float>(c);
}

__device__ __forceinline__ void ws_load8_f16(const uint16_t* k_pool, strata::memory::KvFormat storage,
                                             int64_t row, int d0, float* out) {
    const uint16_t* base = k_pool + row * kHD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    if (storage == strata::memory::KvFormat::Bf16) {
        out[0] = ws_read_bf16(static_cast<uint16_t>(raw.x));
        out[1] = ws_read_bf16(static_cast<uint16_t>(raw.x >> 16));
        out[2] = ws_read_bf16(static_cast<uint16_t>(raw.y));
        out[3] = ws_read_bf16(static_cast<uint16_t>(raw.y >> 16));
        out[4] = ws_read_bf16(static_cast<uint16_t>(raw.z));
        out[5] = ws_read_bf16(static_cast<uint16_t>(raw.z >> 16));
        out[6] = ws_read_bf16(static_cast<uint16_t>(raw.w));
        out[7] = ws_read_bf16(static_cast<uint16_t>(raw.w >> 16));
        return;
    }
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

template <bool FP8>
__device__ __forceinline__ void ws_load8_q8(const int8_t* k_q, const uint16_t* k_scale,
                                            int64_t row, int d0, float* out) {
    const int8_t* codes = k_q + row * kHD + d0;
    const uint16_t sbits = k_scale[row * (kHD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    if constexpr (FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(strata::kernels::kv_fp8x2_to_half2(pairs[j]));
            out[2 * j] = f.x * sc;
            out[2 * j + 1] = f.y * sc;
        }
#else
        const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = strata::kernels::kv_fp8_to_f32(static_cast<uint8_t>(c[j])) * sc;
#endif
    } else {
        const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = static_cast<float>(c[j]) * sc;
    }
}

__device__ __forceinline__ void ws_load8_q4(const uint8_t* k_q4, int64_t row, int d0, float* out) {
    constexpr int bytes_per_head = (kHD / QK4_0) * static_cast<int>(sizeof(block_q4_0));
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = static_cast<float>(static_cast<int>(bytes[k] & 0x0Fu) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = static_cast<float>(static_cast<int>(bytes[k] >> 4) - 8) * d;
    }
}

template <int KV_MODE>
__device__ __forceinline__ void ws_load_k8(const WorkstealSlotPtrs& sp, strata::memory::KvFormat storage,
                                           int64_t row, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        ws_load8_f16(static_cast<const uint16_t*>(sp.k), storage, row, d0, out);
    } else if constexpr (KV_MODE == 1 || KV_MODE == 3) {
        ws_load8_q8<false>(static_cast<const int8_t*>(sp.k), sp.ks, row, d0, out);
    } else if constexpr (KV_MODE == kKvModeFp8) {
        ws_load8_q8<true>(static_cast<const int8_t*>(sp.k), sp.ks, row, d0, out);
    } else {
        ws_load8_q4(static_cast<const uint8_t*>(sp.k), row, d0, out);
    }
}

template <int KV_MODE>
__device__ __forceinline__ float ws_load_v1(const WorkstealSlotPtrs& sp, strata::memory::KvFormat storage,
                                            int64_t row, int d) {
    if constexpr (KV_MODE == 0) {
        return ws_read_f16_or_bf16(static_cast<const uint16_t*>(sp.v)[row * kHD + d], storage);
    } else if constexpr (KV_MODE == 1 || KV_MODE == kKvModeFp8) {
        const float sc = __half2float(__ushort_as_half(sp.vs[row * (kHD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return ws_q8_code<KV_MODE == kKvModeFp8>(static_cast<const int8_t*>(sp.v)[row * kHD + d]) * sc;
    } else {
        // KV_MODE == 2 (Q4_0) and KV_MODE == 3 (K8V4): V is rotated Q4_0.
        constexpr int bytes_per_head = (kHD / QK4_0) * static_cast<int>(sizeof(block_q4_0));
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk =
            reinterpret_cast<const block_q4_0*>(static_cast<const uint8_t*>(sp.v) + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? (static_cast<int>(byte & 0x0Fu) - 8) : (static_cast<int>(byte >> 4) - 8);
        return static_cast<float>(nibble) * dd;
    }
}

template <int KV_MODE>
__device__ __forceinline__ WorkstealSlotPtrs pack_from_indirect(const QsaAttnPools& p) {
    WorkstealSlotPtrs d{};
    if constexpr (KV_MODE == 0) {
        d.k = p.k_pool;
        d.v = p.v_pool;
    } else if constexpr (KV_MODE == 1 || KV_MODE == kKvModeFp8) {
        d.k = p.k_q;
        d.v = p.v_q;
        d.ks = p.k_scale;
        d.vs = p.v_scale;
    } else if constexpr (KV_MODE == 2) {
        d.k = p.k_q4;
        d.v = p.v_q4;
    } else {
        d.k = p.k_q;
        d.v = p.v_q4;
        d.ks = p.k_scale;
    }
    d.pages = p.page_table;
    return d;
}

// =================================================================================================
// Kernel 1: Single-CTA GPU LPT Work-Descriptor Planner (< 2 us, 0 STACK / 0 LOCAL spills)
// =================================================================================================
__global__ void __launch_bounds__(kThreads, 1)
qsa_worksteal_plan_kernel(const int32_t* __restrict__ steps,
                          STRATA_WS_GRID_CONSTANT QsaWorkSlotRowMap slot_map,
                          int32_t n_q, int32_t n_kv, int32_t cap, int32_t num_sms,
                          int32_t num_workers, int32_t max_tiles, int32_t max_splits_per_row,
                          QsaWorkPlanHeader* __restrict__ plan,
                          QsaWorkTile* __restrict__ worklist) {
    __shared__ int32_t  s_lens[kWorkstealMaxRows];
    __shared__ int32_t  s_splits[kWorkstealMaxRows];
    __shared__ int32_t  s_order[kWorkstealMaxRows];
    __shared__ int32_t  s_tile_off[kWorkstealMaxRows];
    __shared__ int32_t  s_part_base[kWorkstealMaxRows];
    __shared__ uint64_t s_keys[kWorkstealMaxRows];

    const int t = static_cast<int>(threadIdx.x);

    // 1. Read active per-row KV lengths L_r directly from device step buffer.
    if (t < kWorkstealMaxRows) {
        int32_t l = 0;
        if (t < n_q) {
            l = __ldg(steps + static_cast<size_t>(t) * kStepCount + kStepWidth);
            if (l < 0) l = 0;
            if (l > cap) l = cap;
        }
        s_lens[t] = l;
        plan->row_kv_len[t] = l;
        s_splits[t] = 0;
        s_order[t] = t;
        s_tile_off[t] = 0;
        s_part_base[t] = 0;
        s_keys[t] = (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 16) |
                    static_cast<uint64_t>(static_cast<uint32_t>(kWorkstealMaxRows - 1 - t));
    }
    __syncthreads();

    // 2. Compute proportional split counts S_r and reset atomic work_cursor on device.
    if (t == 0) {
        int32_t chunk_kv = kWorkstealSubChunk;
        int32_t total_tiles = 0;
        int32_t max_sp = 0;
        compute_worksteal_chunk_and_splits(s_lens, n_q, n_kv, num_sms, max_tiles, max_splits_per_row,
                                           s_splits, chunk_kv, total_tiles, max_sp);
        plan->work_cursor = 0;  // Graph-safe device-side queue reset on every replay!
        plan->total_tiles = total_tiles;
        plan->chunk_kv = chunk_kv;
        plan->num_workers = num_workers;
        plan->n_q = n_q;
        plan->n_kv = n_kv;
        plan->max_splits_used = max_sp;
        plan->_pad = 0;
    }
    __syncthreads();

    // 3. Branchless parallel LPT rank-sort across active rows (strict total order, longest-slot-first).
    if (t < n_q) {
        const uint64_t my_key = s_keys[t];
        int32_t rank = 0;
        for (int32_t j = 0; j < n_q; ++j) {
            if (s_keys[j] > my_key) ++rank;
        }
        s_order[rank] = t;
    }
    __syncthreads();

    // 4. Exclusive prefix sums for LPT worklist offsets & deterministic per-row partial base.
    if (t == 0) {
        int32_t tile_off = 0;
        int32_t part_off = 0;
        for (int32_t rank = 0; rank < n_q; ++rank) {
            const int32_t r = s_order[rank];
            const int32_t sr = s_splits[r];
            s_tile_off[rank] = tile_off;
            s_part_base[r] = part_off;
            plan->row_num_splits[r] = sr;
            plan->row_partial_base[r] = part_off;
            tile_off += sr * n_kv;
            part_off += sr * n_kv;
        }
        for (int32_t r = n_q; r < kWorkstealMaxRows; ++r) {
            plan->row_num_splits[r] = 0;
            plan->row_partial_base[r] = 0;
        }
    }
    __syncthreads();

    // 5. Parallel emission of LPT-ordered 32B QsaWorkTile descriptors.
    for (int32_t rank = 0; rank < n_q; ++rank) {
        const int32_t r = s_order[rank];
        const int32_t sr = s_splits[r];
        const int32_t nt = sr * n_kv;
        if (nt <= 0) continue;
        const int32_t base_tile = s_tile_off[rank];
        const int32_t part_base = s_part_base[r];
        const int32_t L = s_lens[r];
        const uint16_t sb = static_cast<uint16_t>(slot_map.slot_b[r]);
        const uint16_t rt = static_cast<uint16_t>(slot_map.row_t[r]);
        for (int32_t local = t; local < nt; local += kThreads) {
            const int32_t kvh = local % n_kv;
            const int32_t sp = local / n_kv;
            int32_t kv_start = 0;
            int32_t kv_len = 0;
            compute_split_range(L, sr, sp, kv_start, kv_len);
            QsaWorkTile tile{};
            tile.row_idx = r;
            tile.slot_b = sb;
            tile.row_t = rt;
            tile.head_group = static_cast<uint16_t>(kvh);
            tile.split_idx = static_cast<uint16_t>(sp);
            tile.kv_start = kv_start;
            tile.kv_len = kv_len;
            tile.partial_slot = part_base + kvh * sr + sp;
            tile._pad = 0;
            tile._pad2 = 0;
            worklist[base_tile + local] = tile;
        }
    }
}

// =================================================================================================
// Kernel 2: Persistent SM-Bound Dynamic Work-Stealing Worker (0 STACK / 0 LOCAL spills)
// =================================================================================================
template <int KV_MODE, bool INDIRECT, bool Base2Sfu = false>
__global__ void __launch_bounds__(kThreads, 2)
qsa_worksteal_worker_kernel(const float* __restrict__ q,
                            STRATA_WS_GRID_CONSTANT WorkstealSlotPtrs64 ps,
                            const QsaAttnPools* __restrict__ pools_d,
                            const int32_t* __restrict__ ids,
                            QsaWorkPlanHeader* __restrict__ plan,
                            const QsaWorkTile* __restrict__ worklist,
                            float* __restrict__ part_acc,
                            float* __restrict__ part_m,
                            float* __restrict__ part_l,
                            int32_t n_kv_heads, int32_t page_size, float scale, int32_t cap) {
    __shared__ __align__(16) float sq[kG][kHD];          // 8 KiB (q4_lite G=8) / 12 KiB (G=12)
    __shared__ float sp[kG][kWorkstealSubChunk];         // 2 KiB / 3 KiB
    __shared__ int64_t srow[kWorkstealSubChunk];         // 512 B
    __shared__ float sm_run[kG];                         // 32 B
    __shared__ float sl_run[kG];                         // 32 B
    __shared__ float s_alpha[kG];                        // 32 B
    __shared__ QsaWorkTile s_tile;                       // 32 B
    __shared__ WorkstealSlotPtrs s_pool;                 // 40 B
    __shared__ strata::memory::KvFormat s_storage;       // 1 B
    __shared__ int32_t s_tile_idx;                       // 4 B

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int32_t total_tiles = plan->total_tiles;
    if (total_tiles <= 0) return;

    int32_t last_row = -1;
    int32_t last_kvh = -1;

    while (true) {
        if (t == 0) {
            const int32_t idx = atomicAdd(&plan->work_cursor, 1);
            s_tile_idx = idx;
            if (idx < total_tiles) {
                const QsaWorkTile tile = worklist[idx];
                s_tile = tile;
                if constexpr (INDIRECT) {
                    const QsaAttnPools p = pools_d[tile.row_idx];
                    s_pool = pack_from_indirect<KV_MODE>(p);
                    s_storage = p.storage;
                } else {
                    s_pool = ps.p[tile.row_idx];
                    s_storage = ps.storage;
                }
            }
        }
        __syncthreads();

        const int32_t idx = s_tile_idx;
        if (idx >= total_tiles) break;

        const int32_t r = s_tile.row_idx;
        const int32_t kvh = static_cast<int32_t>(s_tile.head_group);
        const int32_t kv_start = s_tile.kv_start;
        const int32_t kv_end = kv_start + s_tile.kv_len;
        const int32_t partial_slot = s_tile.partial_slot;
        const WorkstealSlotPtrs pool = s_pool;
        const strata::memory::KvFormat storage = s_storage;

        // Reuse Q in SMEM when consecutive stolen tiles belong to the same (row_idx, head_group).
        if (r != last_row || kvh != last_kvh) {
            const float* qr = q + static_cast<size_t>(r) * static_cast<size_t>(n_kv_heads * kG) * kHD +
                              static_cast<size_t>(kvh * kG) * kHD;
            for (int i = t; i < kG * kHD; i += kThreads) {
                sq[i / kHD][i % kHD] = qr[i];
            }
            last_row = r;
            last_kvh = kvh;
        }

        if (t < kG) {
            sm_run[t] = -FLT_MAX;
            sl_run[t] = 0.0f;
            s_alpha[t] = 1.0f;
        }
        float acc[kG];
#pragma unroll
        for (int h = 0; h < kG; ++h) acc[h] = 0.0f;

        const int32_t* ids_row = (ids != nullptr) ? (ids + static_cast<size_t>(r) * static_cast<size_t>(cap)) : nullptr;

        // Stream 64-cell sub-tiles over [kv_start, kv_end) with exact FP32 online softmax.
        for (int32_t c0 = kv_start; c0 < kv_end; c0 += kWorkstealSubChunk) {
            const int32_t n_here = min(static_cast<int32_t>(kWorkstealSubChunk), kv_end - c0);
            if (t < kWorkstealSubChunk) {
                int64_t row_phys = -1;
                if (t < n_here) {
                    const int32_t cell = (ids_row != nullptr) ? ids_row[c0 + t] : (c0 + t);
                    if (cell >= 0) {
                        const int64_t page = static_cast<int64_t>(pool.pages[cell / page_size]);
                        if (page >= 0) {
                            row_phys = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                        }
                    }
                }
                srow[t] = row_phys;
            }
            __syncthreads();

            // Score phase: 8 warps score 8 cells in parallel; each lane holds 8 dims of K.
            for (int c = warp; c < kWorkstealSubChunk; c += kWarps) {
                const int64_t rp = srow[c];
                if (c >= n_here || rp < 0) {
                    if (lane < kG) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                ws_load_k8<KV_MODE>(pool, storage, rp, lane * 8, k8);
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    float dot = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    dot = ws_warp_sum(dot);
                    if (lane == 0) sp[h][c] = dot * scale;
                }
            }
            __syncthreads();

            // Online softmax rescale per head (exact FP32 expf + fmaf).
            for (int h = warp; h < kG; h += kWarps) {
                const float a = sp[h][lane];
                const float b = sp[h][lane + 32];
                const float m_tile = ws_warp_max(fmaxf(a, b));
                float m_old = 0.0f;
                if (lane == 0) m_old = sm_run[h];
                m_old = __shfl_sync(0xffffffffu, m_old, 0);
                if (m_tile == -FLT_MAX) {
                    sp[h][lane] = 0.0f;
                    sp[h][lane + 32] = 0.0f;
                    if (lane == 0) s_alpha[h] = 1.0f;
                } else {
                    const float m_new = fmaxf(m_old, m_tile);
                    const float alpha = (m_old == -FLT_MAX) ? 0.0f : (Base2Sfu ? vulcan_ex2_ftz(m_old - m_new) : expf(m_old - m_new));
                    const float ea = (lane < n_here && srow[lane] >= 0) ? (Base2Sfu ? vulcan_ex2_ftz(a - m_new) : expf(a - m_new)) : 0.0f;
                    const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? (Base2Sfu ? vulcan_ex2_ftz(b - m_new) : expf(b - m_new)) : 0.0f;
                    sp[h][lane] = ea;
                    sp[h][lane + 32] = eb;
                    const float l_tile = ws_warp_sum(ea + eb);
                    if (lane == 0) {
                        sm_run[h] = m_new;
                        sl_run[h] = fmaf(sl_run[h], alpha, l_tile);
                        s_alpha[h] = alpha;
                    }
                }
            }
            __syncthreads();

            // Value accumulation: rescale running acc[h], then fold V[c, t] for all G heads.
#pragma unroll
            for (int h = 0; h < kG; ++h) acc[h] *= s_alpha[h];

            for (int c = 0; c < n_here; ++c) {
                const int64_t rp = srow[c];
                if (rp < 0) continue;
                const float v = ws_load_v1<KV_MODE>(pool, storage, rp, t);
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
            __syncthreads();
        }

        // Write tile partials to deterministic partial_slot (zero write races across workers).
        if (t < kG) {
            part_m[static_cast<size_t>(partial_slot) * kG + t] = sm_run[t];
            part_l[static_cast<size_t>(partial_slot) * kG + t] = sl_run[t];
        }
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            part_acc[(static_cast<size_t>(partial_slot) * kG + h) * kHD + t] = acc[h];
        }
        __syncthreads();
    }
}

// =================================================================================================
// Kernel 3: Deterministic Row-Invariant FP32 LSE Merge (0 STACK / 0 LOCAL spills)
// =================================================================================================
constexpr int kMergeBatchU = 4;

template <bool Base2Sfu = false>
__global__ void __launch_bounds__(kHD, 2)
lse_merge_agx_kernel(const float* __restrict__ part_acc,
                     const float* __restrict__ part_m,
                     const float* __restrict__ part_l,
                     const QsaWorkPlanHeader* __restrict__ plan,
                     float* __restrict__ attn) {
    const int h = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);

    const int32_t S_r = plan->row_num_splits[r];
    const size_t out_idx = (static_cast<size_t>(r) * static_cast<size_t>(gridDim.x) + h) * kHD + d;
    if (S_r <= 0) {
        attn[out_idx] = 0.0f;
        return;
    }

    const int kvh = h / kG;
    const int hl = h % kG;
    const int32_t slot0 = plan->row_partial_base[r] + kvh * S_r;

    if (S_r == 1) {
        const size_t idx_ml = static_cast<size_t>(slot0) * kG + hl;
        const float m = part_m[idx_ml];
        const float l = part_l[idx_ml];
        const float a = part_acc[idx_ml * kHD + d];
        attn[out_idx] = (m != -FLT_MAX && l > 0.0f) ? (a / l) : 0.0f;
        return;
    }

    // Pass 1: exact global max M in strict ascending split_idx order.
    float M = -FLT_MAX;
    int32_t s = 0;
    for (; s + kMergeBatchU <= S_r; s += kMergeBatchU) {
        float mm[kMergeBatchU];
#pragma unroll
        for (int u = 0; u < kMergeBatchU; ++u) {
            mm[u] = part_m[static_cast<size_t>(slot0 + s + u) * kG + hl];
        }
#pragma unroll
        for (int u = 0; u < kMergeBatchU; ++u) {
            M = fmaxf(M, mm[u]);
        }
    }
    for (; s < S_r; ++s) {
        M = fmaxf(M, part_m[static_cast<size_t>(slot0 + s) * kG + hl]);
    }

    if (M == -FLT_MAX) {
        attn[out_idx] = 0.0f;
        return;
    }

    // Pass 2: deterministic ascending split_idx = 0..S_r-1 LSE rescale & FMA (0-ULP order-invariant).
    float L = 0.0f;
    float acc = 0.0f;
    s = 0;
    for (; s + kMergeBatchU <= S_r; s += kMergeBatchU) {
        float mm[kMergeBatchU];
        float ll[kMergeBatchU];
        float aa[kMergeBatchU];
#pragma unroll
        for (int u = 0; u < kMergeBatchU; ++u) {
            const size_t idx_ml = static_cast<size_t>(slot0 + s + u) * kG + hl;
            mm[u] = part_m[idx_ml];
            ll[u] = part_l[idx_ml];
            aa[u] = part_acc[idx_ml * kHD + d];
        }
#pragma unroll
        for (int u = 0; u < kMergeBatchU; ++u) {
            const bool live = (mm[u] != -FLT_MAX);
            const float w = live ? (Base2Sfu ? vulcan_ex2_ftz(mm[u] - M) : expf(mm[u] - M)) : 0.0f;
            L = live ? fmaf(ll[u], w, L) : L;
            acc = live ? fmaf(aa[u], w, acc) : acc;
        }
    }
    for (; s < S_r; ++s) {
        const size_t idx_ml = static_cast<size_t>(slot0 + s) * kG + hl;
        const float m = part_m[idx_ml];
        if (m == -FLT_MAX) continue;
        const float w = Base2Sfu ? vulcan_ex2_ftz(m - M) : expf(m - M);
        L = fmaf(part_l[idx_ml], w, L);
        acc = fmaf(part_acc[idx_ml * kHD + d], w, acc);
    }

    attn[out_idx] = (L > 0.0f) ? (acc / L) : 0.0f;
}

// =================================================================================================
// Per-Device Capture-Safe Pre-Allocated Workspace Pool (16 stream slots x 132 KiB = 2.06 MiB / GPU)
// =================================================================================================
constexpr int kMaxDevices = 64;
constexpr int kStreamSlotsPerDev = 16;

struct DeviceWorkstealPool {
    std::mutex             mu;
    std::atomic<bool>      ready{false};
    int                    num_sms = 0;
    int                    num_workers = 0;
    QsaWorkPlanHeader*     d_headers = nullptr;
    QsaWorkTile*           d_worklists = nullptr;
    std::atomic<uintptr_t> slot_streams[kStreamSlotsPerDev]{};
};

DeviceWorkstealPool& dev_pool(int dev) noexcept {
    static DeviceWorkstealPool pools[kMaxDevices];
    return pools[dev];
}

bool ensure_device_pool_ready(int dev, cudaStream_t st, DeviceWorkstealPool*& out_pool) noexcept {
    if (dev < 0 || dev >= kMaxDevices) return false;
    DeviceWorkstealPool& p = dev_pool(dev);
    if (p.ready.load(std::memory_order_acquire)) {
        out_pool = &p;
        return true;
    }

    // Never allocate inside an active CUDA graph capture!
    if (st != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
    }

    std::lock_guard<std::mutex> lk(p.mu);
    if (p.ready.load(std::memory_order_relaxed)) {
        out_pool = &p;
        return true;
    }

    const strata::core::OnDevice on(dev);
    ScopedCaptureRelaxed capture_guard;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void) cudaGetLastError();
        return false;
    }

    int ctas_per_sm = 2;
    {
        int max_blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &max_blocks, qsa_worksteal_worker_kernel<2, false, false>, kThreads, 0) == cudaSuccess &&
            max_blocks > 0) {
            ctas_per_sm = std::clamp(max_blocks, 1, 2);
        } else {
            (void) cudaGetLastError();
        }
    }

    QsaWorkPlanHeader* headers = nullptr;
    QsaWorkTile* worklists = nullptr;
    const size_t hdr_bytes = static_cast<size_t>(kStreamSlotsPerDev) * sizeof(QsaWorkPlanHeader);
    const size_t wl_bytes = static_cast<size_t>(kStreamSlotsPerDev) * kWorkstealMaxTiles * sizeof(QsaWorkTile);
    if (cudaMalloc(&headers, hdr_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMalloc(&worklists, wl_bytes) != cudaSuccess) {
        (void) cudaFree(headers);
        (void) cudaGetLastError();
        return false;
    }

    p.num_sms = sms;
    p.num_workers = sms * ctas_per_sm;
    p.d_headers = headers;
    p.d_worklists = worklists;
    for (int i = 0; i < kStreamSlotsPerDev; ++i) p.slot_streams[i].store(0u, std::memory_order_relaxed);
    p.ready.store(true, std::memory_order_release);
    out_pool = &p;
    return true;
}

int pick_stream_slot(DeviceWorkstealPool& p, cudaStream_t st) noexcept {
    const uintptr_t key = reinterpret_cast<uintptr_t>(st) + 1u;
    for (int i = 0; i < kStreamSlotsPerDev; ++i) {
        if (p.slot_streams[i].load(std::memory_order_acquire) == key) return i;
    }
    for (int i = 0; i < kStreamSlotsPerDev; ++i) {
        uintptr_t expected = 0u;
        if (p.slot_streams[i].compare_exchange_strong(expected, key, std::memory_order_acq_rel)) return i;
        if (expected == key) return i;
    }
    // Fail closed (fallback to upstream) rather than hash-colliding onto another active stream's scratch.
    return -1;
}

int ws_attn_kv_mode(const QsaAttnPools& p) noexcept {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

int ws_attn_kernel_mode(const QsaAttnPools& p) noexcept {
    const int m = ws_attn_kv_mode(p);
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {
        if (m == 1) return kKvModeFp8;
        if (m == 3) return -1;
    }
#endif
    return m;
}

bool launch_worksteal_pipeline(const float* q, const WorkstealSlotPtrs64& compact, const QsaAttnPools* pools_d,
                               bool indirect, int kv_mode, const QsaWorkSlotRowMap& slot_map,
                               const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                               float* scratch, float* attn, int64_t n_q, cudaStream_t st) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DeviceWorkstealPool* pool = nullptr;
    if (!ensure_device_pool_ready(dev, st, pool)) return false;

    const int slot_id = pick_stream_slot(*pool, st);
    if (slot_id < 0) return false;
    QsaWorkPlanHeader* d_plan = pool->d_headers + slot_id;
    QsaWorkTile* d_worklist = pool->d_worklists + static_cast<size_t>(slot_id) * kWorkstealMaxTiles;

    // Fit partial scratch strictly within caller's already-allocated scratch buffer (zero extra VRAM).
    const int64_t n_chunks_cap = (cap + kWorkstealSubChunk - 1) / kWorkstealSubChunk;
    const int64_t caller_partial_slots = n_q * n_chunks_cap * s.n_head_kv;
    if (caller_partial_slots < n_q * s.n_head_kv) return false;
    const int32_t max_tiles = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(kWorkstealMaxTiles), caller_partial_slots));

    float* part_acc = scratch;
    float* part_m = scratch + static_cast<size_t>(max_tiles) * kG * kHD;
    float* part_l = part_m + static_cast<size_t>(max_tiles) * kG;
    const bool base2_sfu = env().vulcan_base2_ex2_sfu;
    const float scale = (base2_sfu ? kVulcanLog2E : 1.0f) / sqrtf(static_cast<float>(kHD));
    const int32_t n_kv = static_cast<int32_t>(s.n_head_kv);
    const int32_t page_size = static_cast<int32_t>(s.page_size);
    const int32_t n_q32 = static_cast<int32_t>(n_q);
    const int32_t cap32 = static_cast<int32_t>(cap);

    // 1. Device planner kernel (1 CTA, < 2 us, resets work_cursor=0 on GPU).
    qsa_worksteal_plan_kernel<<<1u, static_cast<unsigned>(kThreads), 0, st>>>(
        steps, slot_map, n_q32, n_kv, cap32, pool->num_sms, pool->num_workers, max_tiles,
        kWorkstealMaxSplitsPerRow, d_plan, d_worklist);

    // 2. Persistent SM-bound worker grid (constant grid size across all context lengths!).
    const unsigned workers = static_cast<unsigned>(pool->num_workers);
#define STRATA_WS_LAUNCH_WORKER(M, IND)                                                                          \
    do {                                                                                                         \
        if (base2_sfu) {                                                                                         \
            qsa_worksteal_worker_kernel<M, IND, true><<<workers, static_cast<unsigned>(kThreads), 0, st>>>(      \
                q, compact, pools_d, ids, d_plan, d_worklist, part_acc, part_m, part_l, n_kv, page_size, scale,  \
                cap32);                                                                                          \
        } else {                                                                                                 \
            qsa_worksteal_worker_kernel<M, IND, false><<<workers, static_cast<unsigned>(kThreads), 0, st>>>(     \
                q, compact, pools_d, ids, d_plan, d_worklist, part_acc, part_m, part_l, n_kv, page_size, scale,  \
                cap32);                                                                                          \
        }                                                                                                        \
    } while (0)

    if (indirect) {
        if (kv_mode == 0) STRATA_WS_LAUNCH_WORKER(0, true);
        else if (kv_mode == 1) STRATA_WS_LAUNCH_WORKER(1, true);
        else if (kv_mode == 2) STRATA_WS_LAUNCH_WORKER(2, true);
        else if (kv_mode == 3) STRATA_WS_LAUNCH_WORKER(3, true);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_WS_LAUNCH_WORKER(kKvModeFp8, true);
#endif
        else return false;
    } else {
        if (kv_mode == 0) STRATA_WS_LAUNCH_WORKER(0, false);
        else if (kv_mode == 1) STRATA_WS_LAUNCH_WORKER(1, false);
        else if (kv_mode == 2) STRATA_WS_LAUNCH_WORKER(2, false);
        else if (kv_mode == 3) STRATA_WS_LAUNCH_WORKER(3, false);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_WS_LAUNCH_WORKER(kKvModeFp8, false);
#endif
        else return false;
    }
#undef STRATA_WS_LAUNCH_WORKER

    // 3. Deterministic row-invariant FP32 LSE reduction kernel (matches Base2Sfu scaling!).
    if (base2_sfu) {
        lse_merge_agx_kernel<true><<<dim3(static_cast<unsigned>(s.n_head), static_cast<unsigned>(n_q)),
                                     static_cast<unsigned>(kHD), 0, st>>>(part_acc, part_m, part_l, d_plan, attn);
    } else {
        lse_merge_agx_kernel<false><<<dim3(static_cast<unsigned>(s.n_head), static_cast<unsigned>(n_q)),
                                      static_cast<unsigned>(kHD), 0, st>>>(part_acc, part_m, part_l, d_plan, attn);
    }

    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool qsa_flashdec_worksteal_prepare_agx(int device) noexcept {
    if (!env().qsa_splitkv_worksteal && !env().qsa_worksteal_t32) return true;
    if (device < 0 || device >= kMaxDevices) return false;
    int prev = 0;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void) cudaGetLastError();
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    DeviceWorkstealPool* pool = nullptr;
    const bool ok = ensure_device_pool_ready(device, nullptr, pool);
    if (have_prev && prev != device) {
        if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
    }
    return ok;
}

void qsa_flashdec_worksteal_release_agx(int device) noexcept {
    if (device < 0 || device >= kMaxDevices) return;
    DeviceWorkstealPool& p = dev_pool(device);
    std::lock_guard<std::mutex> lk(p.mu);
    if (!p.ready.load(std::memory_order_acquire)) return;
    p.ready.store(false, std::memory_order_release);
    {
        const strata::core::OnDevice on(device);
        (void) cudaDeviceSynchronize();
        if (p.d_headers != nullptr) (void) cudaFree(p.d_headers);
        if (p.d_worklists != nullptr) (void) cudaFree(p.d_worklists);
        (void) cudaGetLastError();
    }
    p.d_headers = nullptr;
    p.d_worklists = nullptr;
    for (int i = 0; i < kStreamSlotsPerDev; ++i) {
        p.slot_streams[i].store(0u, std::memory_order_release);
    }
}

bool try_qsa_decode_attn_worksteal_slots_agx(const float* q, const QsaAttnSlotPools& pools,
                                             const int32_t* ids, const int32_t* steps, int64_t cap,
                                             const QsaShapes& s, float* scratch, float* attn,
                                             int64_t n_q, void* stream) noexcept {
    const bool ws_active =
        env().qsa_splitkv_worksteal || (env().qsa_worksteal_t32 && n_q > 16 && !env().dec_qsa_gate_epilogue);
    if (!ws_active || qsa_flashdec_worksteal_bypassed_agx()) return false;
    if (n_q <= 0 || n_q > kQsaAttnMaxSlots || cap <= 0 || cap > 0x3fffffffLL) return false;
    if (q == nullptr || steps == nullptr || scratch == nullptr || attn == nullptr) return false;
    if (s.head_dim != kHD || s.n_head != static_cast<int64_t>(kG) * s.n_head_kv ||
        s.n_head_kv <= 0 || s.n_head_kv > kWorkstealMaxKvHeads || s.page_size <= 0) {
        return false;
    }

    const int kv_mode = ws_attn_kernel_mode(pools.p[0]);
    if (kv_mode < 0) return false;
    const strata::memory::KvFormat storage = pools.p[0].storage;

    WorkstealSlotPtrs64 compact{};
    compact.storage = storage;
    QsaWorkSlotRowMap slot_map{};
    uint8_t cur_slot = 0;
    uint8_t cur_row_t = 0;

    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (p.page_table == nullptr || ws_attn_kernel_mode(p) != kv_mode || p.storage != storage) {
            return false;
        }
        if (kv_mode == 0 && (p.k_pool == nullptr || p.v_pool == nullptr)) return false;
        if ((kv_mode == 1 || kv_mode == kKvModeFp8) &&
            (p.k_q == nullptr || p.v_q == nullptr || p.k_scale == nullptr || p.v_scale == nullptr)) {
            return false;
        }
        if (kv_mode == 2 && (p.k_q4 == nullptr || p.v_q4 == nullptr)) return false;
        if (kv_mode == 3 && (p.k_q == nullptr || p.k_scale == nullptr || p.v_q4 == nullptr)) return false;

        auto& d = compact.p[z];
        d.k = (kv_mode == 0) ? static_cast<const void*>(p.k_pool)
                             : (kv_mode == 2) ? static_cast<const void*>(p.k_q4)
                                              : static_cast<const void*>(p.k_q);
        d.v = (kv_mode == 0) ? static_cast<const void*>(p.v_pool)
                             : (kv_mode == 1 || kv_mode == kKvModeFp8) ? static_cast<const void*>(p.v_q)
                                                                       : static_cast<const void*>(p.v_q4);
        d.ks = p.k_scale;
        d.vs = p.v_scale;
        d.pages = p.page_table;

        if (z == 0) {
            cur_slot = 0;
            cur_row_t = 0;
        } else if (p.page_table == pools.p[z - 1].page_table) {
            cur_row_t = static_cast<uint8_t>(cur_row_t + 1u);
        } else {
            cur_slot = static_cast<uint8_t>(cur_slot + 1u);
            cur_row_t = 0;
        }
        slot_map.slot_b[z] = cur_slot;
        slot_map.row_t[z] = cur_row_t;
    }

    const bool ok = launch_worksteal_pipeline(q, compact, nullptr, false, kv_mode, slot_map, ids, steps, cap, s,
                                              scratch, attn, n_q, static_cast<cudaStream_t>(stream));
    if (ok && env().qsa_worksteal_t32 && n_q > 16) {
        static std::atomic<bool> s_logged_t32{false};
        if (!s_logged_t32.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] qsa_worksteal_t32: active (path=slots, n_q=%lld, cap=%lld)\n",
                         static_cast<long long>(n_q), static_cast<long long>(cap));
        }
    }
    return ok;
}

bool try_qsa_decode_attn_worksteal_indirect_agx(const float* q, const QsaAttnPools* pools_d,
                                                int kv_mode, bool fp8, const int32_t* ids,
                                                const int32_t* steps, int64_t cap, const QsaShapes& s,
                                                float* scratch, float* attn, int64_t n_q,
                                                void* stream) noexcept {
    const bool ws_active =
        env().qsa_splitkv_worksteal || (env().qsa_worksteal_t32 && n_q > 16 && !env().dec_qsa_gate_epilogue);
    if (!ws_active || qsa_flashdec_worksteal_bypassed_agx()) return false;
    if (pools_d == nullptr || n_q <= 0 || n_q > kQsaAttnMaxSlots || cap <= 0 || cap > 0x3fffffffLL) return false;
    if (q == nullptr || steps == nullptr || scratch == nullptr || attn == nullptr) return false;
    if (s.head_dim != kHD || s.n_head != static_cast<int64_t>(kG) * s.n_head_kv ||
        s.n_head_kv <= 0 || s.n_head_kv > kWorkstealMaxKvHeads || s.page_size <= 0) {
        return false;
    }
    int eff_mode = kv_mode;
    if (fp8) {
#if defined(STRATA_KV_FP8)
        if (kv_mode == 1) eff_mode = kKvModeFp8;
        else return false;
#else
        return false;
#endif
    }
    if (eff_mode < 0 || (eff_mode > 3 && eff_mode != kKvModeFp8)) return false;

    WorkstealSlotPtrs64 dummy{};
    QsaWorkSlotRowMap slot_map{};
    for (int64_t z = 0; z < n_q; ++z) {
        slot_map.slot_b[z] = static_cast<uint8_t>(z);
        slot_map.row_t[z] = 0;
    }
    const bool ok = launch_worksteal_pipeline(q, dummy, pools_d, true, eff_mode, slot_map, ids, steps, cap, s,
                                              scratch, attn, n_q, static_cast<cudaStream_t>(stream));
    if (ok && env().qsa_worksteal_t32 && n_q > 16) {
        static std::atomic<bool> s_logged_t32_ind{false};
        if (!s_logged_t32_ind.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] qsa_worksteal_t32: active (path=indirect, n_q=%lld, cap=%lld)\n",
                         static_cast<long long>(n_q), static_cast<long long>(cap));
        }
    }
    return ok;
}

bool try_qsa_decode_attn_worksteal_rows_agx(const float* q, const QsaAttnPoolsRows& rows,
                                            const int32_t* ids, const int32_t* steps, int64_t cap,
                                            const QsaShapes& s, float* scratch, float* attn,
                                            int64_t n_q, void* stream) noexcept {
    const bool ws_active =
        env().qsa_splitkv_worksteal || (env().qsa_worksteal_t32 && n_q > 16 && !env().dec_qsa_gate_epilogue);
    if (!ws_active || qsa_flashdec_worksteal_bypassed_agx()) return false;
    constexpr int64_t kRowsCap = static_cast<int64_t>(sizeof(rows.p) / sizeof(rows.p[0]));
    const int64_t max_rows = env().qsa_worksteal_t32
                                 ? std::min<int64_t>(kRowsCap, static_cast<int64_t>(kWorkstealMaxRows))
                                 : std::min<int64_t>(kRowsCap, static_cast<int64_t>(strata::kernels::kAttnRowsMax));
    if (rows.n != n_q || n_q <= 0 || n_q > max_rows) return false;
    QsaAttnSlotPools sp{};
    for (int64_t z = 0; z < n_q; ++z) sp.p[z] = rows.p[z];
    return try_qsa_decode_attn_worksteal_slots_agx(q, sp, ids, steps, cap, s, scratch, attn, n_q, stream);
}

}  // namespace strata::agx
