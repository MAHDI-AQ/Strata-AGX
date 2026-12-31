// src/agx/cuda/tp4_head_p2p_agx.cu - Vocab-Sharded TP2/TP3/TP4 LM-Head BAR1-P2P Transport &
// 0.0-ULP Register-Only Batcher Warp Bitonic Merge (`kTopk64_576B` & `kFlashSample_16B`).
//
// Strictly follows all multi-GPU & PTX memory model safety laws:
//   - ZERO `ld.global.nc` (`__ldg`) on peer-written RX buffers (coherent `ld.global` only).
//   - Posted 128-bit `st.global.cs.v4.u32` (`STG.E.EF.128`) BAR1-P2P writes + `fence.acq_rel.sys`.
//   - Device-resident monotonic `uint32_t* d_epoch` bumped IN-GRAPH for `Tp4SyncMode::kBar1LocalSem`
//     (NEVER frozen host scalar `uint32_t gen`!) + relaxed-poll-single-acquire `bar1_sem_wait_local_u32`.
//   - Fail-closed WC host-bounce fallback (`!p2p_direct`) with mandatory one-shot VRAM pull on peer.
//   - Zero ptxas reg-spills across sm_86 & sm_89.

#include "strata/agx/tp4_head_p2p.hpp"
#include "strata/agx/entropy_draft_budget.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

struct Tp4BcastDsts {
    uint4*    dst[kTp4MaxShards];
    uint32_t* sem[kTp4MaxShards];
    int       n_dst;
};

struct Tp4SemWaitList {
    const uint32_t* sem[kTp4MaxShards];
    int             n_sem;
};

struct Tp4MergePtrs {
    const int2*     cand[kTp4MaxShards];
    const uint32_t* nf[kTp4MaxShards];
};

struct Tp4FlashPtrs {
    const Tp4FlashSampleRow* flash[kTp4MaxShards];
};

struct Tp4LlFlashWaitList {
    const uint2* src_ll[kTp4MaxShards];
    uint32_t*    dst_words[kTp4MaxShards];
    int          n_peers;
};

__device__ __forceinline__ void tp4_st_volatile_v2_u32(uint2* dst, uint32_t data_u32, uint32_t seq_u32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};"
                 :: "l"(dst), "r"(data_u32), "r"(seq_u32) : "memory");
#else
    dst->x = data_u32;
    dst->y = seq_u32;
#endif
}

__device__ __forceinline__ uint2 tp4_ld_volatile_v2_u32(const uint2* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(src) : "memory");
    return v;
#else
    return *src;
#endif
}

// Coherent L2 load helpers for mutable / peer-written BAR1 RX buffers (NEVER __ldg / LDG.*CONSTANT).
__device__ __forceinline__ uint4 tp4_ld_cg_u4(const uint4* ptr) {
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

__device__ __forceinline__ int2 tp4_ld_cg_int2(const int2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int2 v;
    asm volatile("ld.global.cg.v2.s32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t tp4_ld_cg_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// =================================================================================================
// 1. 128-Bit Posted BAR1-P2P Multicast of Q8_1 `xq` (+ Device-Resident Monotonic Epoch Publish)
// =================================================================================================

__global__ void __launch_bounds__(256, 4) tp4_bcast_q8_bar1_agx_kernel(
    const uint4* src_u4,
    uint32_t n_u4,
    Tp4BcastDsts dsts,
    uint32_t* local_cta_ctr,
    uint32_t* d_bcast_epoch,
    bool publish_sem,
    bool bump_epoch) {
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
                         static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(blockDim.x);

    for (uint32_t i = tid; i < n_u4; i += stride) {
        const uint4 v = tp4_ld_cg_u4(src_u4 + i);
        if (dsts.n_dst >= 1) bar1_st_global_cs_v4_u32(dsts.dst[0] + i, v);
        if (dsts.n_dst >= 2) bar1_st_global_cs_v4_u32(dsts.dst[1] + i, v);
        if (dsts.n_dst >= 3) bar1_st_global_cs_v4_u32(dsts.dst[2] + i, v);
    }

    // All writing lanes must fence their BAR1 payload stores at system scope BEFORE __syncthreads()
    bar1_fence_acq_rel_sys();
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (publish_sem && d_bcast_epoch != nullptr) {
            bool is_last = (gridDim.x == 1u);
            if (!is_last && local_cta_ctr != nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                uint32_t prev = 0u;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prev) : "l"(local_cta_ctr) : "memory");
#else
                const uint32_t prev = atomicAdd(local_cta_ctr, 1u);
#endif
                if (prev == gridDim.x - 1u) {
                    atomicExch(local_cta_ctr, 0u);
                    is_last = true;
                }
            }
            if (is_last) {
                const uint32_t next_ep =
                    bump_epoch ? bar1_device_epoch_next_u32(d_bcast_epoch) : tp4_ld_cg_u32(d_bcast_epoch);
                if (dsts.n_dst >= 1 && dsts.sem[0] != nullptr) bar1_st_release_sys_u32(dsts.sem[0], next_ep);
                if (dsts.n_dst >= 2 && dsts.sem[1] != nullptr) bar1_st_release_sys_u32(dsts.sem[1], next_ep);
                if (dsts.n_dst >= 3 && dsts.sem[2] != nullptr) bar1_st_release_sys_u32(dsts.sem[2], next_ep);
            }
        }
    }
}

// =================================================================================================
// 2. Peer Relaxed-Poll-Single-Acquire Wait on Local VRAM Sem w/ In-Graph Monotonic Epoch
// =================================================================================================

__global__ void __launch_bounds__(32) tp4_sem_wait_single_agx_kernel(
    const uint32_t* local_sem,
    uint32_t* d_local_epoch,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint32_t target = bar1_device_epoch_next_u32(d_local_epoch);
        (void) bar1_sem_wait_local_u32(local_sem, target, d_abort, d_fault, timeout_ns);
    }
}

__global__ void __launch_bounds__(32) tp4_sem_wait_multi_agx_kernel(
    Tp4SemWaitList list,
    uint32_t* d_master_epoch,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint32_t target = bar1_device_epoch_next_u32(d_master_epoch);
        if (list.n_sem >= 1 && list.sem[0] != nullptr) {
            if (!bar1_sem_wait_local_u32(list.sem[0], target, d_abort, d_fault, timeout_ns)) return;
        }
        if (list.n_sem >= 2 && list.sem[1] != nullptr) {
            if (!bar1_sem_wait_local_u32(list.sem[1], target, d_abort, d_fault, timeout_ns)) return;
        }
        if (list.n_sem >= 3 && list.sem[2] != nullptr) {
            (void) bar1_sem_wait_local_u32(list.sem[2], target, d_abort, d_fault, timeout_ns);
        }
    }
}

// =================================================================================================
// 3. Peer Single-Launch 128-Bit BAR1-P2P Gather Push (`kTopk64_576B` & `kFlashSample_16B`)
// =================================================================================================

__global__ void __launch_bounds__(256) tp4_push_topk64_576b_bar1_agx_kernel(
    const uint4* src_cand_u4,
    const uint4* src_nf_u4,
    uint4* dst_cand_u4,
    uint4* dst_nf_u4,
    uint32_t n_cand_u4,
    uint32_t n_nf_u4,
    uint32_t* d_peer_gather_epoch,
    uint32_t* d_master_gather_sem,
    bool publish_sem) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bd  = static_cast<uint32_t>(blockDim.x);

    for (uint32_t i = tid; i < n_cand_u4; i += bd) {
        bar1_st_global_cs_v4_u32(dst_cand_u4 + i, tp4_ld_cg_u4(src_cand_u4 + i));
    }
    if (src_nf_u4 != nullptr && dst_nf_u4 != nullptr) {
        for (uint32_t i = tid; i < n_nf_u4; i += bd) {
            bar1_st_global_cs_v4_u32(dst_nf_u4 + i, tp4_ld_cg_u4(src_nf_u4 + i));
        }
    }
    // All writing lanes must fence their BAR1 payload stores at system scope BEFORE __syncthreads()
    bar1_fence_acq_rel_sys();
    __syncthreads();
    if (tid == 0u) {
        if (publish_sem && d_peer_gather_epoch != nullptr && d_master_gather_sem != nullptr) {
            const uint32_t ep = bar1_device_epoch_next_u32(d_peer_gather_epoch);
            bar1_st_release_sys_u32(d_master_gather_sem, ep);
        }
    }
}

// 3c. Zero-fence LL uint2 {data_u32, seq_u32} flag-in-data gather strictly for 16 B/row FlashSampling:
//     - 4 x 8B PCIe atomic `st.volatile.global.v2.u32` per row (preserves -0.0f & all 32 raw bits).
//     - ZERO fence.acq_rel.sys, ZERO doorbell semaphore, ZERO multi-CTA atomic counter.
__global__ void __launch_bounds__(256) tp4_push_flash16b_ll_uint2_agx_kernel(
    const uint32_t* src_flash_words,
    uint2* dst_master_ll,
    uint32_t n_words,
    uint32_t* d_peer_gather_epoch) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = bar1_device_epoch_next_u32(d_peer_gather_epoch);
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < n_words; i += static_cast<uint32_t>(blockDim.x)) {
        const uint32_t w = tp4_ld_cg_u32(src_flash_words + i);
        tp4_st_volatile_v2_u32(dst_master_ll + i, w, ep);
    }
}

__device__ __forceinline__ bool tp4_wait_unpack_ll_one_peer(
    const uint2* ll_base,
    uint32_t* dst_base,
    uint32_t n_words,
    uint32_t target,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns,
    uint64_t t0) {
    for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < n_words; i += static_cast<uint32_t>(blockDim.x)) {
        uint32_t spins = 0u;
        for (;;) {
            const uint2 slot = tp4_ld_volatile_v2_u32(ll_base + i);
            if (slot.y != 0u && static_cast<int32_t>(slot.y - target) >= 0) {
                dst_base[i] = slot.x;
                break;
            }
            ++spins;
            if ((spins & 127u) == 0u) {
                if (d_abort != nullptr && bar1_ld_relaxed_sys_u32(d_abort) != 0u) {
                    return false;
                }
                if (timeout_ns > 0ull && (bar1_globaltimer_ns() - t0) >= timeout_ns) {
                    if (d_fault != nullptr) bar1_st_relaxed_sys_u32(d_fault, 1u);
                    return false;
                }
            }
            bar1_nanosleep(64u);
        }
    }
    return true;
}

// 3d. Master LL uint2 poll + verbatim 32-bit unpack into `d_master_flash` (with Anti-Xid abort/watchdog).
//     Compile-time constant peer indexing keeps Tp4LlFlashWaitList strictly in c[0x0] (STACK=0, LOCAL=0).
__global__ void __launch_bounds__(256) tp4_wait_unpack_flash16b_ll_uint2_agx_kernel(
    Tp4LlFlashWaitList list,
    uint32_t n_words,
    uint32_t* d_master_gather_epoch,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns) {
    __shared__ uint32_t s_target;
    if (threadIdx.x == 0u) {
        s_target = bar1_device_epoch_next_u32(d_master_gather_epoch);
    }
    __syncthreads();
    const uint32_t target = s_target;
    const uint64_t t0 = bar1_globaltimer_ns();

    if (list.n_peers > 0 && !tp4_wait_unpack_ll_one_peer(list.src_ll[0], list.dst_words[0], n_words, target, d_abort, d_fault, timeout_ns, t0)) return;
    if (list.n_peers > 1 && !tp4_wait_unpack_ll_one_peer(list.src_ll[1], list.dst_words[1], n_words, target, d_abort, d_fault, timeout_ns, t0)) return;
    if (list.n_peers > 2 && !tp4_wait_unpack_ll_one_peer(list.src_ll[2], list.dst_words[2], n_words, target, d_abort, d_fault, timeout_ns, t0)) return;
    if (list.n_peers > 3 && !tp4_wait_unpack_ll_one_peer(list.src_ll[3], list.dst_words[3], n_words, target, d_abort, d_fault, timeout_ns, t0)) return;
}

__global__ void __launch_bounds__(64) tp4_push_flash16b_bar1_agx_kernel(
    const uint4* src_flash_u4,
    uint4* dst_flash_u4,
    uint32_t n_rows,
    uint32_t* d_peer_gather_epoch,
    uint32_t* d_master_gather_sem,
    bool publish_sem) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bd  = static_cast<uint32_t>(blockDim.x);
    for (uint32_t i = tid; i < n_rows; i += bd) {
        bar1_st_global_cs_v4_u32(dst_flash_u4 + i, tp4_ld_cg_u4(src_flash_u4 + i));
    }
    // All writing lanes must fence their BAR1 payload stores at system scope BEFORE __syncthreads()
    bar1_fence_acq_rel_sys();
    __syncthreads();
    if (tid == 0u) {
        if (publish_sem && d_peer_gather_epoch != nullptr && d_master_gather_sem != nullptr) {
            const uint32_t ep = bar1_device_epoch_next_u32(d_peer_gather_epoch);
            bar1_st_release_sys_u32(d_master_gather_sem, ep);
        }
    }
}

// =================================================================================================
// 4. Exact 0.0-ULP Register-Only Batcher Warp Bitonic 4->2->1 Top-64 Merge (18 Warp Shuffles)
// =================================================================================================

__device__ __forceinline__ bool tp4_better(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || ((av == bv) && (ai < bi));
}

__device__ __forceinline__ void tp4_canon_pair(float& v, int32_t& id, int32_t sentinel_id) {
    const float neg_inf = __int_as_float(0xff800000);
    if (id < 0 || id >= sentinel_id || __isnanf(v) || v == neg_inf) {
        id = sentinel_id;
        v  = neg_inf;
    } else if (v == 0.0f) {
        v = 0.0f;  // Canonicalize -0.0f -> +0.0f so ties break deterministically by lowest id
    }
}

__device__ __forceinline__ Tp4FlashSampleRow tp4_ld_cg_flash(const Tp4FlashSampleRow* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 raw;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(ptr));
    Tp4FlashSampleRow r{};
    r.max_val   = __uint_as_float(raw.x);
    r.global_id = static_cast<int32_t>(raw.y);
    r.nf_flag   = raw.z;
    r._pad      = raw.w;
    return r;
#else
    return *ptr;
#endif
}

// Coherent load from peer-written RX landing buffer (NEVER __ldg / ld.global.nc).
__device__ __forceinline__ void tp4_load_cand_coherent(
    const int2* base, uint32_t idx, int32_t sentinel_id, float& v, int32_t& id) {
    const int2 e = tp4_ld_cg_int2(base + idx);
    id = e.x;
    v  = __int_as_float(e.y);
    tp4_canon_pair(v, id, sentinel_id);
}

__device__ __forceinline__ void tp4_cas_desc(float& v, int32_t& id, int xor_mask, int lane) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, xor_mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, xor_mask);
    const bool keep_better = ((lane & xor_mask) == 0);
    const bool take = keep_better ? tp4_better(ov, oi, v, id) : tp4_better(v, id, ov, oi);
    if (take) { v = ov; id = oi; }
}

// 6-stage bitonic clean of a 64-element bitonic sequence held across 32 lanes:
// lane holds elem[lane] = (v0, i0) and elem[lane + 32] = (v1, i1). Outputs descending [0..63].
__device__ __forceinline__ void tp4_bitonic_clean64_desc(
    float& v0, int32_t& i0, float& v1, int32_t& i1, int lane) {
    // Stage 0 (stride 32): register-only compare-swap
    if (tp4_better(v1, i1, v0, i0)) {
        const float tv = v0; v0 = v1; v1 = tv;
        const int32_t ti = i0; i0 = i1; i1 = ti;
    }
    // Stages 1..5 (strides 16, 8, 4, 2, 1): warp-shuffle compare-swap
#pragma unroll
    for (int j = 16; j >= 1; j >>= 1) {
        tp4_cas_desc(v0, i0, j, lane);
        tp4_cas_desc(v1, i1, j, lane);
    }
}

// Merge two register-resident sorted descending 64-element Top-64 sequences A and B into top-64 descending A:
//   Step 1: reverse B in registers via 2 __shfl_sync(31 - lane) -> B_rev[lane] = B[63 - lane], B_rev[lane+32] = B[31 - lane].
//   Step 2: C[i] = better(A[i], B_rev[i]) -> guaranteed 64-element bitonic sequence containing all true Top-64.
//   Step 3: 6-stage bitonic clean -> exact sorted descending Top-64.
__device__ __forceinline__ void tp4_bitonic_merge_two64_regs(
    float& a0, int32_t& ai0, float& a1, int32_t& ai1,
    float b0, int32_t bi0, float b1, int32_t bi1, int lane) {
    const int rev = 31 - lane;
    const float   br0  = __shfl_sync(0xFFFFFFFFu, b1, rev);
    const int32_t bri0 = __shfl_sync(0xFFFFFFFFu, bi1, rev);
    const float   br1  = __shfl_sync(0xFFFFFFFFu, b0, rev);
    const int32_t bri1 = __shfl_sync(0xFFFFFFFFu, bi0, rev);
    if (tp4_better(br0, bri0, a0, ai0)) { a0 = br0; ai0 = bri0; }
    if (tp4_better(br1, bri1, a1, ai1)) { a1 = br1; ai1 = bri1; }
    tp4_bitonic_clean64_desc(a0, ai0, a1, ai1, lane);
}

__global__ void __launch_bounds__(32) tp4_head_merge4_0ulp_agx_kernel(
    Tp4MergePtrs ptrs,
    int n_shards,
    int T,
    int32_t sentinel_id,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ argmax_out,
    uint32_t* __restrict__ m_nf_out,
    float* __restrict__ out_entropy_p1,
    uint32_t* __restrict__ all_masked_out) {
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const uint32_t row_off = static_cast<uint32_t>(t) * static_cast<uint32_t>(kTp4TopkK);

    // Load shard 0 & shard 1 directly (shard 1 loaded in reversed order to save 2 shuffles)
    float a0 = 0.0f, a1 = 0.0f;
    int32_t ai0 = sentinel_id, ai1 = sentinel_id;
    tp4_load_cand_coherent(ptrs.cand[0] + row_off, static_cast<uint32_t>(lane), sentinel_id, a0, ai0);
    tp4_load_cand_coherent(ptrs.cand[0] + row_off, static_cast<uint32_t>(lane + 32), sentinel_id, a1, ai1);

    {
        float br0 = 0.0f, br1 = 0.0f;
        int32_t bri0 = sentinel_id, bri1 = sentinel_id;
        tp4_load_cand_coherent(ptrs.cand[1] + row_off, static_cast<uint32_t>(63 - lane), sentinel_id, br0, bri0);
        tp4_load_cand_coherent(ptrs.cand[1] + row_off, static_cast<uint32_t>(31 - lane), sentinel_id, br1, bri1);
        if (tp4_better(br0, bri0, a0, ai0)) { a0 = br0; ai0 = bri0; }
        if (tp4_better(br1, bri1, a1, ai1)) { a1 = br1; ai1 = bri1; }
        tp4_bitonic_clean64_desc(a0, ai0, a1, ai1, lane);
    }

    if (n_shards == 3) {
        float cr0 = 0.0f, cr1 = 0.0f;
        int32_t cri0 = sentinel_id, cri1 = sentinel_id;
        tp4_load_cand_coherent(ptrs.cand[2] + row_off, static_cast<uint32_t>(63 - lane), sentinel_id, cr0, cri0);
        tp4_load_cand_coherent(ptrs.cand[2] + row_off, static_cast<uint32_t>(31 - lane), sentinel_id, cr1, cri1);
        if (tp4_better(cr0, cri0, a0, ai0)) { a0 = cr0; ai0 = cri0; }
        if (tp4_better(cr1, cri1, a1, ai1)) { a1 = cr1; ai1 = cri1; }
        tp4_bitonic_clean64_desc(a0, ai0, a1, ai1, lane);
    } else if (n_shards == 4) {
        float b0 = 0.0f, b1 = 0.0f;
        int32_t bi0 = sentinel_id, bi1 = sentinel_id;
        tp4_load_cand_coherent(ptrs.cand[2] + row_off, static_cast<uint32_t>(lane), sentinel_id, b0, bi0);
        tp4_load_cand_coherent(ptrs.cand[2] + row_off, static_cast<uint32_t>(lane + 32), sentinel_id, b1, bi1);

        float dr0 = 0.0f, dr1 = 0.0f;
        int32_t dri0 = sentinel_id, dri1 = sentinel_id;
        tp4_load_cand_coherent(ptrs.cand[3] + row_off, static_cast<uint32_t>(63 - lane), sentinel_id, dr0, dri0);
        tp4_load_cand_coherent(ptrs.cand[3] + row_off, static_cast<uint32_t>(31 - lane), sentinel_id, dr1, dri1);
        if (tp4_better(dr0, dri0, b0, bi0)) { b0 = dr0; bi0 = dri0; }
        if (tp4_better(dr1, dri1, b1, bi1)) { b1 = dr1; bi1 = dri1; }
        tp4_bitonic_clean64_desc(b0, bi0, b1, bi1, lane);

        // Final 2->1 merge in registers: M01 (a) + M23 (b) -> sorted Top-64.
        tp4_bitonic_merge_two64_regs(a0, ai0, a1, ai1, b0, bi0, b1, bi1, lane);
    }

    // Emit outputs
    if (out_ids != nullptr) {
        out_ids[row_off + static_cast<uint32_t>(lane)]       = ai0;
        out_ids[row_off + static_cast<uint32_t>(lane + 32)]  = ai1;
    }
    if (out_vals != nullptr) {
        out_vals[row_off + static_cast<uint32_t>(lane)]      = a0;
        out_vals[row_off + static_cast<uint32_t>(lane + 32)] = a1;
    }
    if (lane == 0) {
        const bool all_masked = (ai0 >= sentinel_id);
        if (argmax_out != nullptr)     argmax_out[t]     = all_masked ? 0 : ai0;
        if (all_masked_out != nullptr) all_masked_out[t] = all_masked ? 1u : 0u;
    }

    // Coherent OR-reduce of non-finite bitmasks across all active shards (16 words / row; ZERO LDG.E.CONSTANT)
    if (m_nf_out != nullptr && lane < kTp4NfWordsPerRow) {
        const uint32_t nf_off = static_cast<uint32_t>(t) * static_cast<uint32_t>(kTp4NfWordsPerRow) +
                                static_cast<uint32_t>(lane);
        uint32_t acc_nf = 0u;
        if (ptrs.nf[0] != nullptr) acc_nf |= tp4_ld_cg_u32(ptrs.nf[0] + nf_off);
        if (n_shards >= 2 && ptrs.nf[1] != nullptr) acc_nf |= tp4_ld_cg_u32(ptrs.nf[1] + nf_off);
        if (n_shards >= 3 && ptrs.nf[2] != nullptr) acc_nf |= tp4_ld_cg_u32(ptrs.nf[2] + nf_off);
        if (n_shards >= 4 && ptrs.nf[3] != nullptr) acc_nf |= tp4_ld_cg_u32(ptrs.nf[3] + nf_off);
        m_nf_out[nf_off] = acc_nf;
    }

    // Optional exact Top-64 (p_top1, H_bits) entropy with zero-NaN all_masked guard
    if (out_entropy_p1 != nullptr) {
        __shared__ float   s_vals[kTp4TopkK];
        __shared__ int32_t s_ids[kTp4TopkK];
        s_vals[lane]      = a0;
        s_vals[lane + 32] = a1;
        s_ids[lane]       = ai0;
        s_ids[lane + 32]  = ai1;
        __syncwarp();
        strata::agx::compute_top64_warp_entropy_p1_dev(
            s_vals, s_ids, kTp4TopkK, sentinel_id, lane,
            out_entropy_p1 + static_cast<uint32_t>(t) * 2u);
    }
}

// =================================================================================================
// 5. Exact 0.0-ULP 4-Way 16 B/row FlashSampling / Pure-Argmax Merge (`n_shards` in {2, 3, 4})
// =================================================================================================

__global__ void __launch_bounds__(64) tp4_head_merge4_flashsample_0ulp_agx_kernel(
    Tp4FlashPtrs ptrs,
    int n_shards,
    int T,
    int32_t sentinel_id,
    int32_t* __restrict__ argmax_out,
    float* __restrict__ max_val_out,
    uint32_t* __restrict__ nf_out,
    uint32_t* __restrict__ all_masked_out) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;

    float best_v = __int_as_float(0xff800000);
    int32_t best_id = sentinel_id;
    uint32_t nf_or = 0u;

    auto fold_shard = [&](const Tp4FlashSampleRow* p) {
        if (p == nullptr) return;
        const Tp4FlashSampleRow r = tp4_ld_cg_flash(p + t);  // Coherent ld.global.cg (NEVER .nc)
        nf_or |= r.nf_flag;
        float v = r.max_val;
        int32_t id = r.global_id;
        tp4_canon_pair(v, id, sentinel_id);
        if (tp4_better(v, id, best_v, best_id)) {
            best_v  = v;
            best_id = id;
        }
    };

    if (n_shards >= 1) fold_shard(ptrs.flash[0]);
    if (n_shards >= 2) fold_shard(ptrs.flash[1]);
    if (n_shards >= 3) fold_shard(ptrs.flash[2]);
    if (n_shards >= 4) fold_shard(ptrs.flash[3]);

    const bool all_masked = (best_id >= sentinel_id);
    if (argmax_out != nullptr)     argmax_out[t]     = all_masked ? 0 : best_id;
    if (max_val_out != nullptr)    max_val_out[t]    = all_masked ? __int_as_float(0xff800000) : best_v;
    if (nf_out != nullptr)         nf_out[t]         = nf_or;
    if (all_masked_out != nullptr) all_masked_out[t] = all_masked ? 1u : 0u;
}

}  // namespace

// =================================================================================================
// Host Transport Orchestrators
// =================================================================================================

bool tp4_head_bcast_q8_bar1_agx(const Tp4HeadTransportPlan& plan,
                                const void* master_xq,
                                int h0, int T,
                                void* master_stream) noexcept {
    if (master_xq == nullptr || master_stream == nullptr) return false;
    if (plan.n_shards < 2 || plan.n_shards > kTp4MaxShards) return false;
    if (T <= 0 || h0 < 0 || h0 + T > plan.max_t || plan.q8_row_bytes <= 0 || (plan.q8_row_bytes & 15) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(master_xq) & 15u) != 0u) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(master_stream);
    const size_t row_off_b = static_cast<size_t>(h0) * static_cast<size_t>(plan.q8_row_bytes);
    const size_t xfer_b    = static_cast<size_t>(T) * static_cast<size_t>(plan.q8_row_bytes);
    const uint32_t n_u4    = static_cast<uint32_t>(xfer_b >> 4);
    const bool use_relay   = (plan.relay_shard_idx >= 0 && plan.relay_shard_idx < plan.n_shards &&
                              plan.relay_shard_idx != plan.master_shard_idx && T >= 16 &&
                              plan.shards[plan.relay_shard_idx].p2p_direct);

    Tp4BcastDsts dsts{};
    dsts.n_dst = 0;

    for (int s = 0; s < plan.n_shards; ++s) {
        if (s == plan.master_shard_idx) continue;
        const auto& sd = plan.shards[s];
        if (use_relay && sd.use_relay_hop && sd.p2p_direct && sd.d_xq != nullptr && s != plan.relay_shard_idx) {
            continue;  // Forwarded by relay_shard_idx in tp4_head_relay_bcast_bar1_agx
        }
        if (sd.p2p_direct && sd.d_xq != nullptr) {
            if ((reinterpret_cast<uintptr_t>(sd.d_xq) & 15u) != 0u) return false;
            dsts.dst[dsts.n_dst] = reinterpret_cast<uint4*>(static_cast<uint8_t*>(sd.d_xq) + row_off_b);
            dsts.sem[dsts.n_dst] = sd.d_peer_bcast_sem;
            ++dsts.n_dst;
        } else if (sd.h_xq_wc_bounce != nullptr) {
            // Fail-closed non-P2P host-bounce: stage master Q8_1 -> WC pinned host buffer
            if (cudaMemcpyAsync(static_cast<uint8_t*>(sd.h_xq_wc_bounce) + row_off_b,
                                static_cast<const uint8_t*>(master_xq) + row_off_b,
                                xfer_b, cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }

    const bool use_sem = (plan.sync_mode == Tp4SyncMode::kBar1LocalSem);
    if (dsts.n_dst > 0) {
        unsigned blocks = (n_u4 <= 1024u) ? 1u : ((n_u4 <= 4096u) ? 2u : 4u);
        if (use_sem && plan.d_master_cta_ctr == nullptr) {
            blocks = 1u;  // Prevent multi-CTA deadlock when caller omits local_cta_ctr.
        }
        tp4_bcast_q8_bar1_agx_kernel<<<blocks, 256u, 0, cs>>>(
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(master_xq) + row_off_b),
            n_u4, dsts, plan.d_master_cta_ctr, plan.d_master_bcast_epoch, use_sem, /*bump_epoch=*/true);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    // Record narrow ev_bcast_ready on master_stream for kGraphEvents (and for any non-P2P host-bounce peer)
    for (int s = 0; s < plan.n_shards; ++s) {
        if (s == plan.master_shard_idx) continue;
        const auto& sd = plan.shards[s];
        if (use_relay && sd.use_relay_hop && sd.p2p_direct && sd.d_xq != nullptr && s != plan.relay_shard_idx) continue;
        if ((!use_sem || !sd.p2p_direct) && sd.ev_bcast_ready != nullptr) {
            if (cudaEventRecord(static_cast<cudaEvent_t>(sd.ev_bcast_ready), cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    return true;
}

bool tp4_head_relay_bcast_bar1_agx(const Tp4HeadTransportPlan& plan,
                                   int h0, int T,
                                   void* relay_stream) noexcept {
    if (relay_stream == nullptr) return false;
    if (plan.relay_shard_idx < 0 || plan.relay_shard_idx >= plan.n_shards ||
        plan.relay_shard_idx == plan.master_shard_idx || T < 16) {
        return true;
    }
    const auto& rsd = plan.shards[plan.relay_shard_idx];
    if (!rsd.p2p_direct || rsd.d_xq == nullptr || (reinterpret_cast<uintptr_t>(rsd.d_xq) & 15u) != 0u) return false;

    const cudaStream_t rs = static_cast<cudaStream_t>(relay_stream);
    const size_t row_off_b = static_cast<size_t>(h0) * static_cast<size_t>(plan.q8_row_bytes);
    const size_t xfer_b    = static_cast<size_t>(T) * static_cast<size_t>(plan.q8_row_bytes);
    const uint32_t n_u4    = static_cast<uint32_t>(xfer_b >> 4);

    Tp4BcastDsts dsts{};
    dsts.n_dst = 0;
    for (int s = 0; s < plan.n_shards; ++s) {
        if (s == plan.master_shard_idx || s == plan.relay_shard_idx) continue;
        const auto& sd = plan.shards[s];
        if (!sd.use_relay_hop || !sd.p2p_direct) continue;
        if (sd.d_xq != nullptr) {
            if ((reinterpret_cast<uintptr_t>(sd.d_xq) & 15u) != 0u) return false;
            dsts.dst[dsts.n_dst] = reinterpret_cast<uint4*>(static_cast<uint8_t*>(sd.d_xq) + row_off_b);
            dsts.sem[dsts.n_dst] = sd.d_peer_bcast_sem;
            ++dsts.n_dst;
        }
    }
    const bool use_sem = (plan.sync_mode == Tp4SyncMode::kBar1LocalSem);
    if (dsts.n_dst > 0) {
        unsigned blocks = (n_u4 <= 1024u) ? 1u : ((n_u4 <= 4096u) ? 2u : 4u);
        if (use_sem && plan.d_relay_cta_ctr == nullptr) {
            blocks = 1u;  // Prevent multi-CTA deadlock when caller omits local_cta_ctr.
        }
        // Forward relay shard's exact current epoch (`*rsd.d_peer_bcast_epoch`, bump_epoch=false) so mixed
        // T=16 (relay) -> T=8 (direct) -> T=16 (relay) sequences stay 100% epoch-synchronized with zero drift.
        uint32_t* relay_ep_src = (rsd.d_peer_bcast_epoch != nullptr) ? rsd.d_peer_bcast_epoch : plan.d_relay_epoch;
        tp4_bcast_q8_bar1_agx_kernel<<<blocks, 256u, 0, rs>>>(
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(rsd.d_xq) + row_off_b),
            n_u4, dsts, plan.d_relay_cta_ctr, relay_ep_src, use_sem, /*bump_epoch=*/false);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (!use_sem) {
        for (int s = 0; s < plan.n_shards; ++s) {
            if (s == plan.master_shard_idx || s == plan.relay_shard_idx) continue;
            const auto& sd = plan.shards[s];
            if (sd.use_relay_hop && sd.p2p_direct && sd.d_xq != nullptr && sd.ev_bcast_ready != nullptr) {
                if (cudaEventRecord(static_cast<cudaEvent_t>(sd.ev_bcast_ready), rs) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
    }
    return true;
}

bool tp4_head_peer_wait_bcast_agx(const Tp4HeadTransportPlan& plan,
                                  int shard_idx, int h0, int T,
                                  void* peer_stream) noexcept {
    if (peer_stream == nullptr || shard_idx < 0 || shard_idx >= plan.n_shards) return false;
    if (shard_idx == plan.master_shard_idx) return true;
    const auto& sd = plan.shards[shard_idx];
    const cudaStream_t ps = static_cast<cudaStream_t>(peer_stream);

    if (sd.p2p_direct && plan.sync_mode == Tp4SyncMode::kBar1LocalSem) {
        if (sd.d_peer_bcast_sem == nullptr || sd.d_peer_bcast_epoch == nullptr) return false;
        const uint32_t* d_abort = plan.m_ctrl ? const_cast<const uint32_t*>(reinterpret_cast<volatile uint32_t*>(&plan.m_ctrl->abort_flag)) : nullptr;
        uint32_t* d_fault = plan.m_ctrl ? const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(&plan.m_ctrl->fault_flag)) : nullptr;
        tp4_sem_wait_single_agx_kernel<<<1u, 32u, 0, ps>>>(
            sd.d_peer_bcast_sem, sd.d_peer_bcast_epoch, d_abort, d_fault, plan.timeout_ns);
        return cudaGetLastError() == cudaSuccess;
    }

    if (sd.ev_bcast_ready != nullptr) {
        if (cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(sd.ev_bcast_ready), 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    // Fail-closed non-P2P host-bounce: ONE-SHOT pull from WC host memory into peer VRAM (never multi-CTA WC read)
    if (!sd.p2p_direct && sd.h_xq_wc_bounce != nullptr && sd.d_xq != nullptr) {
        const size_t row_off_b = static_cast<size_t>(h0) * static_cast<size_t>(plan.q8_row_bytes);
        const size_t xfer_b    = static_cast<size_t>(T) * static_cast<size_t>(plan.q8_row_bytes);
        if (cudaMemcpyAsync(static_cast<uint8_t*>(sd.d_xq) + row_off_b,
                            static_cast<const uint8_t*>(sd.h_xq_wc_bounce) + row_off_b,
                            xfer_b, cudaMemcpyHostToDevice, ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool tp4_head_push_gather_bar1_agx(const Tp4HeadTransportPlan& plan,
                                   int shard_idx, int h0, int T,
                                   void* peer_stream) noexcept {
    if (peer_stream == nullptr || shard_idx < 0 || shard_idx >= plan.n_shards) return false;
    if (shard_idx == plan.master_shard_idx) return true;
    if (T <= 0 || h0 < 0 || h0 + T > plan.max_t) return false;

    const auto& sd = plan.shards[shard_idx];
    const cudaStream_t ps = static_cast<cudaStream_t>(peer_stream);
    const bool use_ll  = (sd.p2p_direct && plan.sync_mode == Tp4SyncMode::kLlUint2Flash &&
                          plan.gather_mode == Tp4HeadGatherMode::kFlashSample_16B &&
                          sd.d_master_flash_ll != nullptr && sd.d_peer_gather_epoch != nullptr);
    const bool use_sem = (sd.p2p_direct && plan.sync_mode == Tp4SyncMode::kBar1LocalSem);

    if (plan.gather_mode == Tp4HeadGatherMode::kFlashSample_16B) {
        if (sd.d_flash_local == nullptr) return false;
        if (use_ll) {
            const uint32_t n_words = static_cast<uint32_t>(T) * 4u;
            tp4_push_flash16b_ll_uint2_agx_kernel<<<1u, 256u, 0, ps>>>(
                reinterpret_cast<const uint32_t*>(sd.d_flash_local + h0),
                static_cast<uint2*>(sd.d_master_flash_ll) + static_cast<size_t>(h0) * 4u,
                n_words, sd.d_peer_gather_epoch);
            return cudaGetLastError() == cudaSuccess;
        }
        if (sd.p2p_direct && sd.d_master_flash != nullptr) {
            tp4_push_flash16b_bar1_agx_kernel<<<1u, 64u, 0, ps>>>(
                reinterpret_cast<const uint4*>(sd.d_flash_local + h0),
                reinterpret_cast<uint4*>(sd.d_master_flash + h0),
                static_cast<uint32_t>(T),
                sd.d_peer_gather_epoch, sd.d_master_gather_sem, use_sem);
            if (cudaGetLastError() != cudaSuccess) return false;
        } else if (sd.h_gather_wc_bounce != nullptr) {
            if (cudaMemcpyAsync(static_cast<Tp4FlashSampleRow*>(sd.h_gather_wc_bounce) + h0,
                                sd.d_flash_local + h0,
                                static_cast<size_t>(T) * sizeof(Tp4FlashSampleRow),
                                cudaMemcpyDeviceToHost, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        } else {
            return false;
        }
    } else {
        if (sd.d_cand_local == nullptr) return false;
        const size_t cand_off_b = static_cast<size_t>(h0) * static_cast<size_t>(kTp4TopkK) * sizeof(int2);
        const size_t cand_b     = static_cast<size_t>(T) * static_cast<size_t>(kTp4TopkK) * sizeof(int2);
        const size_t nf_off_b   = static_cast<size_t>(h0) * static_cast<size_t>(kTp4NfWordsPerRow) * sizeof(uint32_t);
        const size_t nf_b       = static_cast<size_t>(T) * static_cast<size_t>(kTp4NfWordsPerRow) * sizeof(uint32_t);
        if (sd.p2p_direct && sd.d_master_cand != nullptr) {
            tp4_push_topk64_576b_bar1_agx_kernel<<<1u, 256u, 0, ps>>>(
                reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sd.d_cand_local) + cand_off_b),
                sd.d_nf_local ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(sd.d_nf_local) + nf_off_b) : nullptr,
                reinterpret_cast<uint4*>(static_cast<uint8_t*>(sd.d_master_cand) + cand_off_b),
                sd.d_master_nf ? reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sd.d_master_nf) + nf_off_b) : nullptr,
                static_cast<uint32_t>(cand_b >> 4),
                static_cast<uint32_t>(nf_b >> 4),
                sd.d_peer_gather_epoch, sd.d_master_gather_sem, use_sem);
            if (cudaGetLastError() != cudaSuccess) return false;
        } else if (sd.h_gather_wc_bounce != nullptr) {
            uint8_t* hb = static_cast<uint8_t*>(sd.h_gather_wc_bounce);
            if (cudaMemcpyAsync(hb + cand_off_b,
                                static_cast<const uint8_t*>(sd.d_cand_local) + cand_off_b,
                                cand_b, cudaMemcpyDeviceToHost, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (sd.d_nf_local != nullptr) {
                const size_t nf_region_base = static_cast<size_t>(plan.max_t) * static_cast<size_t>(kTp4TopkK) * sizeof(int2);
                if (cudaMemcpyAsync(hb + nf_region_base + nf_off_b,
                                    reinterpret_cast<const uint8_t*>(sd.d_nf_local) + nf_off_b,
                                    nf_b, cudaMemcpyDeviceToHost, ps) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        } else {
            return false;
        }
    }

    if (!use_sem && sd.ev_gather_ready != nullptr) {
        if (cudaEventRecord(static_cast<cudaEvent_t>(sd.ev_gather_ready), ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool tp4_head_master_wait_peers_agx(const Tp4HeadTransportPlan& plan,
                                    int h0, int T,
                                    void* master_stream) noexcept {
    if (master_stream == nullptr || plan.n_shards < 2 || plan.n_shards > kTp4MaxShards) return false;
    if (T <= 0 || h0 < 0 || h0 + T > plan.max_t) return false;
    const cudaStream_t ms = static_cast<cudaStream_t>(master_stream);
    const bool use_sem = (plan.sync_mode == Tp4SyncMode::kBar1LocalSem);
    const bool use_ll  = (plan.sync_mode == Tp4SyncMode::kLlUint2Flash &&
                          plan.gather_mode == Tp4HeadGatherMode::kFlashSample_16B);

    Tp4SemWaitList wlist{};
    wlist.n_sem = 0;
    Tp4LlFlashWaitList ll_list{};
    ll_list.n_peers = 0;

    for (int s = 0; s < plan.n_shards; ++s) {
        if (s == plan.master_shard_idx) continue;
        const auto& sd = plan.shards[s];
        if (sd.p2p_direct && use_ll && sd.d_master_flash_ll != nullptr && sd.d_master_flash != nullptr) {
            ll_list.src_ll[ll_list.n_peers] =
                static_cast<const uint2*>(sd.d_master_flash_ll) + static_cast<size_t>(h0) * 4u;
            ll_list.dst_words[ll_list.n_peers] =
                reinterpret_cast<uint32_t*>(sd.d_master_flash + h0);
            ++ll_list.n_peers;
        } else if (sd.p2p_direct && use_sem) {
            if (sd.d_master_gather_sem == nullptr) return false;
            wlist.sem[wlist.n_sem++] = sd.d_master_gather_sem;
        } else {
            if (sd.ev_gather_ready != nullptr) {
                if (cudaStreamWaitEvent(ms, static_cast<cudaEvent_t>(sd.ev_gather_ready), 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
            if (!sd.p2p_direct && sd.h_gather_wc_bounce != nullptr) {
                if (plan.gather_mode == Tp4HeadGatherMode::kFlashSample_16B) {
                    if (sd.d_master_flash != nullptr) {
                        if (cudaMemcpyAsync(sd.d_master_flash + h0,
                                            static_cast<const Tp4FlashSampleRow*>(sd.h_gather_wc_bounce) + h0,
                                            static_cast<size_t>(T) * sizeof(Tp4FlashSampleRow),
                                            cudaMemcpyHostToDevice, ms) != cudaSuccess) {
                            (void) cudaGetLastError();
                            return false;
                        }
                    }
                } else {
                    const size_t cand_off_b = static_cast<size_t>(h0) * static_cast<size_t>(kTp4TopkK) * sizeof(int2);
                    const size_t cand_b     = static_cast<size_t>(T) * static_cast<size_t>(kTp4TopkK) * sizeof(int2);
                    const uint8_t* hb       = static_cast<const uint8_t*>(sd.h_gather_wc_bounce);
                    if (sd.d_master_cand != nullptr) {
                        if (cudaMemcpyAsync(static_cast<uint8_t*>(sd.d_master_cand) + cand_off_b,
                                            hb + cand_off_b, cand_b, cudaMemcpyHostToDevice, ms) != cudaSuccess) {
                            (void) cudaGetLastError();
                            return false;
                        }
                    }
                    if (sd.d_master_nf != nullptr) {
                        const size_t nf_region_base = static_cast<size_t>(plan.max_t) * static_cast<size_t>(kTp4TopkK) * sizeof(int2);
                        const size_t nf_off_b = static_cast<size_t>(h0) * static_cast<size_t>(kTp4NfWordsPerRow) * sizeof(uint32_t);
                        const size_t nf_b     = static_cast<size_t>(T) * static_cast<size_t>(kTp4NfWordsPerRow) * sizeof(uint32_t);
                        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(sd.d_master_nf) + nf_off_b,
                                            hb + nf_region_base + nf_off_b, nf_b, cudaMemcpyHostToDevice, ms) != cudaSuccess) {
                            (void) cudaGetLastError();
                            return false;
                        }
                    }
                }
            }
        }
    }

    if (ll_list.n_peers > 0) {
        if (plan.d_master_gather_epoch == nullptr) return false;
        const uint32_t* d_abort = plan.m_ctrl ? const_cast<const uint32_t*>(reinterpret_cast<volatile uint32_t*>(&plan.m_ctrl->abort_flag)) : nullptr;
        uint32_t* d_fault = plan.m_ctrl ? const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(&plan.m_ctrl->fault_flag)) : nullptr;
        const uint32_t n_words = static_cast<uint32_t>(T) * 4u;
        tp4_wait_unpack_flash16b_ll_uint2_agx_kernel<<<1u, 256u, 0, ms>>>(
            ll_list, n_words, plan.d_master_gather_epoch, d_abort, d_fault, plan.timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    if (wlist.n_sem > 0) {
        if (plan.d_master_gather_epoch == nullptr) return false;
        const uint32_t* d_abort = plan.m_ctrl ? const_cast<const uint32_t*>(reinterpret_cast<volatile uint32_t*>(&plan.m_ctrl->abort_flag)) : nullptr;
        uint32_t* d_fault = plan.m_ctrl ? const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(&plan.m_ctrl->fault_flag)) : nullptr;
        tp4_sem_wait_multi_agx_kernel<<<1u, 32u, 0, ms>>>(
            wlist, plan.d_master_gather_epoch, d_abort, d_fault, plan.timeout_ns);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

bool tp4_head_merge4_0ulp_agx(const void* const master_cands[kTp4MaxShards],
                              const uint32_t* const master_nfs[kTp4MaxShards],
                              int n_shards, int T, int full_n_vocab,
                              int32_t* out_ids, float* out_vals,
                              int32_t* argmax_out, uint32_t* m_nf_out,
                              float* out_entropy_p1, uint32_t* all_masked_out,
                              void* master_stream) noexcept {
    if (master_cands == nullptr || master_stream == nullptr) return false;
    if (n_shards < 2 || n_shards > kTp4MaxShards || T <= 0 || T > kTp4MaxT) return false;

    Tp4MergePtrs ptrs{};
    for (int s = 0; s < n_shards; ++s) {
        if (master_cands[s] == nullptr) return false;
        ptrs.cand[s] = static_cast<const int2*>(master_cands[s]);
        ptrs.nf[s]   = (master_nfs != nullptr) ? master_nfs[s] : nullptr;
    }
    const int32_t sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    tp4_head_merge4_0ulp_agx_kernel<<<static_cast<unsigned>(T), 32u, 0, static_cast<cudaStream_t>(master_stream)>>>(
        ptrs, n_shards, T, sentinel_id, out_ids, out_vals, argmax_out, m_nf_out, out_entropy_p1, all_masked_out);
    return cudaGetLastError() == cudaSuccess;
}

bool tp4_head_merge4_flashsample_0ulp_agx(const Tp4FlashSampleRow* const master_flash[kTp4MaxShards],
                                          int n_shards, int T, int full_n_vocab,
                                          int32_t* argmax_out, float* max_val_out,
                                          uint32_t* nf_out, uint32_t* all_masked_out,
                                          void* master_stream) noexcept {
    if (master_flash == nullptr || master_stream == nullptr) return false;
    if (n_shards < 2 || n_shards > kTp4MaxShards || T <= 0 || T > kTp4MaxT) return false;

    Tp4FlashPtrs ptrs{};
    for (int s = 0; s < n_shards; ++s) {
        if (master_flash[s] == nullptr) return false;
        ptrs.flash[s] = master_flash[s];
    }
    const int32_t sentinel_id = (full_n_vocab > 0) ? full_n_vocab : INT_MAX;
    const unsigned blocks = static_cast<unsigned>((T + 63) / 64);
    tp4_head_merge4_flashsample_0ulp_agx_kernel<<<blocks, 64u, 0, static_cast<cudaStream_t>(master_stream)>>>(
        ptrs, n_shards, T, sentinel_id, argmax_out, max_val_out, nf_out, all_masked_out);
    return cudaGetLastError() == cudaSuccess;
}

bool tp4_head_push_flash16_ll_uint2_agx(const void* src_flash16_h0,
                                        void* dst_master_ll_h0,
                                        int T,
                                        uint32_t* d_peer_gather_epoch,
                                        void* peer_stream) noexcept {
    if (src_flash16_h0 == nullptr || dst_master_ll_h0 == nullptr ||
        d_peer_gather_epoch == nullptr || peer_stream == nullptr) {
        return false;
    }
    if (T <= 0 || T > kTp4MaxT) return false;
    if (((reinterpret_cast<uintptr_t>(src_flash16_h0) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst_master_ll_h0) & 7u) != 0u)) {
        return false;
    }
    const uint32_t n_words = static_cast<uint32_t>(T) * 4u;
    tp4_push_flash16b_ll_uint2_agx_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(peer_stream)>>>(
        static_cast<const uint32_t*>(src_flash16_h0),
        static_cast<uint2*>(dst_master_ll_h0),
        n_words, d_peer_gather_epoch);
    return cudaGetLastError() == cudaSuccess;
}

bool tp4_head_wait_unpack_flash16_ll_uint2_agx(const void* const src_ll_h0[kTp4MaxShards],
                                               void* const dst_flash16_h0[kTp4MaxShards],
                                               int n_peers,
                                               int T,
                                               uint32_t* d_master_gather_epoch,
                                               const Bar1P2pHostCtrl* m_ctrl,
                                               uint64_t timeout_ns,
                                               void* master_stream) noexcept {
    if (src_ll_h0 == nullptr || dst_flash16_h0 == nullptr ||
        d_master_gather_epoch == nullptr || master_stream == nullptr) {
        return false;
    }
    if (n_peers <= 0 || n_peers > kTp4MaxShards || T <= 0 || T > kTp4MaxT) return false;
    if ((reinterpret_cast<uintptr_t>(d_master_gather_epoch) & 3u) != 0u) return false;
    if (m_ctrl != nullptr && (reinterpret_cast<uintptr_t>(m_ctrl) & 3u) != 0u) return false;
    Tp4LlFlashWaitList ll_list{};
    ll_list.n_peers = n_peers;
    for (int p = 0; p < n_peers; ++p) {
        if (src_ll_h0[p] == nullptr || dst_flash16_h0[p] == nullptr) return false;
        if (((reinterpret_cast<uintptr_t>(src_ll_h0[p]) & 7u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(dst_flash16_h0[p]) & 3u) != 0u)) {
            return false;
        }
        ll_list.src_ll[p]    = static_cast<const uint2*>(src_ll_h0[p]);
        ll_list.dst_words[p] = static_cast<uint32_t*>(dst_flash16_h0[p]);
    }
    const uint32_t* d_abort = m_ctrl
        ? const_cast<const uint32_t*>(reinterpret_cast<const volatile uint32_t*>(&m_ctrl->abort_flag))
        : nullptr;
    uint32_t* d_fault = m_ctrl
        ? const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(&m_ctrl->fault_flag))
        : nullptr;
    const uint32_t n_words = static_cast<uint32_t>(T) * 4u;
    tp4_wait_unpack_flash16b_ll_uint2_agx_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(master_stream)>>>(
        ll_list, n_words, d_master_gather_epoch, d_abort, d_fault, timeout_ns);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
