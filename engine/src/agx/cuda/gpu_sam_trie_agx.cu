// src/agx/cuda/gpu_sam_trie_agx.cu - < 28 MiB GPU-Resident Lock-Free Rolling N-Gram Hash-Trie
// for 0-CPU-Sync Lookahead Drafting (`STRATA_GPU_SAM_TRIE=1`, `STRATA_GPU_SAM_ARCTIC_SHARED=1`,
// and `STRATA_MTP_SAM_DIRECT_HANDOFF=1` CUDA 12.4+ CU_GRAPH_COND_TYPE_IF, all default=0).
//
// Self-contained -rdc=false CUDA sidecar TU compiled into `strata_kernels` (strict integer ops,
// zero -use_fast_math, 0 STACK / 0 LOCAL spills across sm_86 and sm_89).

#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::agx::cuda {
namespace {

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_SAM_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_SAM_GRID_CONSTANT const
#endif

__device__ __forceinline__ void sam_atomic_insert_4way(uint64_t* __restrict__ table,
                                                       uint32_t set_idx,
                                                       uint64_t packed,
                                                       uint32_t start_way) {
    uint64_t* const set_ptr = table + (static_cast<size_t>(set_idx) << 2);
    const volatile uint64_t* const vptr = set_ptr;
    const uint64_t want_k = gpu_sam::entry_key_bits(packed);
    const uint32_t new_pos = gpu_sam::entry_pos24(packed);
    for (int attempt = 0; attempt < 4; ++attempt) {
        const uint64_t w0 = vptr[0];
        const uint64_t w1 = vptr[1];
        const uint64_t w2 = vptr[2];
        const uint64_t w3 = vptr[3];
        const uint32_t way = gpu_sam::select_insert_way(w0, w1, w2, w3, want_k, start_way);
        const uint64_t old_v = (way == 0u) ? w0 : ((way == 1u) ? w1 : ((way == 2u) ? w2 : w3));
        if (gpu_sam::entry_key_bits(old_v) == want_k && gpu_sam::entry_pos24(old_v) >= new_pos) {
            return;
        }
        const uint64_t got = static_cast<uint64_t>(atomicCAS(
            reinterpret_cast<unsigned long long*>(set_ptr + way),
            static_cast<unsigned long long>(old_v),
            static_cast<unsigned long long>(packed)));
        if (got == old_v) return;
    }
}

// =================================================================================================
// 1. O(1) CUDA-Graph-Capturable Epoch-Bump Reset Kernels (Local Slots & Arctic Shared Corpus)
// =================================================================================================

__launch_bounds__(32, 1)
__global__ void gpu_sam_reset_slots_agx_kernel(GpuSamTrieDevView view,
                                               STRATA_AGX_SAM_GRID_CONSTANT GpuSamResetBatch batch) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= batch.n_slots || tid >= static_cast<int>(kGpuSamMaxSlots)) return;
    const uint32_t slot_id = static_cast<uint32_t>(batch.slot_ids[tid]);
    if (slot_id >= kGpuSamMaxSlots) return;

    GpuSamSlotMeta& m = view.meta[slot_id];
    const uint32_t next_ep = m.epoch + 1u;
    m.total_len = 0u;
    m.epoch = (next_ep == 0u) ? 1u : next_ep;
    m.last_match_pos = kGpuSamInvalidPos;
    m.last_match_len_at = 0u;
    m.last_lcs = 0u;
    m.active = 0u;

    GpuSamLookupResult& r = view.out[slot_id];
#pragma unroll
    for (int k = 0; k < kGpuSamMaxDrafts; ++k) r.draft_toks[k] = -1;
    r.n_drafts = 0;
    r.lcs_len = 0;
    r.matched_flag = 0u;
    r.match_pos = kGpuSamInvalidPos;
}

__launch_bounds__(32, 1)
__global__ void gpu_sam_reset_shared_agx_kernel(GpuSamTrieDevView view, uint32_t new_adapter_epoch) {
    if (threadIdx.x != 0 || view.shared_active == 0u) return;
    GpuSamSharedMeta* sm = view.shared_meta_ptr();
    sm->valid_min_pos = sm->total_len;
    sm->adapter_epoch = (new_adapter_epoch == 0u) ? 1u : new_adapter_epoch;
    sm->active = 1u;
}

// =================================================================================================
// 2. Parallel Bulk Prompt Ingest Kernels (Local Ring + Optional Arctic 1M Shared Corpus)
// =================================================================================================

__launch_bounds__(256, 2)
__global__ void gpu_sam_ingest_prompt_ring_agx_kernel(GpuSamTrieDevView view,
                                                      uint32_t slot_id,
                                                      const int32_t* __restrict__ d_toks,
                                                      uint32_t n_toks) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_toks) return;
    const uint32_t old_len = view.meta[slot_id].total_len;
    const uint32_t base_len = (old_len + n_toks >= kGpuSamMaxPos24) ? 0u : old_len;
    uint8_t* const slot_ring = view.local_ring_ptr(slot_id);
    const uint32_t lmask = view.local_ring_mask();
    gpu_sam::store_tok24(slot_ring, (base_len + idx) & lmask, d_toks[idx]);
}

__launch_bounds__(256, 2)
__global__ void gpu_sam_ingest_prompt_agx_kernel(GpuSamTrieDevView view,
                                                 uint32_t slot_id,
                                                 uint32_t n_toks) {
    __shared__ uint32_t s_set[256];
    __shared__ uint32_t s_tag[256];
    __shared__ int32_t  s_next[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * 256u + tid;

    const uint32_t lcap = view.local_ring_cap();
    const uint32_t lmask = view.local_ring_mask();
    const uint32_t raw_old = view.meta[slot_id].total_len;
    const bool rolled = (raw_old + n_toks >= kGpuSamMaxPos24);
    const uint32_t old_len = rolled ? 0u : raw_old;
    const uint32_t raw_ep = view.meta[slot_id].epoch + (rolled ? 1u : 0u);
    const uint32_t epoch = (raw_ep == 0u) ? 1u : raw_ep;
    const uint32_t new_len = old_len + n_toks;
    const uint32_t ring_min = (new_len > lcap) ? (new_len - lcap) : 0u;
    const uint32_t pos_begin = max(ring_min, (old_len > 0u) ? (old_len - 1u) : 0u);
    const uint32_t pos_end = (new_len > 0u) ? (new_len - 1u) : 0u;
    const uint32_t count = (pos_end > pos_begin) ? (pos_end - pos_begin) : 0u;

    const uint8_t* const slot_ring = view.local_ring_ptr(slot_id);
    const bool valid_pos = (gid < count);
    const uint32_t pos = pos_begin + gid;
    s_next[tid] = valid_pos ? gpu_sam::load_tok24(slot_ring, (pos + 1u) & lmask) : -1;

#pragma unroll
    for (int o = 0; o < kGpuSamNumOrders; ++o) {
        const int ord = gpu_sam::order_len(o);
        uint32_t set_idx = 0xFFFFFFFFu;
        uint32_t tag32 = 0u;
        uint32_t way_hint = 0u;
        bool active = valid_pos && (pos >= ring_min + static_cast<uint32_t>(ord - 1));
        if (active) {
            active = gpu_sam::hash_ngram_ring_masked(
                slot_ring, pos, ord, lmask, slot_id, epoch, static_cast<uint32_t>(o),
                set_idx, tag32, way_hint);
        }
        s_set[tid] = active ? set_idx : 0xFFFFFFFFu;
        s_tag[tid] = tag32;
        __syncthreads();

        if (active) {
            const int32_t nt = s_next[tid];
            bool dup_ahead = false;
            if (tid + 1u < 256u && s_set[tid + 1u] == set_idx && s_tag[tid + 1u] == tag32 && s_next[tid + 1u] == nt) dup_ahead = true;
            else if (tid + 2u < 256u && s_set[tid + 2u] == set_idx && s_tag[tid + 2u] == tag32 && s_next[tid + 2u] == nt) dup_ahead = true;
            else if (tid + 3u < 256u && s_set[tid + 3u] == set_idx && s_tag[tid + 3u] == tag32 && s_next[tid + 3u] == nt) dup_ahead = true;
            else if (tid + 4u < 256u && s_set[tid + 4u] == set_idx && s_tag[tid + 4u] == tag32 && s_next[tid + 4u] == nt) dup_ahead = true;

            if (!dup_ahead) {
                const uint32_t start_w = (way_hint ^ slot_id ^ pos) & 3u;
                const uint64_t packed = gpu_sam::pack_entry64(tag32, slot_id, static_cast<uint32_t>(o), pos);
                sam_atomic_insert_4way(view.table, set_idx, packed, start_w);
            }
        }
        __syncthreads();
    }
}

__launch_bounds__(32, 1)
__global__ void gpu_sam_ingest_prompt_commit_meta_agx_kernel(GpuSamTrieDevView view,
                                                             uint32_t slot_id,
                                                             uint32_t n_toks) {
    if (threadIdx.x != 0) return;
    GpuSamSlotMeta& m = view.meta[slot_id];
    if (m.total_len + n_toks >= kGpuSamMaxPos24) {
        m.total_len = 0u;
        const uint32_t ep = m.epoch + 1u;
        m.epoch = (ep == 0u) ? 1u : ep;
        m.last_match_pos = kGpuSamInvalidPos;
        m.last_match_len_at = 0u;
        m.last_lcs = 0u;
    }
    m.total_len += n_toks;
    m.active = 1u;
}

__launch_bounds__(256, 2)
__global__ void gpu_sam_ingest_prompt_shared_ring_agx_kernel(GpuSamTrieDevView view,
                                                             const int32_t* __restrict__ d_toks,
                                                             uint32_t n_toks,
                                                             uint32_t adapter_epoch) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n_toks || view.shared_active == 0u) return;
    const GpuSamSharedMeta* sm = view.shared_meta_ptr();
    const uint32_t old_len = sm->total_len;
    const uint32_t total_claim = n_toks + 1u;
    const uint32_t base_len = (old_len + total_claim >= kGpuSamMaxPos24) ? 0u : old_len;
    const uint32_t ad_ep = (adapter_epoch == 0u) ? 1u : adapter_epoch;
    uint8_t* const sh_ring = view.shared_ring_ptr();
    uint32_t* const sh_ep = view.shared_epoch_ptr();
    const uint32_t rp = (base_len + idx) & kGpuSamArcticSharedMask;
    if (idx == n_toks) {
        // Trailing slice-boundary sentinel prevents backward LCS & forward draft bleed across slices.
        gpu_sam::store_tok24(sh_ring, rp, -1);
        sh_ep[rp] = 0u;
    } else {
        gpu_sam::store_tok24(sh_ring, rp, d_toks[idx]);
        sh_ep[rp] = ad_ep;
    }
}

__launch_bounds__(256, 2)
__global__ void gpu_sam_ingest_prompt_shared_idx_agx_kernel(GpuSamTrieDevView view,
                                                            uint32_t n_toks,
                                                            uint32_t adapter_epoch) {
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    if (view.shared_active == 0u || n_toks <= 1u) return;
    const GpuSamSharedMeta* sm = view.shared_meta_ptr();
    const uint32_t old_len = sm->total_len;
    const uint32_t total_claim = n_toks + 1u;
    const uint32_t base_len = (old_len + total_claim >= kGpuSamMaxPos24) ? 0u : old_len;
    const uint32_t count = n_toks - 1u;
    if (gid >= count) return;
    const uint32_t pos = base_len + gid;
    const uint32_t ad_ep = (adapter_epoch == 0u) ? 1u : adapter_epoch;
    const uint8_t* const sh_ring = view.shared_ring_ptr();

#pragma unroll
    for (int o = 0; o < kGpuSamNumOrders; ++o) {
        const int ord = gpu_sam::order_len(o);
        if (pos < base_len + static_cast<uint32_t>(ord - 1)) continue;
        uint32_t set_idx = 0xFFFFFFFFu, tag32 = 0u, way_hint = 0u;
        if (gpu_sam::hash_ngram_ring_masked(sh_ring, pos, ord, kGpuSamArcticSharedMask,
                                            kGpuSamSharedSlotId, ad_ep, static_cast<uint32_t>(o),
                                            set_idx, tag32, way_hint)) {
            const uint32_t start_w = (way_hint ^ kGpuSamSharedSlotId ^ pos) & 3u;
            const uint64_t packed = gpu_sam::pack_entry64(tag32, kGpuSamSharedSlotId, static_cast<uint32_t>(o), pos);
            sam_atomic_insert_4way(view.table, set_idx, packed, start_w);
        }
    }
}

__launch_bounds__(32, 1)
__global__ void gpu_sam_ingest_prompt_shared_commit_agx_kernel(GpuSamTrieDevView view,
                                                               uint32_t n_toks,
                                                               uint32_t adapter_epoch) {
    if (threadIdx.x != 0 || view.shared_active == 0u) return;
    GpuSamSharedMeta* sm = view.shared_meta_ptr();
    const uint32_t total_claim = n_toks + 1u;
    if (sm->total_len + total_claim >= kGpuSamMaxPos24) {
        sm->total_len = 0u;
        sm->valid_min_pos = 0u;
    }
    sm->total_len += total_claim;
    sm->adapter_epoch = (adapter_epoch == 0u) ? 1u : adapter_epoch;
    sm->active = 1u;
}

// =================================================================================================
// 3. Kernel A: < 15 us 0-CPU-Sync Accepted Verdict Ingest (Local + Race-Free Disjoint Arctic Slice)
// =================================================================================================

__launch_bounds__(128, 4)
__global__ void gpu_sam_ingest_accepted_agx_kernel(GpuSamTrieDevView view,
                                                   STRATA_AGX_SAM_GRID_CONSTANT GpuSamIngestBatch batch) {
    const int bi = static_cast<int>(blockIdx.x);
    if (bi >= batch.n_slots || bi >= static_cast<int>(kGpuSamMaxSlots)) return;
    const uint32_t slot_id = static_cast<uint32_t>(batch.slot_ids[bi]);
    const int32_t* const verdict_toks = batch.verdict_toks[bi];
    if (slot_id >= kGpuSamMaxSlots || verdict_toks == nullptr) return;

    __shared__ uint32_t s_old_len;
    __shared__ uint32_t s_epoch;
    __shared__ int32_t  s_n_acc;
    __shared__ uint32_t s_sh_base;
    __shared__ uint32_t s_sh_pfx_len;
    __shared__ int32_t  s_sh_pfx[kGpuSamArcticMaxPrefix];
    __shared__ uint32_t s_set[kGpuSamMaxIngestStep * kGpuSamNumOrders];
    __shared__ uint32_t s_start_w[kGpuSamMaxIngestStep * kGpuSamNumOrders];
    __shared__ uint64_t s_packed[kGpuSamMaxIngestStep * kGpuSamNumOrders];

    const uint32_t lcap = view.local_ring_cap();
    const uint32_t lmask = view.local_ring_mask();
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        const int32_t* const n_ptr = batch.n_acc_dev[bi];
        const int32_t raw_n = (n_ptr != nullptr) ? *n_ptr : batch.fixed_n_acc[bi];
        const int32_t cap = min((batch.max_n_acc[bi] > 0) ? batch.max_n_acc[bi] : kGpuSamMaxIngestStep,
                                kGpuSamMaxIngestStep);
        const int32_t n_acc = max(0, min(raw_n, cap));
        s_n_acc = n_acc;

        GpuSamSlotMeta& m = view.meta[slot_id];
        uint32_t cur_len = m.total_len;
        uint32_t cur_ep = (m.epoch == 0u) ? 1u : m.epoch;
        if (n_acc > 0 && cur_len + static_cast<uint32_t>(n_acc) >= kGpuSamMaxPos24) {
            cur_len = 0u;
            cur_ep = (cur_ep + 1u == 0u) ? 1u : (cur_ep + 1u);
            m.last_match_pos = kGpuSamInvalidPos;
            m.last_match_len_at = 0u;
            m.last_lcs = 0u;
        }
        s_old_len = cur_len;
        s_epoch = cur_ep;
        const uint32_t old_min = (cur_len > lcap) ? (cur_len - lcap) : 0u;
        s_sh_pfx_len = min(kGpuSamArcticMaxPrefix, cur_len - old_min);
        s_sh_base = kGpuSamInvalidPos;
    }
    __syncthreads();

    const int32_t n_acc = s_n_acc;
    if (n_acc <= 0) return;

    const uint32_t old_len = s_old_len;
    const uint32_t epoch = s_epoch;
    const uint32_t pfx_len = s_sh_pfx_len;
    uint8_t* const slot_ring = view.local_ring_ptr(slot_id);

    // Save up to 7 trailing local context tokens BEFORE writing new tokens (for race-free disjoint Arctic slice).
    if (view.shared_active != 0u && batch.arctic_shared != 0u && tid < static_cast<int>(pfx_len)) {
        s_sh_pfx[tid] = gpu_sam::load_tok24(
            slot_ring, (old_len - pfx_len + static_cast<uint32_t>(tid)) & lmask);
    }
    __syncthreads();

    // Step 1: Append newly accepted verdict tokens [0..n_acc-1] into slot's local 24-bit ring
    if (tid < n_acc) {
        gpu_sam::store_tok24(slot_ring, (old_len + static_cast<uint32_t>(tid)) & lmask, verdict_toks[tid]);
    }
    __syncthreads();

    const uint32_t new_len = old_len + static_cast<uint32_t>(n_acc);
    const uint32_t ring_min = (new_len > lcap) ? (new_len - lcap) : 0u;
    const uint32_t pos_begin = max(ring_min, (old_len > 0u) ? (old_len - 1u) : 0u);
    const uint32_t pos_end = (new_len > 0u) ? (new_len - 1u) : 0u;
    const int32_t n_pos = (pos_end > pos_begin)
                              ? min(static_cast<int32_t>(pos_end - pos_begin), kGpuSamMaxIngestStep)
                              : 0;

    // Step 2: Parallel local hash computation across (n_pos x 4 orders <= 128) threads
    const int32_t total_pairs = n_pos * kGpuSamNumOrders;
    if (tid < total_pairs) {
        const int32_t pi = tid >> 2;
        const int o = tid & 3;
        const uint32_t pos = pos_begin + static_cast<uint32_t>(pi);
        const int ord = gpu_sam::order_len(o);
        uint32_t set_idx = 0xFFFFFFFFu, tag32 = 0u, way_hint = 0u;
        if (pos >= ring_min + static_cast<uint32_t>(ord - 1) &&
            gpu_sam::hash_ngram_ring_masked(slot_ring, pos, ord, lmask, slot_id, epoch,
                                            static_cast<uint32_t>(o), set_idx, tag32, way_hint)) {
            s_set[tid] = set_idx;
            s_start_w[tid] = (way_hint ^ slot_id ^ pos) & 3u;
            s_packed[tid] = gpu_sam::pack_entry64(tag32, slot_id, static_cast<uint32_t>(o), pos);
        } else {
            s_set[tid] = 0xFFFFFFFFu;
            s_start_w[tid] = 0u;
            s_packed[tid] = 0ull;
        }
    }
    __syncthreads();

    // Step 3: Commit local N-grams in deterministic ascending-pos order per order
    if (tid < kGpuSamNumOrders) {
        const int o = tid;
        for (int32_t pi = 0; pi < n_pos; ++pi) {
            const int idx = (pi << 2) | o;
            const uint32_t set_idx = s_set[idx];
            if (set_idx == 0xFFFFFFFFu) continue;
            sam_atomic_insert_4way(view.table, set_idx, s_packed[idx], s_start_w[idx]);
        }
    }
    if (tid == 0) {
        GpuSamSlotMeta& m = view.meta[slot_id];
        m.total_len = new_len;
        m.epoch = epoch;
        m.active = 1u;
    }

    // Step 4 (Optional Tenant-Scoped Arctic Dual-Tree): Race-free disjoint CTA slice ingest into shared 1M ring!
    // Each CTA claims its OWN disjoint [sh_base .. sh_base + pfx_len + n_acc) via atomicCAS, stamps
    // its OWN per-slot tenant key (`slot_ep`) into per-token `sh_ep[rp]`, and hashes STRICTLY inside its own
    // slice (0 inter-CTA RAW hazards, 0 cross-tenant bleed; fail-closed skip when `slot_ep == 0`).
    const uint32_t ad_ep = gpu_sam::resolve_shared_tenant_key(
        batch.tenant_keys[bi], batch.adapter_epoch, batch.strict_tenant_isolation);
    if (view.shared_active != 0u && batch.arctic_shared != 0u && ad_ep != kGpuSamNoTenantKey) {
        __syncthreads();
        const uint32_t slice_n = pfx_len + static_cast<uint32_t>(n_acc);
        const uint32_t total_claim = slice_n + 1u;  // +1 trailing slice-boundary sentinel (-1, ep=0)
        if (tid == 0) {
            GpuSamSharedMeta* sm = view.shared_meta_ptr();
            // Lock-free atomicCAS wrap-reset at 24-bit position cap (matches HostRef, zero 16.7M wedge!).
            uint32_t old_len = sm->total_len;
            uint32_t claimed = 0u;
            for (;;) {
                const uint32_t base = (old_len + total_claim >= kGpuSamMaxPos24) ? 0u : old_len;
                const uint32_t next = base + total_claim;
                const uint32_t prev = atomicCAS(&sm->total_len, old_len, next);
                if (prev == old_len) {
                    if (base == 0u && old_len != 0u) {
                        atomicExch(&sm->valid_min_pos, 0u);
                    }
                    claimed = base;
                    break;
                }
                old_len = prev;
            }
            s_sh_base = claimed;
            if (batch.strict_tenant_isolation == 0u) sm->adapter_epoch = ad_ep;
            sm->active = 1u;
        }
        __syncthreads();

        const uint32_t sh_base = s_sh_base;
        if (sh_base != kGpuSamInvalidPos && slice_n > 0u) {
            uint8_t* const sh_ring = view.shared_ring_ptr();
            uint32_t* const sh_ep = view.shared_epoch_ptr();
            if (static_cast<uint32_t>(tid) <= slice_n) {
                const uint32_t rp = (sh_base + static_cast<uint32_t>(tid)) & kGpuSamArcticSharedMask;
                if (static_cast<uint32_t>(tid) == slice_n) {
                    gpu_sam::store_tok24(sh_ring, rp, -1);
                    sh_ep[rp] = 0u;
                } else {
                    const int32_t tok = (static_cast<uint32_t>(tid) < pfx_len)
                                            ? s_sh_pfx[tid]
                                            : verdict_toks[tid - static_cast<int>(pfx_len)];
                    gpu_sam::store_tok24(sh_ring, rp, tok);
                    sh_ep[rp] = ad_ep;
                }
            }
            __syncthreads();

            const uint32_t sh_pos_begin = (pfx_len > 0u) ? (sh_base + pfx_len - 1u) : sh_base;
            const uint32_t sh_pos_end = sh_base + slice_n - 1u;
            const int32_t n_sh_pos = (sh_pos_end > sh_pos_begin)
                                         ? min(static_cast<int32_t>(sh_pos_end - sh_pos_begin), kGpuSamMaxIngestStep)
                                         : 0;
            const int32_t sh_pairs = n_sh_pos * kGpuSamNumOrders;
            if (tid < sh_pairs) {
                const int32_t pi = tid >> 2;
                const int o = tid & 3;
                const uint32_t pos = sh_pos_begin + static_cast<uint32_t>(pi);
                const int ord = gpu_sam::order_len(o);
                uint32_t set_idx = 0xFFFFFFFFu, tag32 = 0u, way_hint = 0u;
                // Strictly bounded >= sh_base -> NEVER reads outside this CTA's disjoint slice!
                if (pos >= sh_base + static_cast<uint32_t>(ord - 1) &&
                    gpu_sam::hash_ngram_ring_masked(sh_ring, pos, ord, kGpuSamArcticSharedMask,
                                                    kGpuSamSharedSlotId, ad_ep, static_cast<uint32_t>(o),
                                                    set_idx, tag32, way_hint)) {
                    s_set[tid] = set_idx;
                    s_start_w[tid] = (way_hint ^ kGpuSamSharedSlotId ^ pos) & 3u;
                    s_packed[tid] = gpu_sam::pack_entry64(tag32, kGpuSamSharedSlotId, static_cast<uint32_t>(o), pos);
                } else {
                    s_set[tid] = 0xFFFFFFFFu;
                    s_start_w[tid] = 0u;
                    s_packed[tid] = 0ull;
                }
            }
            __syncthreads();

            if (tid < kGpuSamNumOrders) {
                const int o = tid;
                for (int32_t pi = 0; pi < n_sh_pos; ++pi) {
                    const int idx = (pi << 2) | o;
                    const uint32_t set_idx = s_set[idx];
                    if (set_idx == 0xFFFFFFFFu) continue;
                    sam_atomic_insert_4way(view.table, set_idx, s_packed[idx], s_start_w[idx]);
                }
            }
        }
    }
}

// =================================================================================================
// 4. Kernel B: < 15 us 0-CPU-Sync Lookup (Local + Arctic Shared + Direct CU_GRAPH_COND_TYPE_IF)
// =================================================================================================

__device__ __forceinline__ uint64_t sam_warp_eval_4cands_local(
    const uint8_t* __restrict__ slot_ring,
    uint32_t ring_mask,
    const int32_t* __restrict__ s_tail_slot,
    uint32_t total_len,
    uint32_t ring_min,
    uint32_t avail_tail,
    int req_ord,
    int k_draft,
    int min_lcs_conf,
    int min_drafts_conf,
    bool cand_valid,
    uint32_t cand_pos,
    int lane) {
    const int sub = lane & 7;
    const bool ok = cand_valid &&
                    (cand_pos != kGpuSamInvalidPos) &&
                    (cand_pos >= ring_min + static_cast<uint32_t>(req_ord - 1)) &&
                    (cand_pos + 1u < total_len);
    const uint32_t max_back = ok ? min(avail_tail, cand_pos - ring_min + 1u) : 0u;
    int mis = static_cast<int>(max_back);
    if (ok) {
        for (int j = sub; j < static_cast<int>(max_back); j += 8) {
            const int32_t rt = gpu_sam::load_tok24(
                slot_ring, (cand_pos - static_cast<uint32_t>(j)) & ring_mask);
            if (rt != s_tail_slot[j]) {
                mis = j;
                break;
            }
        }
    }
    mis = min(mis, __shfl_xor_sync(0xFFFFFFFFu, mis, 1));
    mis = min(mis, __shfl_xor_sync(0xFFFFFFFFu, mis, 2));
    mis = min(mis, __shfl_xor_sync(0xFFFFFFFFu, mis, 4));

    uint64_t score = 0ull;
    if (ok && mis >= req_ord) {
        const uint32_t avail_cont = total_len - 1u - cand_pos;
        score = gpu_sam::rank_candidate_score(
            mis, avail_cont, k_draft, min_lcs_conf, min_drafts_conf, cand_pos);
    }
    const uint64_t s8 = __shfl_xor_sync(0xFFFFFFFFu, score, 8);
    if (s8 > score) score = s8;
    const uint64_t s16 = __shfl_xor_sync(0xFFFFFFFFu, score, 16);
    if (s16 > score) score = s16;
    return __shfl_sync(0xFFFFFFFFu, score, 0);
}

__device__ __forceinline__ uint64_t sam_warp_eval_4cands_shared(
    const uint8_t* __restrict__ sh_ring,
    const uint32_t* __restrict__ sh_ep,
    uint32_t want_ep,
    const int32_t* __restrict__ s_tail_slot,
    uint32_t sh_total,
    uint32_t sh_min,
    uint32_t avail_tail,
    int req_ord,
    int req_sh_lcs,
    int k_draft,
    int min_lcs_conf,
    int min_drafts_conf,
    bool cand_valid,
    uint32_t cand_pos,
    int lane) {
    const int sub = lane & 7;
    const bool ok = cand_valid &&
                    (cand_pos != kGpuSamInvalidPos) &&
                    (cand_pos >= sh_min + static_cast<uint32_t>(req_ord - 1)) &&
                    (cand_pos + 1u < sh_total);
    const uint32_t max_back = ok ? min(avail_tail, cand_pos - sh_min + 1u) : 0u;
    int mis = static_cast<int>(max_back);
    if (ok) {
        for (int j = sub; j < static_cast<int>(max_back); j += 8) {
            const uint32_t rp = (cand_pos - static_cast<uint32_t>(j)) & kGpuSamArcticSharedMask;
            if (sh_ep[rp] != want_ep || gpu_sam::load_tok24(sh_ring, rp) != s_tail_slot[j]) {
                mis = j;
                break;
            }
        }
    }
    mis = min(mis, __shfl_xor_sync(0xFFFFFFFFu, mis, 1));
    mis = min(mis, __shfl_xor_sync(0xFFFFFFFFu, mis, 2));
    mis = min(mis, __shfl_xor_sync(0xFFFFFFFFu, mis, 4));

    const bool qual = ok && (mis >= req_ord) && (mis >= req_sh_lcs);
    const uint32_t raw_cont = qual ? min(static_cast<uint32_t>(k_draft), sh_total - 1u - cand_pos) : 0u;
    int bad_c = static_cast<int>(raw_cont);
    if (qual) {
        for (int c = sub; c < static_cast<int>(raw_cont); c += 8) {
            const uint32_t cp = (cand_pos + 1u + static_cast<uint32_t>(c)) & kGpuSamArcticSharedMask;
            if (sh_ep[cp] != want_ep || gpu_sam::load_tok24(sh_ring, cp) < 0) {
                bad_c = c;
                break;
            }
        }
    }
    // Keep all 32 warp lanes uniform on __shfl_xor_sync(0xFFFFFFFFu) (sm_86/sm_89 ITS deadlock-free).
    bad_c = min(bad_c, __shfl_xor_sync(0xFFFFFFFFu, bad_c, 1));
    bad_c = min(bad_c, __shfl_xor_sync(0xFFFFFFFFu, bad_c, 2));
    bad_c = min(bad_c, __shfl_xor_sync(0xFFFFFFFFu, bad_c, 4));

    uint64_t score = 0ull;
    if (qual && bad_c > 0) {
        score = gpu_sam::rank_candidate_score(
            mis, static_cast<uint32_t>(bad_c), k_draft,
            max(min_lcs_conf, req_sh_lcs), min_drafts_conf, cand_pos);
    }
    const uint64_t s8 = __shfl_xor_sync(0xFFFFFFFFu, score, 8);
    if (s8 > score) score = s8;
    const uint64_t s16 = __shfl_xor_sync(0xFFFFFFFFu, score, 16);
    if (s16 > score) score = s16;
    return __shfl_sync(0xFFFFFFFFu, score, 0);
}

__device__ __forceinline__ void sam_lookup_core_device(
    GpuSamTrieDevView view,
    const GpuSamLookupBatch& batch,
    unsigned long long cond_handle_raw) {
    __shared__ int32_t  s_tail[kGpuSamMaxSlots][kGpuSamMaxLcs];
    __shared__ uint32_t s_matched[kGpuSamMaxSlots];

    const int bi = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_slots = min(max(0, batch.n_slots), static_cast<int>(kGpuSamMaxSlots));
    const int min_match = min(8, max(3, batch.min_match));
    const uint32_t lcap = view.local_ring_cap();
    const uint32_t lmask = view.local_ring_mask();

    if (bi < n_slots) {
        const uint32_t ad_ep = gpu_sam::resolve_shared_tenant_key(
            batch.tenant_keys[bi], batch.adapter_epoch, batch.strict_tenant_isolation);
        const uint32_t slot_id = static_cast<uint32_t>(batch.slot_ids[bi]);
        if (slot_id >= kGpuSamMaxSlots) {
            if (lane == 0) {
                if (batch.verify_matched_dst != nullptr) batch.verify_matched_dst[bi] = 0u;
                if (batch.verify_ndrafts_dst != nullptr) batch.verify_ndrafts_dst[bi] = 0;
                s_matched[bi] = 0u;
            }
        } else {
            uint32_t total_len = 0u, epoch = 1u, last_match_pos = kGpuSamInvalidPos, last_match_len_at = 0u;
            if (lane == 0) {
                const GpuSamSlotMeta m = view.meta[slot_id];
                total_len = m.total_len;
                epoch = (m.epoch == 0u) ? 1u : m.epoch;
                last_match_pos = m.last_match_pos;
                last_match_len_at = m.last_match_len_at;
            }
            total_len         = __shfl_sync(0xFFFFFFFFu, total_len, 0);
            epoch             = __shfl_sync(0xFFFFFFFFu, epoch, 0);
            last_match_pos    = __shfl_sync(0xFFFFFFFFu, last_match_pos, 0);
            last_match_len_at = __shfl_sync(0xFFFFFFFFu, last_match_len_at, 0);

            const uint32_t ring_min = (total_len > lcap) ? (total_len - lcap) : 0u;
            const uint32_t avail_tail = min(total_len - ring_min, static_cast<uint32_t>(kGpuSamMaxLcs));
            const int k_draft = min(kGpuSamMaxDrafts, max(0, batch.k_draft[bi]));
            const uint8_t* const slot_ring = view.local_ring_ptr(slot_id);

            s_tail[bi][lane] = (static_cast<uint32_t>(lane) < avail_tail)
                                   ? gpu_sam::load_tok24(
                                         slot_ring, (total_len - 1u - static_cast<uint32_t>(lane)) & lmask)
                                   : -1;
            __syncwarp();

            uint64_t best_score = 0ull;
            bool use_shared = false;
            const bool can_probe_shared =
                (avail_tail >= static_cast<uint32_t>(min_match)) && (k_draft > 0) && (s_tail[bi][0] >= 0);
            const bool can_probe_local =
                (total_len >= static_cast<uint32_t>(min_match + 1)) && can_probe_shared;
            const int way = lane >> 3;

            if (can_probe_local) {
                // Stage 1: Sequential local cursor hint
                if (last_match_pos != kGpuSamInvalidPos && total_len >= last_match_len_at) {
                    const uint32_t delta = total_len - last_match_len_at;
                    const uint32_t c0 = last_match_pos + delta;
                    uint32_t cpos = kGpuSamInvalidPos;
                    bool cval = false;
                    if (way == 0) { cpos = c0; cval = true; }
                    else if (way == 1) { cpos = c0 + 1u; cval = true; }
                    else if (way == 2 && c0 > 0u) { cpos = c0 - 1u; cval = true; }
                    best_score = sam_warp_eval_4cands_local(
                        slot_ring, lmask, s_tail[bi], total_len, ring_min, avail_tail,
                        min_match, k_draft, batch.min_lcs_confident, batch.min_drafts_confident,
                        cval, cpos, lane);
                }

                const bool cursor_strong =
                    gpu_sam::score_is_confident(best_score) &&
                    (gpu_sam::score_lcs(best_score) >= 16 ||
                     (gpu_sam::score_lcs(best_score) >= 8 &&
                      static_cast<uint32_t>(gpu_sam::score_lcs(best_score)) == avail_tail));

                // Stage 2a: Local longest-match-first (8 -> 6 -> 4 -> 3)
                if (!cursor_strong) {
                    uint64_t h8 = 0ull, h6 = 0ull, h4 = 0ull, h3 = 0ull;
                    uint32_t ok_mask = 0u;
                    if (lane == 0) {
                        uint64_t acc = 0xcbf29ce484222325ull;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (static_cast<uint32_t>(j) >= avail_tail) break;
                            const int32_t t = s_tail[bi][j];
                            if (t < 0) break;
                            acc = gpu_sam::hash_step(acc, static_cast<uint32_t>(t));
                            if (j == 2) { h3 = gpu_sam::hash_finalize(acc, slot_id, epoch, 3u); ok_mask |= 8u; }
                            if (j == 3) { h4 = gpu_sam::hash_finalize(acc, slot_id, epoch, 2u); ok_mask |= 4u; }
                            if (j == 5) { h6 = gpu_sam::hash_finalize(acc, slot_id, epoch, 1u); ok_mask |= 2u; }
                            if (j == 7) { h8 = gpu_sam::hash_finalize(acc, slot_id, epoch, 0u); ok_mask |= 1u; }
                        }
                    }
                    ok_mask = __shfl_sync(0xFFFFFFFFu, ok_mask, 0);
                    h8 = __shfl_sync(0xFFFFFFFFu, h8, 0);
                    h6 = __shfl_sync(0xFFFFFFFFu, h6, 0);
                    h4 = __shfl_sync(0xFFFFFFFFu, h4, 0);
                    h3 = __shfl_sync(0xFFFFFFFFu, h3, 0);

#pragma unroll
                    for (int o = 0; o < kGpuSamNumOrders; ++o) {
                        const int ord = gpu_sam::order_len(o);
                        const bool ord_ok = (ord >= min_match) && ((ok_mask & (1u << o)) != 0u);
                        const bool already_won =
                            gpu_sam::score_is_confident(best_score) && (gpu_sam::score_lcs(best_score) >= ord);
                        if (ord_ok && !already_won) {
                            const uint64_t ho = (o == 0) ? h8 : ((o == 1) ? h6 : ((o == 2) ? h4 : h3));
                            const uint32_t set_idx = static_cast<uint32_t>(ho & kGpuSamSetMask);
                            const uint32_t tag32 = static_cast<uint32_t>(ho >> 32);
                            const uint64_t want_key =
                                gpu_sam::pack_entry64(tag32, slot_id, static_cast<uint32_t>(o), 0u);
                            const uint64_t entry = view.table[(static_cast<size_t>(set_idx) << 2) + way];
                            const bool cval = (gpu_sam::entry_key_bits(entry) == want_key);
                            const uint32_t cpos = gpu_sam::entry_pos24(entry);
                            const uint64_t cand_score = sam_warp_eval_4cands_local(
                                slot_ring, lmask, s_tail[bi], total_len, ring_min, avail_tail,
                                ord, k_draft, batch.min_lcs_confident, batch.min_drafts_confident,
                                cval, cpos, lane);
                            if (cand_score > best_score) best_score = cand_score;
                        }
                    }
                }
            }

            // Stage 2b: Tenant-Scoped Arctic Dual-Tree shared cross-agent fallback (local first -> shared
            // ONLY if ad_ep != 0 && shared_lcs >= max(6, local_lcs + 1) AND per-token tenant key matches!)
            uint32_t sh_total = 0u;
            if (view.shared_active != 0u && batch.arctic_shared != 0u && can_probe_shared &&
                ad_ep != kGpuSamNoTenantKey) {
                uint32_t sh_valid_min = 0u;
                if (lane == 0) {
                    const GpuSamSharedMeta sm = *view.shared_meta_ptr();
                    sh_total = sm.total_len;
                    sh_valid_min = sm.valid_min_pos;
                }
                sh_total     = __shfl_sync(0xFFFFFFFFu, sh_total, 0);
                sh_valid_min = __shfl_sync(0xFFFFFFFFu, sh_valid_min, 0);
                const uint32_t sh_ring_min = (sh_total > kGpuSamArcticSharedCap)
                                                 ? (sh_total - kGpuSamArcticSharedCap)
                                                 : 0u;
                const uint32_t sh_min = max(sh_ring_min, sh_valid_min);
                const int local_lcs = (best_score > 0ull) ? gpu_sam::score_lcs(best_score) : 0;
                const int req_sh_lcs = max(6, local_lcs + 1);

                if (sh_total > sh_min + static_cast<uint32_t>(min_match) &&
                    static_cast<int>(avail_tail) >= req_sh_lcs) {
                    uint64_t h8 = 0ull, h6 = 0ull, h4 = 0ull, h3 = 0ull;
                    uint32_t ok_mask = 0u;
                    if (lane == 0) {
                        uint64_t acc = 0xcbf29ce484222325ull;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (static_cast<uint32_t>(j) >= avail_tail) break;
                            const int32_t t = s_tail[bi][j];
                            if (t < 0) break;
                            acc = gpu_sam::hash_step(acc, static_cast<uint32_t>(t));
                            if (j == 2) { h3 = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 3u); ok_mask |= 8u; }
                            if (j == 3) { h4 = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 2u); ok_mask |= 4u; }
                            if (j == 5) { h6 = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 1u); ok_mask |= 2u; }
                            if (j == 7) { h8 = gpu_sam::hash_finalize(acc, kGpuSamSharedSlotId, ad_ep, 0u); ok_mask |= 1u; }
                        }
                    }
                    ok_mask = __shfl_sync(0xFFFFFFFFu, ok_mask, 0);
                    h8 = __shfl_sync(0xFFFFFFFFu, h8, 0);
                    h6 = __shfl_sync(0xFFFFFFFFu, h6, 0);
                    h4 = __shfl_sync(0xFFFFFFFFu, h4, 0);
                    h3 = __shfl_sync(0xFFFFFFFFu, h3, 0);

                    const uint8_t* const sh_ring = view.shared_ring_ptr();
                    const uint32_t* const sh_ep = view.shared_epoch_ptr();
                    uint64_t sh_best = 0ull;
#pragma unroll
                    for (int o = 0; o < kGpuSamNumOrders; ++o) {
                        const int ord = gpu_sam::order_len(o);
                        const bool ord_ok = (ord >= min_match) && ((ok_mask & (1u << o)) != 0u);
                        const bool already_won =
                            gpu_sam::score_is_confident(sh_best) && (gpu_sam::score_lcs(sh_best) >= ord);
                        if (ord_ok && !already_won) {
                            const uint64_t ho = (o == 0) ? h8 : ((o == 1) ? h6 : ((o == 2) ? h4 : h3));
                            const uint32_t set_idx = static_cast<uint32_t>(ho & kGpuSamSetMask);
                            const uint32_t tag32 = static_cast<uint32_t>(ho >> 32);
                            const uint64_t want_key =
                                gpu_sam::pack_entry64(tag32, kGpuSamSharedSlotId, static_cast<uint32_t>(o), 0u);
                            const uint64_t entry = view.table[(static_cast<size_t>(set_idx) << 2) + way];
                            const bool cval = (gpu_sam::entry_key_bits(entry) == want_key);
                            const uint32_t cpos = gpu_sam::entry_pos24(entry);
                            const uint64_t cand_score = sam_warp_eval_4cands_shared(
                                sh_ring, sh_ep, ad_ep, s_tail[bi], sh_total, sh_min, avail_tail,
                                ord, req_sh_lcs, k_draft, batch.min_lcs_confident, batch.min_drafts_confident,
                                cval, cpos, lane);
                            if (cand_score > sh_best) sh_best = cand_score;
                        }
                    }
                    if (sh_best > best_score && gpu_sam::score_lcs(sh_best) >= req_sh_lcs) {
                        best_score = sh_best;
                        use_shared = true;
                    }
                }
            }

            // Stage 3: Parallel draft materialization & direct verify-buffer write
            int32_t n_drafts = 0;
            int32_t best_lcs = 0;
            uint32_t matched_flag = 0u;
            uint32_t best_pos = kGpuSamInvalidPos;
            int32_t dtok = -1;

            if (best_score > 0ull) {
                best_lcs = gpu_sam::score_lcs(best_score);
                best_pos = gpu_sam::score_pos24(best_score);
                bool lane_bad = false;
                uint32_t raw_nd = 0u;
                if (use_shared) {
                    const uint8_t* const sh_ring = view.shared_ring_ptr();
                    const uint32_t* const sh_ep = view.shared_epoch_ptr();
                    raw_nd = min(static_cast<uint32_t>(k_draft), sh_total - 1u - best_pos);
                    if (static_cast<uint32_t>(lane) < raw_nd) {
                        const uint32_t cp = (best_pos + 1u + static_cast<uint32_t>(lane)) & kGpuSamArcticSharedMask;
                        if (sh_ep[cp] != ad_ep) {
                            lane_bad = true;
                        } else {
                            dtok = gpu_sam::load_tok24(sh_ring, cp);
                            if (dtok < 0) lane_bad = true;
                        }
                    }
                } else {
                    raw_nd = min(static_cast<uint32_t>(k_draft), total_len - 1u - best_pos);
                    if (static_cast<uint32_t>(lane) < raw_nd) {
                        dtok = gpu_sam::load_tok24(
                            slot_ring, (best_pos + 1u + static_cast<uint32_t>(lane)) & lmask);
                        if (dtok < 0) lane_bad = true;
                    }
                }
                const uint32_t bad_mask =
                    __ballot_sync(0xFFFFFFFFu, (static_cast<uint32_t>(lane) < raw_nd) && lane_bad);
                n_drafts = (bad_mask != 0u)
                               ? min(static_cast<int32_t>(raw_nd), __ffs(static_cast<int>(bad_mask)) - 1)
                               : static_cast<int32_t>(raw_nd);
                matched_flag = (best_lcs >= batch.min_lcs_confident &&
                                n_drafts >= batch.min_drafts_confident)
                                   ? 1u
                                   : 0u;
            }

            GpuSamLookupResult& res = view.out[slot_id];
            if (lane < kGpuSamMaxDrafts) {
                res.draft_toks[lane] = (lane < n_drafts) ? dtok : -1;
            }
            int32_t* const verify_dst = batch.verify_tok_dst[bi];
            if (verify_dst != nullptr && n_drafts > 0 &&
                (matched_flag != 0u || batch.only_write_on_confident == 0u) &&
                lane < n_drafts) {
                verify_dst[static_cast<int32_t>(batch.draft_dst_offset) + lane] = dtok;
            }
            if (lane == 0) {
                res.n_drafts = n_drafts;
                res.lcs_len = best_lcs;
                res.matched_flag = matched_flag;
                res.match_pos = best_pos;

                if (!use_shared) {
                    GpuSamSlotMeta& m = view.meta[slot_id];
                    m.last_match_pos = (n_drafts > 0) ? best_pos : kGpuSamInvalidPos;
                    m.last_match_len_at = total_len;
                    m.last_lcs = static_cast<uint32_t>(best_lcs);
                }

                if (batch.verify_matched_dst != nullptr) batch.verify_matched_dst[bi] = matched_flag;
                if (batch.verify_ndrafts_dst != nullptr) batch.verify_ndrafts_dst[bi] = n_drafts;
                s_matched[bi] = matched_flag;
            }
        }
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t matched_cnt = 0u;
        for (int i = 0; i < n_slots; ++i) matched_cnt += s_matched[i];
        const uint32_t all_ok = (n_slots > 0 && matched_cnt == static_cast<uint32_t>(n_slots)) ? 1u : 0u;
        if (view.group_flag != nullptr) {
            view.group_flag->all_matched = all_ok;
            view.group_flag->matched_count = matched_cnt;
            view.group_flag->active_count = static_cast<uint32_t>(n_slots);
        }
        if (batch.group_all_matched_dst != nullptr) {
            *batch.group_all_matched_dst = all_ok;
        }
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        if (cond_handle_raw != 0ull) {
            const unsigned int need_blk40 = (all_ok == 0u) ? 1u : 0u;
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle_raw), need_blk40);
        }
#else
        (void) cond_handle_raw;
#endif
        __threadfence_system();
    }
}

__launch_bounds__(768, 1)
__global__ void gpu_sam_lookup_drafts_agx_kernel(GpuSamTrieDevView view,
                                                 STRATA_AGX_SAM_GRID_CONSTANT GpuSamLookupBatch batch) {
    sam_lookup_core_device(view, batch, 0ull);
}

__device__ __forceinline__ uint32_t sam_ld_cv_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__launch_bounds__(768, 1)
__global__ void gpu_sam_lookup_drafts_indirect_cond_agx_kernel(GpuSamTrieDevView view,
                                                               GpuSamLookupBatch* d_batch,
                                                               unsigned long long cond_handle_raw) {
    if (d_batch == nullptr) return;
    // Coherently load CPU-mutated mapped GpuSamLookupBatch via ld.global.cv into SMEM so NVCC
    // never emits non-coherent LDG.E.CONSTANT / stale L1 loads across replayed CUDA Graphs!
    __shared__ GpuSamLookupBatch s_batch;
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(d_batch);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(&s_batch);
    constexpr int kWords = static_cast<int>(sizeof(GpuSamLookupBatch) / sizeof(uint32_t));
    for (int i = static_cast<int>(threadIdx.x); i < kWords; i += static_cast<int>(blockDim.x)) {
        dst_w[i] = sam_ld_cv_u32(src_w + i);
    }
    __syncthreads();
    sam_lookup_core_device(view, s_batch, cond_handle_raw);
}

bool stream_is_capturing(cudaStream_t s) noexcept {
    if (s == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return st != cudaStreamCaptureStatusNone;
}

#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
cudaError_t sam_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st,
                             const cudaGraphNode_t** deps, size_t* n_deps) noexcept {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n_deps);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n_deps);
#endif
}
#endif

}  // namespace

// =================================================================================================
// 5. Host-Side Launch Wrappers, CU_GRAPH_COND_TYPE_IF Builder & GpuSamTrieDevicePool RAII Lifecycle
// =================================================================================================

bool gpu_sam_reset_slots_agx(const GpuSamTrieDevView& view, const GpuSamResetBatch& batch, void* stream) noexcept {
    if (!view.valid() || batch.n_slots <= 0 || batch.n_slots > static_cast<int32_t>(kGpuSamMaxSlots)) return false;
    gpu_sam_reset_slots_agx_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(view, batch);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gpu_sam_reset_shared_agx(const GpuSamTrieDevView& view, uint32_t new_adapter_epoch, void* stream) noexcept {
    if (!view.valid() || view.shared_active == 0u) return false;
    gpu_sam_reset_shared_agx_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(view, new_adapter_epoch);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gpu_sam_ingest_prompt_agx(const GpuSamTrieDevView& view, uint32_t slot_id,
                               const int32_t* d_toks, uint32_t n_toks, void* stream,
                               bool arctic_shared, uint32_t adapter_epoch,
                               bool strict_tenant) noexcept {
    if (!view.valid() || slot_id >= kGpuSamMaxSlots || d_toks == nullptr || n_toks == 0u) return false;
    const uint32_t lcap = view.local_ring_cap();
    const uint32_t skip = (n_toks > lcap) ? (n_toks - lcap) : 0u;
    const uint32_t eff_n = n_toks - skip;
    const int32_t* const d_eff = d_toks + skip;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint32_t blocks = (eff_n + 255u) / 256u;
    gpu_sam_ingest_prompt_ring_agx_kernel<<<blocks, 256, 0, s>>>(view, slot_id, d_eff, eff_n);
    gpu_sam_ingest_prompt_agx_kernel<<<blocks, 256, 0, s>>>(view, slot_id, eff_n);
    gpu_sam_ingest_prompt_commit_meta_agx_kernel<<<1, 32, 0, s>>>(view, slot_id, eff_n);

    const uint32_t eff_sh_ep = gpu_sam::resolve_shared_tenant_key(
        strict_tenant ? adapter_epoch : kGpuSamNoTenantKey,
        adapter_epoch,
        strict_tenant ? 1u : 0u);
    if (arctic_shared && view.shared_active != 0u && eff_sh_ep != kGpuSamNoTenantKey) {
        const uint32_t sh_max = kGpuSamArcticSharedCap - 1u;
        const uint32_t sh_skip = (n_toks > sh_max) ? (n_toks - sh_max) : 0u;
        const uint32_t sh_n = n_toks - sh_skip;
        const int32_t* const d_sh = d_toks + sh_skip;
        const uint32_t sh_ring_blocks = (sh_n + 1u + 255u) / 256u;
        const uint32_t sh_idx_blocks = (sh_n + 255u) / 256u;
        gpu_sam_ingest_prompt_shared_ring_agx_kernel<<<sh_ring_blocks, 256, 0, s>>>(view, d_sh, sh_n, eff_sh_ep);
        gpu_sam_ingest_prompt_shared_idx_agx_kernel<<<sh_idx_blocks, 256, 0, s>>>(view, sh_n, eff_sh_ep);
        gpu_sam_ingest_prompt_shared_commit_agx_kernel<<<1, 32, 0, s>>>(view, sh_n, eff_sh_ep);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gpu_sam_ingest_accepted_agx(const GpuSamTrieDevView& view, const GpuSamIngestBatch& batch, void* stream) noexcept {
    if (!view.valid() || batch.n_slots <= 0 || batch.n_slots > static_cast<int32_t>(kGpuSamMaxSlots)) return false;
    gpu_sam_ingest_accepted_agx_kernel<<<static_cast<unsigned int>(batch.n_slots), 128, 0,
                                         static_cast<cudaStream_t>(stream)>>>(view, batch);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gpu_sam_lookup_drafts_agx(const GpuSamTrieDevView& view, const GpuSamLookupBatch& batch, void* stream) noexcept {
    if (!view.valid() || batch.n_slots <= 0 || batch.n_slots > static_cast<int32_t>(kGpuSamMaxSlots)) return false;
    const unsigned int threads = static_cast<unsigned int>(batch.n_slots) * 32u;
    gpu_sam_lookup_drafts_agx_kernel<<<1, threads, 0, static_cast<cudaStream_t>(stream)>>>(view, batch);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gpu_sam_cond_graph_supported_agx() noexcept {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    return true;
#else
    return false;
#endif
}

bool gpu_sam_build_cond_mtp_graph_agx(int device,
                                      const GpuSamTrieDevView& view,
                                      GpuSamLookupBatch* d_batch,
                                      int max_slots,
                                      const std::function<bool(void* body_stream)>& capture_blk40_fn,
                                      void* capture_stream,
                                      GpuSamCondMtpGraph& out_graph,
                                      std::string& err,
                                      const std::function<bool(void* prefix_stream)>& capture_prefix_fn) noexcept {
    gpu_sam_destroy_cond_mtp_graph_agx(out_graph);
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(unsigned long long),
                  "cudaGraphConditionalHandle must fit in unsigned long long");
    if (device < 0 || !view.valid() || d_batch == nullptr || capture_stream == nullptr ||
        !capture_blk40_fn || max_slots <= 0 || max_slots > static_cast<int>(kGpuSamMaxSlots)) {
        err = "gpu_sam_cond_graph: invalid arguments";
        return false;
    }
    const strata::core::OnDevice on_dev(device);
    cudaStream_t cs = static_cast<cudaStream_t>(capture_stream);
    if (stream_is_capturing(cs)) {
        err = "gpu_sam_cond_graph: capture_stream already capturing";
        return false;
    }

    cudaGraph_t root_g = nullptr;
    auto fail = [&](const char* stage, cudaError_t ce) -> bool {
        if (root_g != nullptr) {
            (void) cudaGraphDestroy(root_g);
            root_g = nullptr;
        }
        err = std::string("gpu_sam_cond_graph: ") + stage + ": " +
              (ce != cudaSuccess ? cudaGetErrorString(ce) : "callback failed");
        (void) cudaGetLastError();
        return false;
    };

    cudaError_t ce = cudaGraphCreate(&root_g, 0);
    if (ce != cudaSuccess) return fail("cudaGraphCreate", ce);

    cudaGraphConditionalHandle cond_h{};
    ce = cudaGraphConditionalHandleCreate(&cond_h, root_g, 0, cudaGraphCondAssignDefault);
    if (ce != cudaSuccess) return fail("cudaGraphConditionalHandleCreate", ce);

    // 1. Capture Node 1 (optional unconditional committed blk.40 KV catch-up + GPU SAM lookup
    //    setting cudaGraphSetConditional(cond_h, !all_matched)) directly into root_g so an explicit
    //    dependency edge orders it strictly before the CU_GRAPH_COND_TYPE_IF node.
    ce = cudaStreamBeginCaptureToGraph(cs, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) return fail("BeginCaptureToGraph(root)", ce);
    bool prefix_ok = true;
    if (capture_prefix_fn) {
        prefix_ok = capture_prefix_fn(static_cast<void*>(cs));
    }
    if (prefix_ok) {
        const unsigned int threads = static_cast<unsigned int>(max_slots) * 32u;
        gpu_sam_lookup_drafts_indirect_cond_agx_kernel<<<1, threads, 0, cs>>>(
            view, d_batch, static_cast<unsigned long long>(cond_h));
    }

    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* raw_deps = nullptr;
    size_t n_deps = 0;
    const cudaError_t de = sam_capture_deps(cs, &cst, &raw_deps, &n_deps);
    std::vector<cudaGraphNode_t> prev_deps;
    if (de == cudaSuccess && raw_deps != nullptr && n_deps > 0) {
        prev_deps.assign(raw_deps, raw_deps + n_deps);
    }
    cudaGraph_t cap_out = nullptr;
    ce = cudaStreamEndCapture(cs, &cap_out);
    if (cap_out != nullptr && cap_out != root_g) (void) cudaGraphDestroy(cap_out);
    if (!prefix_ok || de != cudaSuccess || ce != cudaSuccess || prev_deps.empty()) {
        return fail("EndCapture(root)", ce != cudaSuccess ? ce : de);
    }

    // 2. Add CU_GRAPH_COND_TYPE_IF node depending on Node 1 and capture blk.40 body directly into phGraph_out[0].
    cudaGraphNodeParams cparams{};
    cparams.type = cudaGraphNodeTypeConditional;
    cparams.conditional.handle = cond_h;
    cparams.conditional.type = cudaGraphCondTypeIf;
    cparams.conditional.size = 1;
    cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
    ce = cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), nullptr, prev_deps.size(), &cparams);
#else
    ce = cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), prev_deps.size(), &cparams);
#endif
    if (ce != cudaSuccess) return fail("cudaGraphAddNode(IF)", ce);

    cudaGraph_t body_g = cparams.conditional.phGraph_out[0];
    ce = cudaStreamBeginCaptureToGraph(cs, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) return fail("BeginCaptureToGraph(body)", ce);
    const bool body_ok = capture_blk40_fn(static_cast<void*>(cs));
    cudaGraph_t body_out = nullptr;
    ce = cudaStreamEndCapture(cs, &body_out);
    if (body_out != nullptr && body_out != body_g) (void) cudaGraphDestroy(body_out);
    if (!body_ok || ce != cudaSuccess) return fail("EndCapture(body)", ce);

    cudaGraphExec_t exec = nullptr;
    ce = cudaGraphInstantiate(&exec, root_g, 0);
    if (ce != cudaSuccess) return fail("cudaGraphInstantiate", ce);

    if (cudaGraphUpload(exec, cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    // Keep root_g alive or destroy after instantiation (CUDA GraphExec owns its executable copy).
    (void) cudaGraphDestroy(root_g);
    out_graph.root_graph  = nullptr;
    out_graph.exec        = static_cast<void*>(exec);
    out_graph.cond_handle = static_cast<unsigned long long>(cond_h);
    out_graph.device      = device;
    return true;
#else
    (void) device; (void) view; (void) d_batch; (void) max_slots;
    (void) capture_blk40_fn; (void) capture_stream;
    err = "gpu_sam_cond_graph: requires CUDA >= 12.4";
    return false;
#endif
}

bool gpu_sam_launch_cond_mtp_graph_agx(const GpuSamCondMtpGraph& graph, void* stream) noexcept {
    if (graph.exec == nullptr || graph.device < 0) return false;
    const strata::core::OnDevice on_dev(graph.device);
    return cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph.exec), static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

void gpu_sam_destroy_cond_mtp_graph_agx(GpuSamCondMtpGraph& graph) noexcept {
    if (graph.device >= 0 && (graph.exec != nullptr || graph.root_graph != nullptr)) {
        const strata::core::OnDevice on_dev(graph.device);
        (void) cudaDeviceSynchronize();
        if (graph.exec != nullptr) {
            (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph.exec));
            graph.exec = nullptr;
        }
        if (graph.root_graph != nullptr) {
            (void) cudaGraphDestroy(static_cast<cudaGraph_t>(graph.root_graph));
            graph.root_graph = nullptr;
        }
    }
    graph.cond_handle = 0ull;
    graph.device = -1;
}

GpuSamTrieDevicePool::~GpuSamTrieDevicePool() { destroy(); }

bool GpuSamTrieDevicePool::init(int device, void* stream, bool arctic_shared) noexcept {
    if (initialized_) return true;
    if (device < 0) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (stream_is_capturing(s)) return false;

    const strata::core::OnDevice on_dev(device);
    GpuSamTrieDevView v{};
    v.shared_active = arctic_shared ? 1u : 0u;
    bool async_started = false;
    auto fail_cleanup = [&]() noexcept {
        if (async_started) {
            (void) cudaStreamSynchronize(s);
        }
        if (v.group_flag != nullptr) (void) cudaFree(v.group_flag);
        if (v.out != nullptr)        (void) cudaFree(v.out);
        if (v.meta != nullptr)       (void) cudaFree(v.meta);
        if (v.table != nullptr)      (void) cudaFree(v.table);
        if (v.ring != nullptr)       (void) cudaFree(v.ring);
        (void) cudaGetLastError();
        return false;
    };

    if (cudaMalloc(reinterpret_cast<void**>(&v.ring), kGpuSamRingTotalBytes) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(reinterpret_cast<void**>(&v.table), kGpuSamTableBytes) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(reinterpret_cast<void**>(&v.meta), kGpuSamMetaBytes) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(reinterpret_cast<void**>(&v.out), kGpuSamOutBytes) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(reinterpret_cast<void**>(&v.group_flag), kGpuSamGroupFlagBytes) != cudaSuccess) return fail_cleanup();

    async_started = true;
    if (cudaMemsetAsync(v.ring, 0, kGpuSamRingTotalBytes, s) != cudaSuccess ||
        cudaMemsetAsync(v.table, 0, kGpuSamTableBytes, s) != cudaSuccess ||
        cudaMemsetAsync(v.meta, 0, kGpuSamMetaBytes, s) != cudaSuccess ||
        cudaMemsetAsync(v.out, 0, kGpuSamOutBytes, s) != cudaSuccess ||
        cudaMemsetAsync(v.group_flag, 0, kGpuSamGroupFlagBytes, s) != cudaSuccess) {
        return fail_cleanup();
    }

    GpuSamResetBatch init_batch{};
    init_batch.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
    for (uint32_t i = 0; i < kGpuSamMaxSlots; ++i) init_batch.slot_ids[i] = static_cast<uint8_t>(i);
    if (!gpu_sam_reset_slots_agx(v, init_batch, stream)) return fail_cleanup();
    if (arctic_shared && !gpu_sam_reset_shared_agx(v, 1u, stream)) return fail_cleanup();

    view_ = v;
    device_ = device;
    initialized_ = true;
    return true;
}

void GpuSamTrieDevicePool::destroy() noexcept {
    if (!initialized_) return;
    const strata::core::OnDevice on_dev(device_);
    (void) cudaDeviceSynchronize();
    if (view_.group_flag != nullptr) { (void) cudaFree(view_.group_flag); view_.group_flag = nullptr; }
    if (view_.out != nullptr)        { (void) cudaFree(view_.out);        view_.out = nullptr; }
    if (view_.meta != nullptr)       { (void) cudaFree(view_.meta);       view_.meta = nullptr; }
    if (view_.table != nullptr)      { (void) cudaFree(view_.table);      view_.table = nullptr; }
    if (view_.ring != nullptr)       { (void) cudaFree(view_.ring);       view_.ring = nullptr; }
    view_.shared_active = 0u;
    initialized_ = false;
    device_ = -1;
}

}  // namespace strata::agx::cuda
