// src/agx/cuda/piped_moe_trunc_agx.cu - Opt-in 0-reg-spill CUDA kernels for:
//   1. STRATA_VERIFY_MOE_TRUNC_TAU > 0 : In-graph adaptive verify truncation via MoE routing masking
//   2. STRATA_MTP_REUSE_QSA_INDEX=1    : Sparse QSA index reuse across MTP draft steps 2..d
//   3. STRATA_DEFERRED_GPU_EOS=1       : Single-warp mapped-pinned GPU multi-EOS verdict check
//
// Compiled standalone (-rdc=false, NO -use_fast_math) into strata_kernels; 0 B ptxas reg-spills
// across sm_86 and sm_89. All mapped host-pinned reads use explicit coherent `ld.global.cv` PTX so
// NVCC never emits non-coherent `LDG.E.CONSTANT` across replayed CUDA Graphs.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/mtp_qsa_reuse_slots.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ int32_t ld_cv_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    int32_t v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ int16_t ld_cv_i16(const int16_t* p) {
#if defined(__CUDA_ARCH__)
    unsigned short v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return static_cast<int16_t>(v);
#else
    return *p;
#endif
}

__device__ __forceinline__ float ld_cv_f32(const float* p) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint64_t ld_cv_u64(const uint64_t* p) {
#if defined(__CUDA_ARCH__)
    unsigned long long v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return static_cast<uint64_t>(v);
#else
    return *p;
#endif
}

// =================================================================================================
// 1. In-Graph Adaptive Verify Truncation & Canonical Pad Masking
//    (`STRATA_VERIFY_MOE_TRUNC_TAU > 0` or `STRATA_GRAPH_KEY_COLLAPSE=2`)
// =================================================================================================
// Single-CTA (128 threads, 128 B SMEM, 0 B ptxas reg-spills):
//   - Reads mapped host-pinned VerifyMoeTruncDesc strictly via `ld.global.cv` (0 LDG.E.CONSTANT).
//   - Computes per-slot probability truncation `prob_len` (when `tau > 0 && len > 2`, >= 2) and
//     canonical pad clamp `real_len = ld_cv_i16(&desc->slot_real_len[tid])` (down to >= 1 so
//     `real_len == 1` pad rows copy anchor `f + 0`).
//   - Copies expert_ids[f + active_len - 1][0..K-1] into cut/pad rows t >= active_len so resident_plan
//     deduplicates cut/pad rows' experts to zero extra DRAM weight loads while keeping all real kept rows
//     and all router weights 100% 0-ULP bitwise identical (NEVER writes negative expert IDs).

__launch_bounds__(128, 4)
__global__ void piped_moe_trunc_mask_agx_kernel(
    VerifyMoeTruncDesc* desc,
    int32_t* __restrict__ expert_ids,
    int tb,
    int n_rows,
    int k_experts) {
    if (desc == nullptr || expert_ids == nullptr || n_rows <= 0 || k_experts <= 0) return;

    const float tau = ld_cv_f32(&desc->tau);
    const int n_slots = ld_cv_i32(&desc->n_slots);
    const int has_pad = ld_cv_i32(&desc->has_pad_rows);
    if ((!(tau > 0.0f) && has_pad == 0) || n_slots <= 0) return;

    __shared__ int16_t s_src_row[kMoeTruncMaxRows];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kMoeTruncMaxRows) {
        s_src_row[tid] = -1;
    }
    __syncthreads();

    if (tid < n_slots && tid < kMoeTruncMaxSlots) {
        const int f = static_cast<int>(ld_cv_i16(&desc->slot_first[tid]));
        const int raw_len = static_cast<int>(ld_cv_i16(&desc->slot_len[tid]));
        const int real_len = static_cast<int>(ld_cv_i16(&desc->slot_real_len[tid]));
        if (f >= 0 && f < kMoeTruncMaxRows && raw_len > 1) {
            const int len = (f + raw_len <= kMoeTruncMaxRows) ? raw_len : (kMoeTruncMaxRows - f);
            int active_len = len;
            if (tau > 0.0f && len > 2) {
                float p_cum = 1.0f;
                for (int j = 1; j < len; ++j) {
                    const float raw_p = ld_cv_f32(&desc->draft_prob[f + j]);
                    const float pj = isnan(raw_p) ? 1.0f : ((raw_p < 0.0f) ? 0.0f : ((raw_p > 1.0f) ? 1.0f : raw_p));
                    p_cum *= pj;
                    if (p_cum < tau) {
                        active_len = (j < 2) ? 2 : j;
                        break;
                    }
                }
            }
            if (real_len > 0 && real_len < len && real_len < active_len) {
                active_len = real_len;
            }
            if (active_len >= 1 && active_len < len) {
                const int16_t anchor_src = static_cast<int16_t>(f + active_len - 1);
                for (int j = active_len; j < len; ++j) {
                    s_src_row[f + j] = anchor_src;
                }
            }
        }
    }
    __syncthreads();

    // Every src_g is strictly a kept row (s_src_row[src_g] == -1), so read/write sets are disjoint (0 races).
    // expert_ids points to row 0 of the window ([0 .. tb + n_rows) * k_experts), supporting both G==1 and G==2.
    const int total = n_rows * k_experts;
    for (int idx = tid; idx < total; idx += 128) {
        const int local_t = idx / k_experts;
        const int k = idx - local_t * k_experts;
        const int global_t = tb + local_t;
        if (global_t >= 0 && global_t < kMoeTruncMaxRows) {
            const int src_g = static_cast<int>(s_src_row[global_t]);
            if (src_g >= 0 && src_g < tb + n_rows && src_g != global_t) {
                expert_ids[global_t * k_experts + k] = expert_ids[src_g * k_experts + k];
            }
        }
    }
}

// =================================================================================================
// 2. Sparse QSA Indexer Selection Reuse Across MTP Draft Chains (STRATA_MTP_REUSE_QSA_INDEX=1)
// =================================================================================================
// Split 4128-int layout in d_qsa_sel[0..4127] (16 KiB, 0 WAR races across multi-CTA init):
//   - [0..2063]    (immutable staged input): read-only verifier QSA selection (`[0] == -1` = dense)
//   - [2064..4122] (mutable cache, kMtpQsaReuseCap = 2059): compacted unique sparse KV positions
//   - [4127]       (kMtpQsaReuseCountIdx): active reused count, OR -1 (dense sentinel untouched)
// Dense fallback ALWAYS selects the most recent `dense_n = min(avail, eff_lim)` cells
// `[n_kv - dense_n .. n_kv - 1]`, matching `window_ids_floor` bit-for-bit.

__launch_bounds__(256, 2)
__global__ void mtp_qsa_sparse_reuse_init_agx_kernel(
    int32_t* __restrict__ steps,
    int n_rows,
    int32_t* d_qsa_sel,
    int max_sparse,
    int local_win,
    int eff_win,
    int32_t* __restrict__ ident_out,
    long long ids_stride,
    int32_t* floor_cell) {
    __shared__ int32_t s_cand[2064];
    __shared__ int s_n_sp;

    const int q = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (q >= n_rows || steps == nullptr || ident_out == nullptr || ids_stride <= 0) return;

    int32_t* const st = steps + q * 4;
    const int n_kv = st[1];
    int fl = (floor_cell != nullptr) ? ld_cv_i32(floor_cell) : 0;
    if (fl < 0) fl = 0;
    if (fl > n_kv) fl = n_kv;
    const int avail = n_kv - fl;
    const int max_out = (ids_stride < kMtpQsaReuseCap) ? static_cast<int>(ids_stride) : kMtpQsaReuseCap;
    const int eff_lim = (eff_win > 0 && eff_win < static_cast<int>(ids_stride))
                            ? eff_win
                            : static_cast<int>(ids_stride);
    const int dense_n = (avail < eff_lim) ? avail : eff_lim;
    const int win_lo = n_kv - dense_n;
    int32_t* const out = ident_out + static_cast<size_t>(q) * static_cast<size_t>(ids_stride);

    // Dense sentinel (-1 at immutable d_qsa_sel[0]) or short-context bypass:
    // select the MOST RECENT `dense_n` cells `[n_kv - dense_n .. n_kv - 1]` and preserve `-1` sentinel.
    const bool dense_path =
        (d_qsa_sel == nullptr) || (max_sparse <= 0) || (avail <= local_win + max_sparse) ||
        (d_qsa_sel[0] == kMtpQsaReuseDenseSentinel);
    if (dense_path) {
        for (int j = tid; j < dense_n; j += 256) out[j] = win_lo + j;
        __syncthreads();
        if (tid == 0) {
            st[3] = dense_n;
            if (q == n_rows - 1 && d_qsa_sel != nullptr) {
                d_qsa_sel[kMtpQsaReuseCountIdx] = kMtpQsaReuseDenseSentinel;
            }
        }
        return;
    }

    const int eff_local = (local_win > 0) ? ((local_win < avail) ? local_win : avail) : 0;
    const int local_lo = n_kv - eff_local;
    const int max_sp_cap = (max_sparse < max_out - eff_local) ? max_sparse : (max_out - eff_local);
    constexpr int kSrcCap = 2051;  // 512*4 + 3 boundary entries in immutable read-only half [0..2063]
    for (int i = tid; i < kSrcCap; i += 256) {
        s_cand[i] = d_qsa_sel[i];
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        const int sink_end = (fl + 32 < local_lo) ? (fl + 32) : local_lo;
        for (int p = fl; p < sink_end && cnt < max_sp_cap; ++p) out[cnt++] = p;

        int n_u = 0;
        int32_t prev = sink_end - 1;
        for (int i = 0; i < kSrcCap; ++i) {
            const int32_t p = s_cand[i];
            if (p < sink_end || p >= local_lo) continue;
            if (p != prev) {
                s_cand[n_u++] = p;
                prev = p;
            }
        }
        const int rem = max_sp_cap - cnt;
        if (n_u <= rem) {
            for (int k = 0; k < n_u; ++k) out[cnt++] = s_cand[k];
        } else if (rem > 0) {
            const int n_tail = rem / 2;
            const int n_head = rem - n_tail;
            const int head_avail = n_u - n_tail;
            for (int k = 0; k < n_head; ++k) {
                const int idx = static_cast<int>((static_cast<int64_t>(k) * head_avail) / n_head);
                out[cnt++] = s_cand[idx];
            }
            for (int k = head_avail; k < n_u && cnt < max_sp_cap; ++k) out[cnt++] = s_cand[k];
        }
        s_n_sp = cnt;
    }
    __syncthreads();

    const int n_sp = s_n_sp;
    const int total_n = (n_sp + eff_local <= max_out) ? (n_sp + eff_local) : max_out;
    const int copy_local = total_n - n_sp;
    for (int j = tid; j < copy_local; j += 256) {
        out[n_sp + j] = local_lo + j;
    }
    __syncthreads();

    // Persist the anchor row's compacted selection into the DISJOINT mutable cache half
    // d_qsa_sel[kMtpQsaReuseCacheOff .. +total_n) + count at [4127] (0 WAR race with q < n_rows - 1).
    if (q == n_rows - 1) {
        int32_t* const cache_dst = d_qsa_sel + kMtpQsaReuseCacheOff;
        for (int i = tid; i < total_n; i += 256) {
            cache_dst[i] = out[i];
        }
        __syncthreads();
        if (tid == 0) {
            d_qsa_sel[kMtpQsaReuseCountIdx] = total_n;
        }
    }
    if (tid == 0) {
        st[3] = total_n;
    }
}

__launch_bounds__(256, 2)
__global__ void mtp_qsa_sparse_reuse_append_agx_kernel(
    int32_t* __restrict__ steps,
    int32_t* d_qsa_sel,
    int eff_win,
    int32_t* __restrict__ ident_out,
    long long ids_stride,
    int32_t* floor_cell) {
    __shared__ int s_dup;
    __shared__ int s_cnt;

    const int tid = static_cast<int>(threadIdx.x);
    if (steps == nullptr || ident_out == nullptr || ids_stride <= 0) return;

    const int n_kv = steps[1];
    int fl = (floor_cell != nullptr) ? ld_cv_i32(floor_cell) : 0;
    if (fl < 0) fl = 0;
    if (fl > n_kv) fl = n_kv;
    const int avail = n_kv - fl;
    const int eff_lim = (eff_win > 0 && eff_win < static_cast<int>(ids_stride))
                            ? eff_win
                            : static_cast<int>(ids_stride);
    const int dense_n = (avail < eff_lim) ? avail : eff_lim;
    const int win_lo = n_kv - dense_n;

    const int raw_cnt = (d_qsa_sel != nullptr) ? d_qsa_sel[kMtpQsaReuseCountIdx] : kMtpQsaReuseDenseSentinel;
    if (d_qsa_sel == nullptr || raw_cnt < 0 || d_qsa_sel[0] == kMtpQsaReuseDenseSentinel) {
        for (int j = tid; j < dense_n; j += 256) ident_out[j] = win_lo + j;
        __syncthreads();
        if (tid == 0) steps[3] = dense_n;
        return;
    }

    int32_t* const cache = d_qsa_sel + kMtpQsaReuseCacheOff;
    const int max_out = (ids_stride < kMtpQsaReuseCap) ? static_cast<int>(ids_stride) : kMtpQsaReuseCap;
    const int cur_cnt = (raw_cnt < max_out) ? raw_cnt : max_out;
    const int new_pos = n_kv - 1;

    if (tid == 0) {
        s_dup = 0;
        s_cnt = cur_cnt;
    }
    __syncthreads();

    // Full parallel duplicate check across [0..cur_cnt): guarantees zero double-weighted tokens in softmax.
    for (int i = tid; i < cur_cnt; i += 256) {
        if (cache[i] == new_pos) {
            atomicOr(&s_dup, 1);
        }
    }
    __syncthreads();

    if (tid == 0 && s_dup == 0 && new_pos >= fl && new_pos < n_kv && cur_cnt < max_out) {
        cache[cur_cnt] = new_pos;
        const int next_cnt = cur_cnt + 1;
        d_qsa_sel[kMtpQsaReuseCountIdx] = next_cnt;
        s_cnt = next_cnt;
    }
    __syncthreads();

    const int final_cnt = s_cnt;
    for (int i = tid; i < final_cnt; i += 256) {
        ident_out[i] = cache[i];
    }
    __syncthreads();
    if (tid == 0) {
        steps[3] = final_cnt;
    }
}

__launch_bounds__(256, 2)
__global__ void mtp_qsa_sparse_reuse_init_slots_agx_kernel(
    int32_t* __restrict__ steps,
    int n_slots,
    int32_t* d_qsa_sel_slots,
    int max_sparse,
    int local_win,
    int eff_win,
    int32_t* __restrict__ ident_out,
    long long ids_stride,
    const int32_t* floor_cells) {
    __shared__ int32_t s_cand[2064];
    __shared__ int s_n_sp;

    const int q = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (q >= n_slots || steps == nullptr || ident_out == nullptr || ids_stride <= 0) return;

    int32_t* const st = steps + q * 4;
    const int n_kv = st[1];
    int fl = (floor_cells != nullptr) ? ld_cv_i32(floor_cells + q) : 0;
    if (fl < 0) fl = 0;
    if (fl > n_kv) fl = n_kv;
    const int avail = n_kv - fl;
    const int max_out = (ids_stride < kMtpQsaReuseCap) ? static_cast<int>(ids_stride) : kMtpQsaReuseCap;
    const int eff_lim = (eff_win > 0 && eff_win < static_cast<int>(ids_stride))
                            ? eff_win
                            : static_cast<int>(ids_stride);
    const int dense_n = (avail < eff_lim) ? avail : eff_lim;
    const int win_lo = n_kv - dense_n;
    int32_t* const out = ident_out + static_cast<size_t>(q) * static_cast<size_t>(ids_stride);
    int32_t* const d_qsa_sel =
        (d_qsa_sel_slots != nullptr) ? (d_qsa_sel_slots + static_cast<size_t>(q) * kMtpQsaReuseTotalInts) : nullptr;

    const bool dense_path =
        (d_qsa_sel == nullptr) || (max_sparse <= 0) || (avail <= local_win + max_sparse) ||
        (d_qsa_sel[0] == kMtpQsaReuseDenseSentinel);
    if (dense_path) {
        for (int j = tid; j < dense_n; j += 256) out[j] = win_lo + j;
        __syncthreads();
        if (tid == 0) {
            st[3] = dense_n;
            if (d_qsa_sel != nullptr) {
                d_qsa_sel[kMtpQsaReuseCountIdx] = kMtpQsaReuseDenseSentinel;
            }
        }
        return;
    }

    const int eff_local = (local_win > 0) ? ((local_win < avail) ? local_win : avail) : 0;
    const int local_lo = n_kv - eff_local;
    const int max_sp_cap = (max_sparse < max_out - eff_local) ? max_sparse : (max_out - eff_local);
    constexpr int kSrcCap = 2051;
    for (int i = tid; i < kSrcCap; i += 256) {
        s_cand[i] = d_qsa_sel[i];
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        const int sink_end = (fl + 32 < local_lo) ? (fl + 32) : local_lo;
        for (int p = fl; p < sink_end && cnt < max_sp_cap; ++p) out[cnt++] = p;

        int n_u = 0;
        int32_t prev = sink_end - 1;
        for (int i = 0; i < kSrcCap; ++i) {
            const int32_t p = s_cand[i];
            if (p < sink_end || p >= local_lo) continue;
            if (p != prev) {
                s_cand[n_u++] = p;
                prev = p;
            }
        }
        const int rem = max_sp_cap - cnt;
        if (n_u <= rem) {
            for (int k = 0; k < n_u; ++k) out[cnt++] = s_cand[k];
        } else if (rem > 0) {
            const int n_tail = rem / 2;
            const int n_head = rem - n_tail;
            const int head_avail = n_u - n_tail;
            for (int k = 0; k < n_head; ++k) {
                const int idx = static_cast<int>((static_cast<int64_t>(k) * head_avail) / n_head);
                out[cnt++] = s_cand[idx];
            }
            for (int k = head_avail; k < n_u && cnt < max_sp_cap; ++k) out[cnt++] = s_cand[k];
        }
        s_n_sp = cnt;
    }
    __syncthreads();

    const int n_sp = s_n_sp;
    const int total_n = (n_sp + eff_local <= max_out) ? (n_sp + eff_local) : max_out;
    const int copy_local = total_n - n_sp;
    for (int j = tid; j < copy_local; j += 256) {
        out[n_sp + j] = local_lo + j;
    }
    __syncthreads();

    int32_t* const cache_dst = d_qsa_sel + kMtpQsaReuseCacheOff;
    for (int i = tid; i < total_n; i += 256) {
        cache_dst[i] = out[i];
    }
    __syncthreads();
    if (tid == 0) {
        d_qsa_sel[kMtpQsaReuseCountIdx] = total_n;
        st[3] = total_n;
    }
}

__launch_bounds__(256, 2)
__global__ void mtp_qsa_sparse_reuse_append_slots_agx_kernel(
    int32_t* __restrict__ steps,
    int n_slots,
    int32_t* d_qsa_sel_slots,
    int eff_win,
    int32_t* __restrict__ ident_out,
    long long ids_stride,
    const int32_t* floor_cells) {
    __shared__ int s_dup;
    __shared__ int s_cnt;

    const int q = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (q >= n_slots || steps == nullptr || ident_out == nullptr || ids_stride <= 0) return;

    int32_t* const st = steps + q * 4;
    const int n_kv = st[1];
    int fl = (floor_cells != nullptr) ? ld_cv_i32(floor_cells + q) : 0;
    if (fl < 0) fl = 0;
    if (fl > n_kv) fl = n_kv;
    const int avail = n_kv - fl;
    const int eff_lim = (eff_win > 0 && eff_win < static_cast<int>(ids_stride))
                            ? eff_win
                            : static_cast<int>(ids_stride);
    const int dense_n = (avail < eff_lim) ? avail : eff_lim;
    const int win_lo = n_kv - dense_n;
    int32_t* const out = ident_out + static_cast<size_t>(q) * static_cast<size_t>(ids_stride);
    int32_t* const d_qsa_sel =
        (d_qsa_sel_slots != nullptr) ? (d_qsa_sel_slots + static_cast<size_t>(q) * kMtpQsaReuseTotalInts) : nullptr;

    const int raw_cnt = (d_qsa_sel != nullptr) ? d_qsa_sel[kMtpQsaReuseCountIdx] : kMtpQsaReuseDenseSentinel;
    if (d_qsa_sel == nullptr || raw_cnt < 0 || d_qsa_sel[0] == kMtpQsaReuseDenseSentinel) {
        for (int j = tid; j < dense_n; j += 256) out[j] = win_lo + j;
        __syncthreads();
        if (tid == 0) st[3] = dense_n;
        return;
    }

    int32_t* const cache = d_qsa_sel + kMtpQsaReuseCacheOff;
    const int max_out = (ids_stride < kMtpQsaReuseCap) ? static_cast<int>(ids_stride) : kMtpQsaReuseCap;
    const int cur_cnt = (raw_cnt < max_out) ? raw_cnt : max_out;
    const int new_pos = n_kv - 1;

    if (tid == 0) {
        s_dup = 0;
        s_cnt = cur_cnt;
    }
    __syncthreads();

    for (int i = tid; i < cur_cnt; i += 256) {
        if (cache[i] == new_pos) {
            atomicOr(&s_dup, 1);
        }
    }
    __syncthreads();

    if (tid == 0 && s_dup == 0 && new_pos >= fl && new_pos < n_kv && cur_cnt < max_out) {
        cache[cur_cnt] = new_pos;
        const int next_cnt = cur_cnt + 1;
        d_qsa_sel[kMtpQsaReuseCountIdx] = next_cnt;
        s_cnt = next_cnt;
    }
    __syncthreads();

    const int final_cnt = s_cnt;
    for (int i = tid; i < final_cnt; i += 256) {
        out[i] = cache[i];
    }
    __syncthreads();
    if (tid == 0) {
        st[3] = final_cnt;
    }
}

// =================================================================================================
// 3. 1-Step-Deferred GPU Multi-EOS Verdict Check (STRATA_DEFERRED_GPU_EOS=1)
// =================================================================================================
// Single warp (32 threads, 0 SMEM, 0 B ptxas reg-spills): reads mapped `d_out_toks` (`m_out_`) and `m_state`
// strictly via coherent `ld.global.cv` (0 LDG.E.CONSTANT), checks all configured stop/EOS IDs,
// and publishes packed `(armed_seq << 1) | any_eos` to mapped host memory via `__threadfence_system()`.

__launch_bounds__(32, 1)
__global__ void deferred_gpu_eos_check_agx_kernel(
    int32_t* d_out_toks,
    int n_rows,
    DeferredGpuEosState* m_state) {
    if (m_state == nullptr) return;
    const int lane = static_cast<int>(threadIdx.x);

    const uint32_t overflow = ld_cv_u32(&m_state->overflow_flag);
    if (overflow != 0u || d_out_toks == nullptr || n_rows <= 0) {
        if (lane == 0) {
            const uint32_t flag = (overflow != 0u) ? 1u : 0u;
            m_state->eos_row_mask = (flag != 0u) ? 0xFFFFFFFFu : 0u;
            m_state->eos_hit_flag = flag;
            __threadfence_system();
            const uint64_t seq = ld_cv_u64(&m_state->armed_seq);
            m_state->packed_seq_flag = (seq << 1) | static_cast<uint64_t>(flag);
            __threadfence_system();
        }
        return;
    }

    const int raw_n_eos = ld_cv_i32(&m_state->n_eos);
    const int n_eos = (raw_n_eos > kDeferredEosMaxStopIds)
                          ? kDeferredEosMaxStopIds
                          : ((raw_n_eos < 0) ? 0 : raw_n_eos);
    bool lane_hit = false;
    uint32_t row_bits = 0u;
    for (int r = lane; r < n_rows; r += 32) {
        const int32_t tok = ld_cv_i32(d_out_toks + r);
        for (int e = 0; e < n_eos; ++e) {
            if (tok == ld_cv_i32(&m_state->eos_ids[e])) {
                lane_hit = true;
                if (r < 32) row_bits |= (1u << r);
                break;
            }
        }
    }

    const uint32_t any_mask = __ballot_sync(0xFFFFFFFFu, lane_hit);
    uint32_t combined_rows = row_bits;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        combined_rows |= __shfl_xor_sync(0xFFFFFFFFu, combined_rows, off);
    }

    if (lane == 0) {
        const uint32_t any_eos = (any_mask != 0u) ? 1u : 0u;
        m_state->eos_row_mask = combined_rows;
        m_state->eos_hit_flag = any_eos;
        __threadfence_system();
        const uint64_t seq = ld_cv_u64(&m_state->armed_seq);
        m_state->packed_seq_flag = (seq << 1) | static_cast<uint64_t>(any_eos);
        __threadfence_system();
    }
}

// =================================================================================================
// 4. Multi-Pool Full-Chain Conditional Graph Gate (`STRATA_MTP_FULL_CHAIN_GRAPH=1`)
// =================================================================================================
// Single-warp (32 threads, 0 SMEM, 0 B ptxas reg-spills): reads portable mapped `m_all_matched` via coherent
// `ld.global.cv.u32` (0 LDG.E.CONSTANT) and drives `cudaGraphSetConditional(cond_handle, !all_matched)`.

#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
__launch_bounds__(32, 1)
__global__ void mtp_full_chain_cond_gate_agx_kernel(
    const uint32_t* m_all_matched,
    unsigned long long cond_handle_raw) {
    if (threadIdx.x != 0 || m_all_matched == nullptr || cond_handle_raw == 0ull) return;
    const uint32_t all_matched = ld_cv_u32(m_all_matched);
    const unsigned int run_body = (all_matched == 0u) ? 1u : 0u;
#if defined(__CUDA_ARCH__)
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle_raw), run_body);
#else
    (void) run_body;
#endif
}
#endif

}  // namespace

bool try_piped_moe_trunc_mask_agx(VerifyMoeTruncDesc* m_desc,
                                  int32_t* expert_ids,
                                  int tb,
                                  int n_rows,
                                  int k_experts,
                                  void* stream) noexcept {
    if (m_desc == nullptr || expert_ids == nullptr || n_rows <= 1 || k_experts <= 0) return false;
    piped_moe_trunc_mask_agx_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        m_desc, expert_ids, tb, n_rows, k_experts);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_mtp_qsa_sparse_reuse_init_agx(int32_t* steps,
                                       int n_rows,
                                       int32_t* d_qsa_sel,
                                       int max_sparse,
                                       int local_win,
                                       int eff_win,
                                       int32_t* ident_out,
                                       int64_t ids_stride,
                                       int32_t* floor_cell,
                                       void* stream) noexcept {
    if (steps == nullptr || n_rows <= 0 || ident_out == nullptr || ids_stride <= 0) return false;
    {
        static std::atomic<bool> s_logged_qsa_reuse{false};
        if (!s_logged_qsa_reuse.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] mtp_reuse_qsa_index: active\n");
        }
    }
    mtp_qsa_sparse_reuse_init_agx_kernel<<<dim3(1u, static_cast<unsigned int>(n_rows)), 256, 0,
                                           static_cast<cudaStream_t>(stream)>>>(
        steps, n_rows, d_qsa_sel, max_sparse, local_win, eff_win, ident_out,
        static_cast<long long>(ids_stride), floor_cell);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_mtp_qsa_sparse_reuse_append_agx(int32_t* steps,
                                         int32_t* d_qsa_sel,
                                         int eff_win,
                                         int32_t* ident_out,
                                         int64_t ids_stride,
                                         int32_t* floor_cell,
                                         void* stream) noexcept {
    if (steps == nullptr || ident_out == nullptr || ids_stride <= 0) return false;
    mtp_qsa_sparse_reuse_append_agx_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        steps, d_qsa_sel, eff_win, ident_out, static_cast<long long>(ids_stride), floor_cell);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_mtp_qsa_sparse_reuse_init_slots_agx(int32_t* steps,
                                             int n_slots,
                                             int32_t* d_qsa_sel_slots,
                                             int max_sparse,
                                             int local_win,
                                             int eff_win,
                                             int32_t* ident_out,
                                             int64_t ids_stride,
                                             const int32_t* floor_cells,
                                             void* stream) noexcept {
    if (steps == nullptr || n_slots <= 0 || ident_out == nullptr || ids_stride <= 0) return false;
    {
        static std::atomic<bool> s_logged_qsa_reuse_slots{false};
        if (!s_logged_qsa_reuse_slots.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] mtp_reuse_qsa_index_slots: active (n_slots=%d)\n", n_slots);
        }
    }
    mtp_qsa_sparse_reuse_init_slots_agx_kernel<<<dim3(1u, static_cast<unsigned int>(n_slots)), 256, 0,
                                                 static_cast<cudaStream_t>(stream)>>>(
        steps, n_slots, d_qsa_sel_slots, max_sparse, local_win, eff_win, ident_out,
        static_cast<long long>(ids_stride), floor_cells);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_mtp_qsa_sparse_reuse_append_slots_agx(int32_t* steps,
                                               int n_slots,
                                               int32_t* d_qsa_sel_slots,
                                               int eff_win,
                                               int32_t* ident_out,
                                               int64_t ids_stride,
                                               const int32_t* floor_cells,
                                               void* stream) noexcept {
    if (steps == nullptr || n_slots <= 0 || ident_out == nullptr || ids_stride <= 0) return false;
    mtp_qsa_sparse_reuse_append_slots_agx_kernel<<<dim3(1u, static_cast<unsigned int>(n_slots)), 256, 0,
                                                   static_cast<cudaStream_t>(stream)>>>(
        steps, n_slots, d_qsa_sel_slots, eff_win, ident_out, static_cast<long long>(ids_stride), floor_cells);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_deferred_gpu_eos_check_agx(int32_t* d_out_toks,
                                    int n_rows,
                                    DeferredGpuEosState* m_state,
                                    void* stream) noexcept {
    if (m_state == nullptr) return false;
    deferred_gpu_eos_check_agx_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        d_out_toks, n_rows, m_state);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool mtp_full_chain_cond_graph_supported_agx() noexcept {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    return true;
#else
    return false;
#endif
}

bool try_mtp_full_chain_cond_gate_agx(const uint32_t* m_all_matched,
                                      unsigned long long cond_handle_raw,
                                      void* stream) noexcept {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    if (m_all_matched == nullptr || cond_handle_raw == 0ull) return false;
    mtp_full_chain_cond_gate_agx_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        m_all_matched, cond_handle_raw);
    return cudaPeekAtLastError() == cudaSuccess;
#else
    (void) m_all_matched; (void) cond_handle_raw; (void) stream;
    return false;
#endif
}

}  // namespace strata::agx::cuda
