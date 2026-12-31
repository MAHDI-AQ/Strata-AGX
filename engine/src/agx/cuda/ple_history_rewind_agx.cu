// src/agx/cuda/ple_history_rewind_agx.cu - 0-ULP 128-ch/CTA SMEM PLE History Rewind Kernel.
//
// Standalone -rdc=false CUDA sidecar TU compiled into `strata_kernels` without `-use_fast_math`.
// Reconstructs channel-major `[D][9]` (`hist[c*9 + r]`) PLE history bitwise (`memcmp == 0`) from
// pre-window `prev_hist[g]` and token-major `[T][D]` normalized conv inputs `norm_rows` using
// pure 32-bit `uint32_t`/`uint4` bit copies (preserving `+0.0f`, `-0.0f`, subnormals, and NaNs).
//
// Microarchitecture invariants (sm_86 & sm_89):
//   - `__launch_bounds__(128, 8)` (4 warps/CTA, ~24-28 regs, 0 B STACK, 0 B ptxas local reg-spills).
//   - `__shared__ alignas(16) uint32_t s_tile[128 * 9]` (4,608 B; 288 uint4s/CTA; gcd(9, 32) == 1
//     -> 0 SMEM bank conflicts on channel shift AND new-row fill).
//   - 8 explicit scalar registers `v0..v7` for in-SMEM left-shift (ZERO local array spills).
//   - Coherent `ld.global.cg.s32` + `ld.global.L1::no_allocate.{u32,v4.u32}` (ZERO `LDG.*CONSTANT`!).
//   - In-place safe (`dst_hist == prev_hist`) via disjoint 128-ch CTA tiles + `__syncthreads()`.

#include "strata/agx/ple_history_rewind.hpp"
#include "strata/agx/indirect_slot_map.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::agx::cuda {
namespace {

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_PLE_REWIND_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_PLE_REWIND_GRID_CONSTANT const
#endif

__device__ __forceinline__ int32_t ple_ld_cg_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v = 0;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ple_ld_na_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ple_ld_na_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void ple_st_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

__global__ void __launch_bounds__(128, 8)
ple_history_rewind_agx_kernel(
    STRATA_AGX_PLE_REWIND_GRID_CONSTANT PleRewindGroupsAgx g,
    const float* norm_rows,
    int dim) {
    const int grp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int c0  = static_cast<int>(blockIdx.x) * 128;

    const int run_len = static_cast<int>(g.run_len[grp]);
    int a = ple_ld_cg_i32(g.keep_ptr[grp]);
    if (a < 0) a = 0;
    if (a > run_len) a = run_len;

    const size_t hist_off_f = static_cast<size_t>(c0) * 9u;
    uint4* dst_u4 = reinterpret_cast<uint4*>(g.dst_hist[grp] + hist_off_f);
    const uint4* prev_u4 = reinterpret_cast<const uint4*>(g.prev_hist[grp] + hist_off_f);

    if (a == 0) {
        if (g.dst_hist[grp] == g.prev_hist[grp]) return;
        for (int i = tid; i < 288; i += 128) {
            ple_st_u4(dst_u4 + i, ple_ld_na_u4(prev_u4 + i));
        }
        return;
    }

    __shared__ alignas(16) uint32_t s_tile[128 * 9];
    uint4* s_u4 = reinterpret_cast<uint4*>(s_tile);

    if (a < 9) {
        for (int i = tid; i < 288; i += 128) {
            s_u4[i] = ple_ld_na_u4(prev_u4 + i);
        }
        __syncthreads();

        // Explicit 8-scalar-register shift (gcd(9, 32) == 1 -> 0 bank conflicts, 0 B STACK spill).
        const int base = tid * 9;
        const uint32_t v0 = (0 + a < 9) ? s_tile[base + 0 + a] : 0u;
        const uint32_t v1 = (1 + a < 9) ? s_tile[base + 1 + a] : 0u;
        const uint32_t v2 = (2 + a < 9) ? s_tile[base + 2 + a] : 0u;
        const uint32_t v3 = (3 + a < 9) ? s_tile[base + 3 + a] : 0u;
        const uint32_t v4 = (4 + a < 9) ? s_tile[base + 4 + a] : 0u;
        const uint32_t v5 = (5 + a < 9) ? s_tile[base + 5 + a] : 0u;
        const uint32_t v6 = (6 + a < 9) ? s_tile[base + 6 + a] : 0u;
        const uint32_t v7 = (7 + a < 9) ? s_tile[base + 7 + a] : 0u;
        __syncthreads();

        if (0 + a < 9) s_tile[base + 0] = v0;
        if (1 + a < 9) s_tile[base + 1] = v1;
        if (2 + a < 9) s_tile[base + 2] = v2;
        if (3 + a < 9) s_tile[base + 3] = v3;
        if (4 + a < 9) s_tile[base + 4] = v4;
        if (5 + a < 9) s_tile[base + 5] = v5;
        if (6 + a < 9) s_tile[base + 6] = v6;
        if (7 + a < 9) s_tile[base + 7] = v7;
        __syncthreads();
    }

    const int n_new   = (a < 9) ? a : 9;
    const int t_start = static_cast<int>(g.first_row[grp]) + (a - n_new);
    const int r_start = 9 - n_new;

    // 128-thread coalesced uint32_t loads (4 x 128B sectors/row) + gcd(9, 32) == 1 -> 0-way SMEM bank conflicts.
    const uint32_t* norm_u32 = reinterpret_cast<const uint32_t*>(norm_rows);
    const size_t dim_u32     = static_cast<size_t>(dim);
    const size_t col_u32     = static_cast<size_t>(c0 + tid);
    const int s_base         = tid * 9 + r_start;

    for (int k = 0; k < n_new; ++k) {
        s_tile[s_base + k] = ple_ld_na_u32(
            norm_u32 + static_cast<size_t>(t_start + k) * dim_u32 + col_u32);
    }
    __syncthreads();

    for (int i = tid; i < 288; i += 128) {
        ple_st_u4(dst_u4 + i, s_u4[i]);
    }
}

__device__ __forceinline__ int32_t ple_rw_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t ple_rw_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

__global__ void __launch_bounds__(128, 8)
ple_history_rewind_indirect_agx_kernel(
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    const float* norm_rows,
    const int32_t* commit_buf_base,
    int64_t commit_stride,
    int dim) {
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= ple_rw_ind_ld_i32(&d_desc->n_runs)) return;
    const int b       = ple_rw_ind_ld_i8(d_desc->run_slot, grp);
    const int first_r = ple_rw_ind_ld_i8(d_desc->run_first, grp);
    const int run_len = ple_rw_ind_ld_i8(d_desc->run_ntok, grp);
    if (b < 0 || b >= d_tbl->n_slots || run_len <= 0) return;

    float* const dst_hist_p = d_tbl->ple_hist[b];
    const float* const prev_hist_p = d_tbl->ple_prev[b];
    if (dst_hist_p == nullptr || prev_hist_p == nullptr) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int c0  = static_cast<int>(blockIdx.x) * 128;

    int a = ple_ld_cg_i32(commit_buf_base + static_cast<size_t>(b) * static_cast<size_t>(commit_stride));
    if (a < 0) a = 0;
    if (a > run_len) a = run_len;

    const size_t hist_off_f = static_cast<size_t>(c0) * 9u;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_hist_p + hist_off_f);
    const uint4* prev_u4 = reinterpret_cast<const uint4*>(prev_hist_p + hist_off_f);

    if (a == 0) {
        if (dst_hist_p == prev_hist_p) return;
        for (int i = tid; i < 288; i += 128) {
            ple_st_u4(dst_u4 + i, ple_ld_na_u4(prev_u4 + i));
        }
        return;
    }

    __shared__ alignas(16) uint32_t s_tile[128 * 9];
    uint4* s_u4 = reinterpret_cast<uint4*>(s_tile);

    if (a < 9) {
        for (int i = tid; i < 288; i += 128) {
            s_u4[i] = ple_ld_na_u4(prev_u4 + i);
        }
        __syncthreads();

        const int base = tid * 9;
        const uint32_t v0 = (0 + a < 9) ? s_tile[base + 0 + a] : 0u;
        const uint32_t v1 = (1 + a < 9) ? s_tile[base + 1 + a] : 0u;
        const uint32_t v2 = (2 + a < 9) ? s_tile[base + 2 + a] : 0u;
        const uint32_t v3 = (3 + a < 9) ? s_tile[base + 3 + a] : 0u;
        const uint32_t v4 = (4 + a < 9) ? s_tile[base + 4 + a] : 0u;
        const uint32_t v5 = (5 + a < 9) ? s_tile[base + 5 + a] : 0u;
        const uint32_t v6 = (6 + a < 9) ? s_tile[base + 6 + a] : 0u;
        const uint32_t v7 = (7 + a < 9) ? s_tile[base + 7 + a] : 0u;
        __syncthreads();

        if (0 + a < 9) s_tile[base + 0] = v0;
        if (1 + a < 9) s_tile[base + 1] = v1;
        if (2 + a < 9) s_tile[base + 2] = v2;
        if (3 + a < 9) s_tile[base + 3] = v3;
        if (4 + a < 9) s_tile[base + 4] = v4;
        if (5 + a < 9) s_tile[base + 5] = v5;
        if (6 + a < 9) s_tile[base + 6] = v6;
        if (7 + a < 9) s_tile[base + 7] = v7;
        __syncthreads();
    }

    const int n_new   = (a < 9) ? a : 9;
    const int t_start = first_r + (a - n_new);
    const int r_start = 9 - n_new;

    const uint32_t* norm_u32 = reinterpret_cast<const uint32_t*>(norm_rows);
    const size_t dim_u32     = static_cast<size_t>(dim);
    const size_t col_u32     = static_cast<size_t>(c0 + tid);
    const int s_base         = tid * 9 + r_start;

    for (int k = 0; k < n_new; ++k) {
        s_tile[s_base + k] = ple_ld_na_u32(
            norm_u32 + static_cast<size_t>(t_start + k) * dim_u32 + col_u32);
    }
    __syncthreads();

    for (int i = tid; i < 288; i += 128) {
        ple_st_u4(dst_u4 + i, s_u4[i]);
    }
}

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

}  // namespace

bool try_ple_history_rewind_commit_groups_agx(const PleRewindGroupsAgx& groups,
                                              const float* norm_rows,
                                              int dim,
                                              void* stream) noexcept {
    if (stream == nullptr || norm_rows == nullptr || dim <= 0 || (dim & 127) != 0) return false;
    if (!is_aligned16(norm_rows)) return false;
    if (groups.n_groups <= 0 || groups.n_groups > strata::kernels::kWindowMaxT) return false;

    for (int i = 0; i < groups.n_groups; ++i) {
        if (groups.dst_hist[i] == nullptr || groups.prev_hist[i] == nullptr || groups.keep_ptr[i] == nullptr) {
            return false;
        }
        if (!is_aligned16(groups.dst_hist[i]) || !is_aligned16(groups.prev_hist[i])) return false;
        if (groups.first_row[i] < 0 || groups.run_len[i] <= 0) return false;
    }

    const dim3 grid(static_cast<unsigned>(dim / 128), static_cast<unsigned>(groups.n_groups), 1u);
    ple_history_rewind_agx_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        groups, norm_rows, dim);
    return cudaGetLastError() == cudaSuccess;
}

bool try_ple_history_rewind_commit_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    const float* norm_win, const int32_t* commit_buf_base, int64_t commit_stride,
    int max_runs, int dim, void* stream) noexcept {
    if (!d_desc || !d_tbl || !norm_win || !commit_buf_base || !stream) return false;
    if (dim <= 0 || (dim & 127) != 0 || !is_aligned16(norm_win)) return false;
    if (commit_stride <= 0 || max_runs <= 0 || max_runs > kIndirectMaxRuns) return false;
    const dim3 grid(static_cast<unsigned>(dim / 128), static_cast<unsigned>(max_runs), 1u);
    ple_history_rewind_indirect_agx_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_tbl, norm_win, commit_buf_base, commit_stride, dim);
    return cudaGetLastError() == cudaSuccess;
}

bool try_ple_history_rewind_commit_solo_agx(float* dst_hist,
                                            const float* prev_hist,
                                            const float* norm_rows,
                                            const int32_t* keep_ptr,
                                            int max_t,
                                            int dim,
                                            void* stream) noexcept {
    if (max_t <= 0 || max_t > 32767) return false;
    PleRewindGroupsAgx g{};
    g.dst_hist[0]  = dst_hist;
    g.prev_hist[0] = prev_hist;
    g.keep_ptr[0]  = keep_ptr;
    g.first_row[0] = 0;
    g.run_len[0]   = static_cast<int16_t>(max_t);
    g.n_groups     = 1;
    return try_ple_history_rewind_commit_groups_agx(g, norm_rows, dim, stream);
}

}  // namespace strata::agx::cuda
