// src/agx/cuda/handoff_fp32_fused_agx.cu - 0-ULP coalesced 128-bit streaming FP32 decode handoff sidecar.
//
// Opt-in via STRATA_DEC_HANDOFF_FP32_FUSED=1 (default 0 = upstream-identical).
// Replaces 3x separate copy_from_mapped launches (R, bo, inj2) or scalar volatile handoff_publish
// with single-launch 128-bit (`uint4`) coalesced kernels using:
//   - `sm86_stg_v4_cs` (`st.global.cs.v4.u32`) for streaming pack / publish writes
//   - `sm86_ldg_v4_ef_coherent` / `sm86_ldg_u32_ef_coherent` (`ld.global.L1::no_allocate.L2::cache_hint`,
//     strictly NO `.nc` / ZERO `.CONSTANT`) for coherent streaming reads of mutable graph tensors
//     (R, bo, inj2) on pack/publish AND mutable mapped memory on unpack.
// Bit-exact (`memcmp == 0`) to stock 3-copy FP32 layout `[R (T*HC*N), bo (T*N), inj2 (T*HC)]`
// and bit-identical publish synchronization semantics (counter arrival + reset + drop check + flag=1).
// Compiled into strata_kernels without -use_fast_math (0 B ptxas reg-spills on sm_86 & sm_89).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/sm86_l2_evict.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ void copy_slice_stg_cs(
    uint32_t* __restrict__ dst, const uint32_t* src, int64_t count,
    int64_t gid, int64_t stride, uint64_t ef_pol) {
    const bool vec4_ok =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (vec4_ok) {
        const int64_t n4 = count >> 2;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int64_t i = gid; i < n4; i += stride) {
            const uint4 v = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i, ef_pol);
            strata::agx::sm86_stg_v4_cs(dst4 + i, v);
        }
        const int64_t tail_base = n4 << 2;
        if (gid < count - tail_base) {
            strata::agx::sm86_stg_u32_cs(
                dst + tail_base + gid,
                strata::agx::sm86_ldg_u32_ef_coherent(src + tail_base + gid, ef_pol));
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            strata::agx::sm86_stg_u32_cs(
                dst + i,
                strata::agx::sm86_ldg_u32_ef_coherent(src + i, ef_pol));
        }
    }
}

__device__ __forceinline__ void copy_slice_ldg_ef(
    uint32_t* __restrict__ dst, const uint32_t* src, int64_t count,
    int64_t gid, int64_t stride, uint64_t ef_pol) {
    const bool vec4_ok =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (vec4_ok) {
        const int64_t n4 = count >> 2;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int64_t i = gid; i < n4; i += stride) {
            dst4[i] = strata::agx::sm86_ldg_v4_ef_coherent(src4 + i, ef_pol);
        }
        const int64_t tail_base = n4 << 2;
        if (gid < count - tail_base) {
            dst[tail_base + gid] = strata::agx::sm86_ldg_u32_ef_coherent(src + tail_base + gid, ef_pol);
        }
    } else {
        for (int64_t i = gid; i < count; i += stride) {
            dst[i] = strata::agx::sm86_ldg_u32_ef_coherent(src + i, ef_pol);
        }
    }
}

__global__ void __launch_bounds__(256)
handoff_pack_fp32_fused_agx_kernel(
    uint32_t* __restrict__ hout,
    const uint32_t* R, int64_t na,
    const uint32_t* bo, int64_t nb,
    const uint32_t* inj2, int64_t nc) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint64_t ef_pol = strata::agx::sm86_l2_evict_first_policy();
    copy_slice_stg_cs(hout, R, na, gid, stride, ef_pol);
    copy_slice_stg_cs(hout + na, bo, nb, gid, stride, ef_pol);
    copy_slice_stg_cs(hout + na + nb, inj2, nc, gid, stride, ef_pol);
}

__global__ void __launch_bounds__(256)
handoff_unpack_fp32_fused_agx_kernel(
    const uint32_t* hin,
    uint32_t* __restrict__ R, int64_t na,
    uint32_t* __restrict__ bo, int64_t nb,
    uint32_t* __restrict__ inj2, int64_t nc) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint64_t ef_pol = strata::agx::sm86_l2_evict_first_policy();
    copy_slice_ldg_ef(R, hin, na, gid, stride, ef_pol);
    copy_slice_ldg_ef(bo, hin + na, nb, gid, stride, ef_pol);
    copy_slice_ldg_ef(inj2, hin + na + nb, nc, gid, stride, ef_pol);
}

__global__ void __launch_bounds__(256)
handoff_publish_fp32_fused_agx_kernel(
    uint32_t* __restrict__ hout,
    const uint32_t* R, int64_t na,
    const uint32_t* bo, int64_t nb,
    const uint32_t* inj2, int64_t nc,
    uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint64_t ef_pol = strata::agx::sm86_l2_evict_first_policy();
    copy_slice_stg_cs(hout, R, na, gid, stride, ef_pol);
    copy_slice_stg_cs(hout + na, bo, nb, gid, stride, ef_pol);
    copy_slice_stg_cs(hout + na + nb, inj2, nc, gid, stride, ef_pol);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // All writing lanes must fence their streaming payload stores at system scope BEFORE __syncthreads()
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(counter)
                     : "memory");
        if (prev == gridDim.x - 1u) {
            atomicExch(counter, 0u);
            uint32_t drop_v = 0u;
            if (drop != nullptr) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(drop_v)
                             : "l"(const_cast<const uint32_t*>(drop))
                             : "memory");
            }
            if (drop_v == 0u) {
                asm volatile("st.release.sys.global.u32 [%0], %1;"
                             :: "l"(flag), "r"(1u)
                             : "memory");
            }
        }
    }
#else
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1u) {
            *reinterpret_cast<volatile uint32_t*>(counter) = 0u;
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {
                *reinterpret_cast<volatile uint32_t*>(flag) = 1u;
                __threadfence_system();
            }
        }
    }
#endif
}

// Note: `hb_floats` is the per-row handoff stride `Verifier::handoff_floats(g) >= (HC + 1) * N + HC`
// (caller guarantees `n_rows * hb_floats` floats at `hand`, matching verify.cpp and handoff_bf16_agx.cu).
inline bool fp32_handoff_args_valid(
    const void* hand, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
    const void* R, const void* bo, const void* inj2,
    int64_t& na, int64_t& nb, int64_t& nc) noexcept {
    if (hand == nullptr || R == nullptr || bo == nullptr || inj2 == nullptr ||
        n_rows <= 0 || N <= 0 || HC <= 0 || hb_floats <= 0) {
        return false;
    }
    if (HC > (INT64_MAX - 1ll) || (HC + 1ll) > (INT64_MAX - HC) / N) return false;
    const int64_t min_hb = (HC + 1ll) * N + HC;
    if (hb_floats < min_hb) return false;
    const int64_t rows64 = static_cast<int64_t>(n_rows);
    if (rows64 > INT64_MAX / min_hb) return false;
    na = rows64 * HC * N;
    nb = rows64 * N;
    nc = rows64 * HC;
    return true;
}

inline unsigned fp32_handoff_blocks(int64_t na, int64_t nb, int64_t nc) noexcept {
    const int64_t max_slice = std::max(na, std::max(nb, nc));
    const int64_t n4 = (max_slice + 3ll) >> 2;
    const int64_t nb256 = (n4 + 255ll) / 256ll;
    return static_cast<unsigned>(std::max<int64_t>(1ll, std::min<int64_t>(nb256, 64ll)));
}

}  // namespace

bool try_handoff_pack_fp32_fused_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                     const float* R, const float* bo, const float* inj2, void* stream) noexcept {
    int64_t na = 0, nb = 0, nc = 0;
    if (!fp32_handoff_args_valid(hout, hb_floats, n_rows, N, HC, R, bo, inj2, na, nb, nc)) return false;
    const unsigned blocks = fp32_handoff_blocks(na, nb, nc);
    handoff_pack_fp32_fused_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint32_t*>(hout),
        reinterpret_cast<const uint32_t*>(R), na,
        reinterpret_cast<const uint32_t*>(bo), nb,
        reinterpret_cast<const uint32_t*>(inj2), nc);
    const bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        static std::atomic<bool> s_logged_fp32_fused{false};
        if (!s_logged_fp32_fused.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] dec_handoff_fp32_fused: active\n");
        }
    }
    return ok;
}

bool try_handoff_unpack_fp32_fused_agx(const void* hin, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                       float* R, float* bo, float* inj2, void* stream) noexcept {
    int64_t na = 0, nb = 0, nc = 0;
    if (!fp32_handoff_args_valid(hin, hb_floats, n_rows, N, HC, R, bo, inj2, na, nb, nc)) return false;
    const unsigned blocks = fp32_handoff_blocks(na, nb, nc);
    handoff_unpack_fp32_fused_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(hin),
        reinterpret_cast<uint32_t*>(R), na,
        reinterpret_cast<uint32_t*>(bo), nb,
        reinterpret_cast<uint32_t*>(inj2), nc);
    return cudaGetLastError() == cudaSuccess;
}

bool try_handoff_publish_fp32_fused_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                        const float* R, const float* bo, const float* inj2,
                                        uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop,
                                        void* stream) noexcept {
    if (counter == nullptr || flag == nullptr) return false;
    int64_t na = 0, nb = 0, nc = 0;
    if (!fp32_handoff_args_valid(hout, hb_floats, n_rows, N, HC, R, bo, inj2, na, nb, nc)) return false;
    const unsigned blocks = fp32_handoff_blocks(na, nb, nc);
    handoff_publish_fp32_fused_agx_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint32_t*>(hout),
        reinterpret_cast<const uint32_t*>(R), na,
        reinterpret_cast<const uint32_t*>(bo), nb,
        reinterpret_cast<const uint32_t*>(inj2), nc,
        counter, flag, drop);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
