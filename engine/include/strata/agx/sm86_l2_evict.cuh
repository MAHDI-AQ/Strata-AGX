#pragma once
// include/strata/agx/sm86_l2_evict.cuh - Opt-in sm_80+ PTX L2::evict_first & streaming cache hints.
//
// Header-only sidecar helper for Ampere sm_86 (6 MiB L2) and Ada sm_89 streaming loads/stores:
//   - `sm86_l2_evict_first_policy()`: creates an L2::evict_first cache policy handle on sm_80+.
//   - `sm86_cp_async_cg_16_ef` / `sm86_cp_async_cg_16_z_ef`: 128-bit L2-evict-first async copies
//     into shared memory (emits LDGSTS.E.BYPASS.128.EF so streamed expert weights never thrash
//     the persisting activation/Q8_1 working set inside the 6 MiB GA102 L2).
//   - `sm86_ldg_v4_ef` (read-only weights, `.nc`), `sm86_ldg_v4_ef_coherent` /
//     `sm86_ldg_u32_ef_coherent` (coherent mutable mapped memory, NO `.nc`), and `sm86_stg_v4_cs`.
//   - `sm86_l2_ef_sync_sym`: host-side per-device __constant__ flag sync (strictly no-op during
//     CUDA Graph capture; pre-synced at Verifier init before any capture).

#include "strata/agx/env_prefill.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace strata::agx {

inline std::atomic<uint8_t>* sm86_w64_l2_ef_synced_flags() noexcept {
    static std::atomic<uint8_t> synced[64]{};
    return synced;
}

inline std::mutex& sm86_w64_l2_ef_sync_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

/// Synchronize a per-TU `__constant__ int` L2::evict_first toggle on `dev` strictly outside CUDA Graph capture.
/// Zero CUDA API calls on the default OFF path (`STRATA_SM86_L2_EVICT_FIRST=0`) and after initial sync.
template <typename CopyFn>
inline void sm86_l2_ef_sync_sym(int dev, cudaStream_t stream, CopyFn&& copy_fn) noexcept {
    if (dev < 0 || dev >= 64) return;
    const bool want_on = prefill_env().sm86_l2_evict_first;
    const uint8_t want_state = want_on ? 2u : 1u;
    auto* flags = sm86_w64_l2_ef_synced_flags();
    const uint8_t cur = flags[dev].load(std::memory_order_acquire);
    // Initial __constant__ symbol value is 0: when default OFF and never armed on this device, skip all CUDA calls.
    if (cur == want_state || (cur == 0u && !want_on)) return;

    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return;  // Capture-safe: never call cudaMemcpyToSymbol during active CUDA Graph capture.
        }
    }

    std::lock_guard<std::mutex> lk(sm86_w64_l2_ef_sync_mutex());
    const uint8_t cur2 = flags[dev].load(std::memory_order_acquire);
    if (cur2 == want_state || (cur2 == 0u && !want_on)) return;

    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    } else {
        prev_dev = -1;
    }

    const int val = want_on ? 1 : 0;
    if (copy_fn(val) == cudaSuccess) {
        flags[dev].store(want_state, std::memory_order_release);
    } else {
        (void) cudaGetLastError();
    }

    if (prev_dev >= 0) {
        (void) cudaSetDevice(prev_dev);
    }
}

#if defined(__CUDACC__)

/// Create a 100% fractional L2::evict_first cache policy handle on sm_80+ (0 on older archs).
__device__ __forceinline__ uint64_t sm86_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

/// 128-bit cp.async.cg with L2::128B prefetch (strictly zero .L2::cache_hint on cp.async for sm_86 safety).
__device__ __forceinline__ void sm86_cp_async_cg_16_ef(unsigned sm, uintptr_t src, uint64_t policy) {
    (void) policy;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                 :: "r"(sm), "l"(src) : "memory");
#else
    (void) sm; (void) src;
#endif
}

/// 128-bit predicated/zero-fill cp.async.cg with L2::128B prefetch (strictly zero .L2::cache_hint on cp.async).
__device__ __forceinline__ void sm86_cp_async_cg_16_z_ef(unsigned sm, uintptr_t src, int z, uint64_t policy) {
    (void) policy;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(sm), "l"(src), "r"(z) : "memory");
#else
    (void) sm; (void) src; (void) z;
#endif
}

/// Runtime-gated cp.async.cg wrapper (upstream-identical when ef_on == 0; L2::evict_first when ef_on != 0).
__device__ __forceinline__ void sm86_cp_async_cg_16_maybe_ef(unsigned sm, uintptr_t src, int ef_on) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (ef_on != 0) {
        sm86_cp_async_cg_16_ef(sm, src, sm86_l2_evict_first_policy());
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
    }
#else
    (void) sm; (void) src; (void) ef_on;
#endif
}

/// Runtime-gated predicated cp.async.cg wrapper (upstream-identical when ef_on == 0; L2::evict_first when ef_on != 0).
__device__ __forceinline__ void sm86_cp_async_cg_16_z_maybe_ef(unsigned sm, uintptr_t src, int z, int ef_on) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (ef_on != 0) {
        sm86_cp_async_cg_16_z_ef(sm, src, z, sm86_l2_evict_first_policy());
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
    }
#else
    (void) sm; (void) src; (void) z; (void) ef_on;
#endif
}

/// Single-branch hoisted L2::evict_first cp.async.cg unrolled stager for W64_TC 64-row super-blocks.
/// Mirrors upstream straight-line `#pragma unroll` stateless addressing (zero nested loop back-edge,
/// zero extra GPRs — `createpolicy` lowers to `UMOV UR*, 0x12f00000`) so register-tight exact kernels
/// (`REG=128`) incur zero stack spill growth while emitting `LDGSTS.E.BYPASS.LTC128B.128 desc[UR]`.
template <int SB_S, bool kUnaligned>
__device__ __forceinline__ void sm86_w64_cpasync_ef_loop(
    uint8_t* s_w, const uint8_t* base, int r0, size_t row_bytes, size_t k_off,
    int hw, int hl, uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint64_t ef_pol = sm86_l2_evict_first_policy();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sr = hw * 8 + i;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * row_bytes + k_off;
        if constexpr (kUnaligned) {
            const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const int z = full16 ? 16 : 0;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * SB_S + static_cast<size_t>(hl) * 16u));
            sm86_cp_async_cg_16_z_ef(sm, src, z, ef_pol);
        } else {
            const uintptr_t addr = raw + static_cast<size_t>(hl) * 16u;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * SB_S + static_cast<size_t>(hl) * 16u));
            sm86_cp_async_cg_16_ef(sm, addr, ef_pol);
        }
    }
#else
    (void) s_w; (void) base; (void) r0; (void) row_bytes; (void) k_off;
    (void) hw; (void) hl; (void) blob_lo; (void) blob_hi;
#endif
}

/// 128-bit streaming global load bypassing L1 allocation with L2::evict_first policy hint.
/// Uses `.nc` (non-coherent read-only cache) — strictly for immutable read-only weights ONLY.
__device__ __forceinline__ uint4 sm86_ldg_v4_ef(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(policy));
    return v;
#else
    (void) policy;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

/// Coherent 128-bit streaming global load bypassing L1 allocation with L2::evict_first policy hint.
/// Omits `.nc` (ZERO `.CONSTANT` cache path) so reads from mutable mapped host memory or peer-GPU
/// buffers stay strictly coherent with `fence.acq_rel.sys` and external writes across Graph replays.
__device__ __forceinline__ uint4 sm86_ldg_v4_ef_coherent(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(policy)
                 : "memory");
    return v;
#else
    (void) policy;
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

/// Coherent 32-bit streaming global load bypassing L1 allocation with L2::evict_first policy hint.
/// Omits `.nc` so unaligned / scalar tail reads from mutable mapped memory emit ZERO `.CONSTANT`.
__device__ __forceinline__ uint32_t sm86_ldg_u32_ef_coherent(const uint32_t* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(policy)
                 : "memory");
    return v;
#else
    (void) policy;
    return *ptr;
#endif
}

/// 128-bit cache-streaming global store (`st.global.cs.v4.u32`, 512 B/warp coalesced burst).
__device__ __forceinline__ void sm86_stg_v4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

/// 32-bit cache-streaming global store (`st.global.cs.u32`) for scalar tails / unaligned fallback.
__device__ __forceinline__ void sm86_stg_u32_cs(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

#endif  // __CUDACC__

}  // namespace strata::agx
