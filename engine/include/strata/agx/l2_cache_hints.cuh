#pragma once
// include/strata/agx/l2_cache_hints.cuh - Opt-in sm_80+ L2::128B cp.async prefetch & LDG/STG cache hints.
//
// Dual-arch (Ampere sm_86 + Ada sm_89) header-only sidecar helper:
//   - `cp_async_cg_16_l2_128b` / `cp_async_cg_16_l2_128b_z`: 128-bit `cp.async.cg.shared.global.L2::128B`
//     prefetch copies into shared memory (strictly WITHOUT `.L2::cache_hint`, which is illegal on sm_8x
//     `cp.async` and triggers CUDA 715 illegal instruction on Ampere/Ada).
//   - `l2_evict_first_policy()`: creates a 100% fractional L2::evict_first policy handle for `ld.global`.
//   - `ldg_v4_ef` (immutable read-only weights, `.nc`), `ldg_v4_ef_coherent` / `ldg_u32_ef_coherent`
//     (coherent mutable mapped memory, NO `.nc`), and `stg_v4_cs` / `stg_u32_cs`.
//   - `l2_ef_sync_sym`: host-side per-device `__constant__` flag sync (strictly no-op during CUDA Graph
//     capture; pre-synced at Verifier init before any capture).

#include "strata/agx/env_prefill.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace strata::agx {

inline std::atomic<uint8_t>* w64_l2_hint_synced_flags() noexcept {
    static std::atomic<uint8_t> synced[64]{};
    return synced;
}

inline std::mutex& w64_l2_hint_sync_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

/// Synchronize a per-TU `__constant__ int` L2 cache-hint toggle on `dev` strictly outside CUDA Graph capture.
/// Zero CUDA API calls on the default OFF path (`STRATA_L2_EVICT_FIRST=0`) and after initial sync.
template <typename CopyFn>
inline void l2_ef_sync_sym(int dev, cudaStream_t stream, CopyFn&& copy_fn) noexcept {
    if (dev < 0 || dev >= 64) return;
    const bool want_on = prefill_env().sm86_l2_evict_first;
    const uint8_t want_state = want_on ? 2u : 1u;
    auto* flags = w64_l2_hint_synced_flags();
    const uint8_t cur = flags[dev].load(std::memory_order_acquire);
    if (cur == want_state || (cur == 0u && !want_on)) return;

    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return;  // Capture-safe: never call cudaMemcpyToSymbol during active CUDA Graph capture.
        }
    }

    std::lock_guard<std::mutex> lk(w64_l2_hint_sync_mutex());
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

// Legacy host alias (kept for 1-release source compatibility with existing callers).
template <typename CopyFn>
inline void sm86_l2_ef_sync_sym(int dev, cudaStream_t stream, CopyFn&& copy_fn) noexcept {
    l2_ef_sync_sym(dev, stream, static_cast<CopyFn&&>(copy_fn));
}

#if defined(__CUDACC__)

/// Create a 100% fractional L2::evict_first cache policy handle on sm_80+ (for `ld.global` only; NOT `cp.async`).
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

/// 128-bit `cp.async.cg` with `L2::128B` prefetch (strictly no `.L2::cache_hint` on `cp.async` on sm_8x).
__device__ __forceinline__ void cp_async_cg_16_l2_128b(unsigned sm, uintptr_t src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                 :: "r"(sm), "l"(src) : "memory");
#else
    (void) sm; (void) src;
#endif
}

/// 128-bit predicated/zero-fill `cp.async.cg` with `L2::128B` prefetch (strictly no `.L2::cache_hint`).
__device__ __forceinline__ void cp_async_cg_16_l2_128b_z(unsigned sm, uintptr_t src, int z) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(sm), "l"(src), "r"(z) : "memory");
#else
    (void) sm; (void) src; (void) z;
#endif
}

/// Runtime-gated `cp.async.cg` wrapper (plain `cp.async.cg` when hint_on == 0; `L2::128B` prefetch when != 0).
__device__ __forceinline__ void cp_async_cg_16_l2_128b_maybe(unsigned sm, uintptr_t src, int hint_on) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (hint_on != 0) {
        cp_async_cg_16_l2_128b(sm, src);
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
    }
#else
    (void) sm; (void) src; (void) hint_on;
#endif
}

/// Runtime-gated predicated `cp.async.cg` wrapper (plain when hint_on == 0; `L2::128B` prefetch when != 0).
__device__ __forceinline__ void cp_async_cg_16_l2_128b_z_maybe(unsigned sm, uintptr_t src, int z, int hint_on) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (hint_on != 0) {
        cp_async_cg_16_l2_128b_z(sm, src, z);
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
    }
#else
    (void) sm; (void) src; (void) z; (void) hint_on;
#endif
}

/// Unrolled 64-row super-block `cp.async.cg.L2::128B` stager for W64_TC exact kernels (0 extra GPRs, 0 spills).
template <int SB_S, bool kUnaligned>
__device__ __forceinline__ void w64_cpasync_l2_128b_loop(
    uint8_t* s_w, const uint8_t* base, int r0, size_t row_bytes, size_t k_off,
    int hw, int hl, uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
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
            cp_async_cg_16_l2_128b_z(sm, src, z);
        } else {
            const uintptr_t addr = raw + static_cast<size_t>(hl) * 16u;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * SB_S + static_cast<size_t>(hl) * 16u));
            cp_async_cg_16_l2_128b(sm, addr);
        }
    }
#else
    (void) s_w; (void) base; (void) r0; (void) row_bytes; (void) k_off;
    (void) hw; (void) hl; (void) blob_lo; (void) blob_hi;
#endif
}

/// 128-bit streaming global load bypassing L1 allocation with L2::evict_first policy hint.
/// Uses `.nc` (non-coherent read-only cache) — strictly for immutable read-only weights ONLY.
__device__ __forceinline__ uint4 ldg_v4_ef(const void* ptr, uint64_t policy) {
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
/// Omits `.nc` so reads from mutable mapped host memory or peer-GPU buffers remain strictly coherent.
__device__ __forceinline__ uint4 ldg_v4_ef_coherent(const void* ptr, uint64_t policy) {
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
__device__ __forceinline__ uint32_t ldg_u32_ef_coherent(const uint32_t* ptr, uint64_t policy) {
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
__device__ __forceinline__ void stg_v4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

/// 32-bit cache-streaming global store (`st.global.cs.u32`) for scalar tails / unaligned fallback.
__device__ __forceinline__ void stg_u32_cs(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

// ---- 1-release source-compatibility inline forwarding aliases (zero upstream TU edits required) ----
__device__ __forceinline__ uint64_t sm86_l2_evict_first_policy() { return l2_evict_first_policy(); }
__device__ __forceinline__ void sm86_cp_async_cg_16_ef(unsigned sm, uintptr_t src, uint64_t /*unused*/) {
    cp_async_cg_16_l2_128b(sm, src);
}
__device__ __forceinline__ void sm86_cp_async_cg_16_z_ef(unsigned sm, uintptr_t src, int z, uint64_t /*unused*/) {
    cp_async_cg_16_l2_128b_z(sm, src, z);
}
__device__ __forceinline__ void sm86_cp_async_cg_16_maybe_ef(unsigned sm, uintptr_t src, int hint_on) {
    cp_async_cg_16_l2_128b_maybe(sm, src, hint_on);
}
__device__ __forceinline__ void sm86_cp_async_cg_16_z_maybe_ef(unsigned sm, uintptr_t src, int z, int hint_on) {
    cp_async_cg_16_l2_128b_z_maybe(sm, src, z, hint_on);
}
template <int SB_S, bool kUnaligned>
__device__ __forceinline__ void sm86_w64_cpasync_ef_loop(
    uint8_t* s_w, const uint8_t* base, int r0, size_t row_bytes, size_t k_off,
    int hw, int hl, uintptr_t blob_lo, uintptr_t blob_hi) {
    w64_cpasync_l2_128b_loop<SB_S, kUnaligned>(s_w, base, r0, row_bytes, k_off, hw, hl, blob_lo, blob_hi);
}
__device__ __forceinline__ uint4 sm86_ldg_v4_ef(const void* ptr, uint64_t policy) { return ldg_v4_ef(ptr, policy); }
__device__ __forceinline__ uint4 sm86_ldg_v4_ef_coherent(const void* ptr, uint64_t policy) { return ldg_v4_ef_coherent(ptr, policy); }
__device__ __forceinline__ uint32_t sm86_ldg_u32_ef_coherent(const uint32_t* ptr, uint64_t policy) { return ldg_u32_ef_coherent(ptr, policy); }
__device__ __forceinline__ void sm86_stg_v4_cs(void* ptr, uint4 v) { stg_v4_cs(ptr, v); }
__device__ __forceinline__ void sm86_stg_u32_cs(uint32_t* ptr, uint32_t v) { stg_u32_cs(ptr, v); }

#endif  // __CUDACC__

}  // namespace strata::agx
