#pragma once
// include/strata/agx/bar1_p2p_sem.hpp - Native BAR1-P2P Direct-Store & Device-Memory Release/Acquire Semaphores.
//
// Provides:
//   1. Pure host-testable monotonic generation counter, reverse `in_buf_free` credit state machine,
//      fail-closed P2P direct-mode policy resolver, and Anti-Xid abort/fault control block layout.
//   2. sm_80+ PTX primitives (compiled when __CUDA_ARCH__ >= 800, 0 B ptxas reg-spills on sm_86 & sm_89):
//        - Posted 128-bit BAR1-P2P store (`st.global.cs.v4.u32` -> 512 B/warp max-payload PCIe MWr TLPs)
//        - Multi-CTA local-VRAM arrival + single system release publish (`st.release.sys.global.u32`,
//          zero remote BAR1 atomics, 1x STG.E.STRONG.SYS instead of 3x MEMBAR.SC.SYS)
//        - Consumer local-VRAM acquire poll (`ld.acquire.sys.global.u32`, zero PCIe read storms) with
//          4-part Anti-Xid safety: local-VRAM poll + host-mapped `abort_flag` polled every 128 spins +
//          bounded `%globaltimer` watchdog with exponential `__nanosleep` (64->256->1024->4096 ns) +
//          monotonic generation counter and reverse `in_buf_free` credit signaling.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

inline constexpr int64_t  kBar1P2pDefaultTimeoutMs = 5000;
inline constexpr int64_t  kBar1P2pMinTimeoutMs     = 10;
inline constexpr int64_t  kBar1P2pMaxTimeoutMs     = 60000;
inline constexpr uint32_t kBar1P2pAbortPollStride  = 128u;
inline constexpr uint64_t kBar1P2pTightSpinNs      = 2000ull;  // ~2 us tight poll before nanosleep backoff

/// Prefill BAR1-P2P direct-store mode (`STRATA_PF_P2P_DIRECT`, default 0 = upstream-identical).
enum class Bar1P2pDirectMode : int {
    kOff             = 0,  ///< Default: existing cudaMemcpyPeerAsync / host-bounce path
    kAsyncSideStream = 1,  ///< Dedicated non-blocking p2p_stream overlap (0 MiB extra VRAM vs BF16 handoff)
    kZeroCopyDirect  = 2,  ///< Direct FP32->BF16 128-bit BAR1 pack-push (reclaims -64 MiB d_bf16_out VRAM)
};

/// Mapped host-pinned control block (`cudaHostAllocMapped | cudaHostAllocPortable`) for Anti-Xid abort & timeout fault.
struct alignas(64) Bar1P2pHostCtrl {
    volatile uint32_t abort_flag = 0u;  ///< Host writes 1 + seq_cst fence before teardown sync
    volatile uint32_t fault_flag = 0u;  ///< Device writes 1 via st.release.sys on watchdog timeout
    uint32_t          _pad[14] = {};
};
static_assert(sizeof(Bar1P2pHostCtrl) == 64 && alignof(Bar1P2pHostCtrl) == 64,
              "Bar1P2pHostCtrl must be one cache line (64 B)");

inline constexpr int64_t bar1_p2p_clamp_timeout_ms(int64_t ms) noexcept {
    if (ms <= 0) return kBar1P2pDefaultTimeoutMs;
    if (ms < kBar1P2pMinTimeoutMs) return kBar1P2pMinTimeoutMs;
    if (ms > kBar1P2pMaxTimeoutMs) return kBar1P2pMaxTimeoutMs;
    return ms;
}

inline constexpr uint64_t bar1_p2p_timeout_ms_to_ns(int64_t ms) noexcept {
    return static_cast<uint64_t>(bar1_p2p_clamp_timeout_ms(ms)) * 1000000ull;
}

/// Fail-closed BAR1-P2P direct-mode resolver (pure host-testable policy).
inline constexpr Bar1P2pDirectMode bar1_p2p_resolve_direct_mode(
    int requested_mode, bool p2p_hop_enabled, bool peer_no_p2p,
    bool strict_iommu, int src_dev, int dst_dev) noexcept {
    if (requested_mode <= 0 || !p2p_hop_enabled || peer_no_p2p || strict_iommu) {
        return Bar1P2pDirectMode::kOff;
    }
    if (src_dev < 0 || dst_dev < 0 || src_dev == dst_dev) {
        return Bar1P2pDirectMode::kOff;
    }
    if (requested_mode == 2) return Bar1P2pDirectMode::kZeroCopyDirect;
    return Bar1P2pDirectMode::kAsyncSideStream;
}

/// Modular signed comparison for monotonic 32-bit generation counters (`observed >= target`).
inline constexpr bool bar1_p2p_gen_reached(uint32_t observed, uint32_t target) noexcept {
    return static_cast<int32_t>(observed - target) >= 0;
}

/// Pure host-testable producer/consumer monotonic generation & reverse `in_buf_free` credit state machine.
struct Bar1P2pChannelState {
    uint32_t next_ready_gen = 1u;      ///< Next generation to publish to consumer's `d_p2p_ready_sem`
    uint32_t last_sent_gen  = 0u;      ///< Most recent generation published (0 = none sent since reset)
    uint32_t last_freed_gen = 0u;      ///< Most recent generation acknowledged via `d_p2p_free_sem`
    bool     in_buf_busy    = false;   ///< True while consumer may still be reading `d_bf16_in`

    void reset() noexcept {
        next_ready_gen = 1u;
        last_sent_gen  = 0u;
        last_freed_gen = 0u;
        in_buf_busy    = false;
    }

    /// Acquire the next send ticket:
    ///   - `wait_free_gen_out`: producer waits on its OWN local `d_p2p_free_sem >= wait_free_gen_out`
    ///     when non-zero (0 on first chunk after init/reset -> immediate pass).
    ///   - returns monotonic `publish_gen` (never 0, wraps cleanly past UINT32_MAX -> 1).
    uint32_t begin_send(uint32_t& wait_free_gen_out) noexcept {
        wait_free_gen_out = in_buf_busy ? last_sent_gen : 0u;
        const uint32_t gen = (next_ready_gen == 0u) ? 1u : next_ready_gen;
        next_ready_gen = (gen == 0xFFFFFFFFu) ? 1u : (gen + 1u);
        last_sent_gen = gen;
        in_buf_busy = true;
        return gen;
    }

    /// Record completion of consumer unpack & reverse credit signal for `gen` (used in host tests/drain).
    void note_consumed(uint32_t gen) noexcept {
        last_freed_gen = gen;
        if (gen == last_sent_gen) {
            in_buf_busy = false;
        }
    }

    /// Called after host synchronizes both producer & consumer (e.g. buffer resize or pipeline drain).
    void mark_idle_after_sync() noexcept {
        last_freed_gen = last_sent_gen;
        in_buf_busy = false;
    }
};

#if defined(__CUDACC__)
namespace cuda {

/// Posted 128-bit BAR1-P2P store (`st.global.cs.v4.u32` -> 512 B/warp contiguous PCIe MWr burst).
__device__ __forceinline__ void bar1_st_global_cs_v4_u32(void* dst_16b, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst_16b), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(dst_16b) = v;
#endif
}

/// Single system-scope release store (`STG.E.STRONG.SYS` on sm_80+; replaces 3x MEMBAR.SC.SYS).
__device__ __forceinline__ void bar1_st_release_sys_u32(uint32_t* peer_flag_ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(peer_flag_ptr), "r"(val)
                 : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(peer_flag_ptr) = val;
#endif
}

/// Relaxed system-scope store (zero MEMBAR; used for fault/status flags with no payload ordering dependency).
__device__ __forceinline__ void bar1_st_relaxed_sys_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(ptr), "r"(val)
                 : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

/// System-scope acquire load from consumer's OWN local VRAM (zero PCIe read traffic while spinning).
__device__ __forceinline__ uint32_t bar1_ld_acquire_sys_u32(const uint32_t* local_flag_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(local_flag_ptr)
                 : "memory");
    return v;
#else
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(local_flag_ptr);
    __threadfence_system();
    return v;
#endif
}

/// Relaxed system-scope load for low-overhead spin polling (avoids per-spin CCTL.IVALL / system fence).
/// Pair with ONE `bar1_fence_acq_rel_sys()` / `bar1_ld_acquire_sys_u32()` ONLY after the target is reached.
__device__ __forceinline__ uint32_t bar1_ld_relaxed_sys_u32(const uint32_t* local_flag_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(local_flag_ptr));
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(local_flag_ptr);
#endif
}

/// Single system-scope acquire-release memory fence (emitted ONCE after relaxed spin exit).
__device__ __forceinline__ void bar1_fence_acq_rel_sys() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

/// Device-resident monotonic epoch bump for CUDA-Graph-safe replay (NEVER freeze host scalar `gen`!).
/// Advances `*d_epoch` in-place (skipping 0 on 32-bit wrap) and returns the new monotonic generation.
__device__ __forceinline__ uint32_t bar1_device_epoch_next_u32(uint32_t* d_epoch) {
    uint32_t cur = *d_epoch;
    uint32_t nxt = cur + 1u;
    if (nxt == 0u) nxt = 1u;
    *d_epoch = nxt;
    return nxt;
}

/// Device `%globaltimer` (nanosecond resolution on Ampere/Ada).
__device__ __forceinline__ uint64_t bar1_globaltimer_ns() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t t = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ull;
#endif
}

/// PTX `nanosleep.u32` exponential backoff primitive (sm_70+).
__device__ __forceinline__ void bar1_nanosleep(uint32_t ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void) ns;
#endif
}

/// Multi-CTA local-VRAM arrival + single system release publish (ZERO remote BAR1 atomics).
///   - Single-CTA (`gridDim.x == 1`): zero atomics; orders all writing threads via `fence.acq_rel.sys`
///     before `__syncthreads()` and thread 0's 1x `st.release.sys.global.u32`.
///   - Multi-CTA (`gridDim.x > 1`): each CTA orders its BAR1 posted stores at system scope (`fence.acq_rel.sys`),
///     increments producer's LOCAL VRAM arrival counter (`atom.acq_rel.gpu.global.add.u32`), and only the final
///     arriving CTA resets `local_counter = 0` and publishes `gen` via 1x `st.release.sys.global.u32`.
__device__ __forceinline__ void bar1_multi_cta_publish_gen_abort_safe(
    uint32_t* local_counter,
    uint32_t* peer_flag_ptr,
    uint32_t gen,
    const uint32_t* d_abort_or_drop,
    uint32_t s_aborted) {
    constexpr uint32_t kAbortPoisonBit = 0x80000000u;
    if (gridDim.x == 1u) {
        if (s_aborted == 0u) {
            bar1_fence_acq_rel_sys();
        }
        __syncthreads();
        if (threadIdx.x == 0u && s_aborted == 0u) {
            if (d_abort_or_drop == nullptr || bar1_ld_acquire_sys_u32(d_abort_or_drop) == 0u) {
                bar1_st_release_sys_u32(peer_flag_ptr, gen);
            }
        }
        return;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (s_aborted == 0u) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (s_aborted != 0u) {
            atomicOr(local_counter, kAbortPoisonBit);
        }
        uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(local_counter)
                     : "memory");
        const uint32_t arrived = (prev & 0x7fffffffu);
        if (arrived == gridDim.x - 1u) {
            atomicExch(local_counter, 0u);
            if (s_aborted == 0u && (prev & kAbortPoisonBit) == 0u &&
                (d_abort_or_drop == nullptr || bar1_ld_acquire_sys_u32(d_abort_or_drop) == 0u)) {
                bar1_st_release_sys_u32(peer_flag_ptr, gen);
            }
        }
    }
#else
    if (s_aborted == 0u) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (s_aborted != 0u) {
            atomicOr(local_counter, kAbortPoisonBit);
        }
        const uint32_t prev = atomicAdd(local_counter, 1u);
        const uint32_t arrived = (prev & 0x7fffffffu);
        if (arrived == gridDim.x - 1u) {
            __threadfence_system();
            atomicExch(local_counter, 0u);
            if (s_aborted == 0u && (prev & kAbortPoisonBit) == 0u &&
                (d_abort_or_drop == nullptr || bar1_ld_acquire_sys_u32(d_abort_or_drop) == 0u)) {
                bar1_st_release_sys_u32(peer_flag_ptr, gen);
            }
        }
    }
#endif
}

__device__ __forceinline__ void bar1_multi_cta_publish_gen(
    uint32_t* local_counter,
    uint32_t* peer_flag_ptr,
    uint32_t gen,
    const uint32_t* d_abort_or_drop = nullptr) {
    bar1_multi_cta_publish_gen_abort_safe(local_counter, peer_flag_ptr, gen, d_abort_or_drop, 0u);
}

/// 4-Part Anti-Xid Local-VRAM Relaxed-Poll-Single-Acquire Wait:
///   1. Polls receiver's OWN local VRAM `local_flag_ptr` via `ld.relaxed.sys.global.u32` (0 PCIe traffic,
///      zero per-spin system fence / CCTL.IVALL overhead), emitting ONE `fence.acq_rel.sys` ONLY on wake.
///   2. Polls host-mapped `d_abort` ONLY every 128 tight-spin iterations (zero hot-path PCIe tax).
///   3. Tight-polls first ~2 us, then exponential `__nanosleep` (64 -> 256 -> 1024 -> 4096 ns),
///      breaking cleanly and setting `*d_fault = 1` if `%globaltimer` exceeds `timeout_ns`.
///   4. Monotonic modular generation check `int32(observed - target_gen) >= 0`.
__device__ __forceinline__ bool bar1_sem_wait_local_u32(
    const uint32_t* local_flag_ptr,
    uint32_t target_gen,
    const uint32_t* d_abort,
    uint32_t* d_fault,
    uint64_t timeout_ns) {
    uint32_t v = bar1_ld_relaxed_sys_u32(local_flag_ptr);
    if (static_cast<int32_t>(v - target_gen) >= 0) {
        bar1_fence_acq_rel_sys();
        return true;
    }

    const uint64_t t0 = bar1_globaltimer_ns();
    uint32_t iter = 0u;
    uint32_t sleep_ns = 64u;
    bool sleeping = false;

    for (;;) {
        v = bar1_ld_relaxed_sys_u32(local_flag_ptr);
        if (static_cast<int32_t>(v - target_gen) >= 0) {
            bar1_fence_acq_rel_sys();
            return true;
        }

        ++iter;
        if (sleeping || (iter & (kBar1P2pAbortPollStride - 1u)) == 0u) {
            if (d_abort != nullptr && bar1_ld_relaxed_sys_u32(d_abort) != 0u) {
                bar1_fence_acq_rel_sys();
                return false;
            }
            const uint64_t now = bar1_globaltimer_ns();
            if (timeout_ns > 0ull && (now - t0) > timeout_ns) {
                if (d_fault != nullptr) {
                    bar1_st_release_sys_u32(d_fault, 1u);
                }
                return false;
            }
            if (sleeping || (now - t0) >= kBar1P2pTightSpinNs) {
                sleeping = true;
                bar1_nanosleep(sleep_ns);
                if (sleep_ns < 4096u) {
                    sleep_ns <<= 2;  // 64 -> 256 -> 1024 -> 4096 ns
                }
            }
        }
    }
}

}  // namespace cuda
#endif  // __CUDACC__

}  // namespace strata::agx
