#pragma once
// include/strata/agx/wddm_lockfree_handoff.hpp - Single-CTA lock-free WDDM decode handoff channel
// (`STRATA_SM86_WDDM_LOCKFREE_DEC=1`, default 0).
//
// Architecture:
//   - Fuses inter-stage decode `wait_handoff` + `unpack [R][bo][inj2]` into a single
//     `<<<1, 512>>>` CUDA-Graph-capturable kernel node: only `threadIdx.x == 0` polls the
//     separate non-WC coherent control flag via PTX `ld.acquire.sys.global.u32` with bounded
//     `%globaltimer` watchdog + `nanosleep` backoff (`64->256` ns), eliminating multi-CTA PCIe
//     polling storms and extra WDDM kernel-launch/sync round-trips, followed by 4x-unrolled ILP
//     coherent `LDG.E.NA.128` (`LDG.*CONSTANT == 0`) keeping 32 KiB in flight across 16 warps.
//   - Producer packs `[R][bo][inj2]` via coalesced 128-bit streaming writes (`STG.E.CS.128`) into
//     mapped pinned/WC payload slots and publishes monotonic generation via `fence.acq_rel.sys` +
//     local-VRAM `atom.acq_rel.gpu.global.add.u32` + `st.release.sys.global.u32`.
//   - Strictly separate 64B-aligned non-WC coherent control page (`WddmLockfreeCtrlPage`),
//     C++17-safe host atomics (GCC/Clang `__atomic_*` and MSVC `_Interlocked*` builtins),
//     and clean stream teardown (`ScopedCudaDevice` + `signal_abort()` + `cudaEventSynchronize`
//     before freeing memory, without any device-wide context reset).

#include "strata/agx/cuda_dispatch.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::agx {

inline constexpr int      kWddmLockfreeMaxSlots     = 2;
inline constexpr uint64_t kWddmLockfreeDefTimeoutNs = 5000000000ull;  // 5000 ms watchdog

/// C++17-safe lock-free host release store (GCC/Clang `__atomic_store_n`, MSVC `_InterlockedExchange`).
inline void wddm_lockfree_host_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#elif defined(_MSC_VER)
    _InterlockedExchange(reinterpret_cast<long*>(ptr), static_cast<long>(val));
#else
    std::atomic_thread_fence(std::memory_order_release);
    *ptr = val;
#endif
}

/// C++17-safe lock-free host acquire load (GCC/Clang `__atomic_load_n`, MSVC `_InterlockedOr`).
inline uint32_t wddm_lockfree_host_load_acquire_u32(const uint32_t* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    return static_cast<uint32_t>(
        _InterlockedOr(const_cast<long*>(reinterpret_cast<const long*>(ptr)), 0));
#else
    const uint32_t v = *ptr;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#endif
}

/// Separate NON-WriteCombined coherent pinned control page (NEVER co-located in a WC buffer).
/// Every cache-line-isolated field is accessed via lock-free acquire/release atomics on host
/// and PTX `ld.acquire.sys.global.u32` / `st.release.sys.global.u32` on GPU.
struct alignas(64) WddmLockfreeCtrlPage {
    alignas(64) uint32_t ready_gen[kWddmLockfreeMaxSlots] = {};
    alignas(64) uint32_t free_gen[kWddmLockfreeMaxSlots]  = {};
    alignas(64) uint32_t abort_flag                       = 0u;
    uint32_t             fault_flag                       = 0u;
    uint32_t             _pad[14]                         = {};
};
static_assert(alignof(WddmLockfreeCtrlPage) == 64, "WddmLockfreeCtrlPage must be 64B aligned");
static_assert(sizeof(WddmLockfreeCtrlPage) <= 4096, "WddmLockfreeCtrlPage fits in one 4 KiB page");

/// Pure host-testable wrap-safe generation predicate (`obs >= target` in monotonic 32-bit ring).
/// Supports both binary (`0 -> 1`, `target == 1`) and wrap-safe monotonic generations (`UINT32_MAX -> 1`):
///   - `target == 0`: always satisfied (no wait).
///   - `obs == 0` with `target > 0`: never satisfied (uninitialized/reset control flag).
///   - Otherwise: modular signed difference `int32_t(obs - target) >= 0`.
inline constexpr bool wddm_lockfree_gen_ge(uint32_t obs, uint32_t target) noexcept {
    if (target == 0u) return true;
    if (obs == 0u) return false;
    return static_cast<int32_t>(obs - target) >= 0;
}

/// Pure host-testable 2-slot ping-pong wrap-safe (`UINT32_MAX -> 1`, never 0) generation tracker.
struct WddmLockfreeSlotTracker {
    uint32_t next_gen                              = 1u;
    int      next_slot                             = 0;
    uint32_t slot_last_gen[kWddmLockfreeMaxSlots]  = {};
    bool     slot_in_flight[kWddmLockfreeMaxSlots] = {};

    struct Ticket {
        int      slot          = 0;
        uint32_t gen           = 1u;
        uint32_t wait_free_gen = 0u;  ///< Prior gen on `slot` to wait on `free_gen[slot]` (0 if idle)
    };

    void reset() noexcept {
        next_gen = 1u;
        next_slot = 0;
        for (int s = 0; s < kWddmLockfreeMaxSlots; ++s) {
            slot_last_gen[s] = 0u;
            slot_in_flight[s] = false;
        }
    }

    Ticket acquire_send() noexcept {
        Ticket t{};
        t.slot = next_slot;
        const uint32_t g = (next_gen == 0u) ? 1u : next_gen;
        next_gen = (g == 0xFFFFFFFFu) ? 1u : (g + 1u);
        t.gen = g;
        t.wait_free_gen = slot_in_flight[t.slot] ? slot_last_gen[t.slot] : 0u;
        slot_last_gen[t.slot] = g;
        slot_in_flight[t.slot] = true;
        next_slot = (next_slot + 1) & 1;
        return t;
    }

    void mark_consumed(int slot, uint32_t gen) noexcept {
        if (slot < 0 || slot >= kWddmLockfreeMaxSlots) return;
        if (slot_last_gen[slot] == gen) {
            slot_in_flight[slot] = false;
        }
    }

    void mark_all_idle() noexcept {
        for (int s = 0; s < kWddmLockfreeMaxSlots; ++s) {
            slot_in_flight[s] = false;
        }
    }
};

/// Configuration for `WddmLockfreeDecodeChannel::init`.
struct WddmLockfreeConfig {
    int      max_rows    = 32;
    int64_t  n_embd      = 2048;
    int64_t  hc          = 4;
    bool     use_wc_host = true;  ///< Payload only; control page is ALWAYS non-WC coherent
    uint64_t timeout_ns  = kWddmLockfreeDefTimeoutNs;
    int      prod_dev    = -1;    ///< -1 = current CUDA device
    int      cons_dev    = -1;    ///< -1 = same as prod_dev
};

/// Double-buffered ping-pong lock-free WDDM decode handoff channel (`[R][bo][inj2]` FP32, 0-ULP).
/// Implemented in `engine/src/agx/cuda/wddm_lockfree_handoff_agx.cu` (0 B ptxas reg-spills, CUDA-Graph safe).
class WddmLockfreeDecodeChannel {
public:
    WddmLockfreeDecodeChannel() noexcept = default;
    ~WddmLockfreeDecodeChannel() noexcept;

    WddmLockfreeDecodeChannel(const WddmLockfreeDecodeChannel&) = delete;
    WddmLockfreeDecodeChannel& operator=(const WddmLockfreeDecodeChannel&) = delete;

    bool init(const WddmLockfreeConfig& cfg) noexcept;
    void reset() noexcept;

    /// Arm host abort flag via lock-free release store + seq_cst fence so any waiting GPU kernel
    /// exits immediately without resetting the CUDA device context.
    void signal_abort() noexcept;

    /// Read device watchdog fault flag (`0` = healthy, non-zero = timeout occurred).
    uint32_t fault_flag() const noexcept;

    /// Clear abort and fault flags and zero device CTA arrival counters
    /// (call only when both producer and consumer streams are idle).
    void clear_abort_and_fault() noexcept;

    /// Destroy all pinned/device resources cleanly (arms abort_flag and synchronizes channel
    /// producer/consumer completion events BEFORE freeing host/device memory).
    void destroy() noexcept;

    /// Producer side: wait for reverse free credit on the selected ping-pong slot (if in flight),
    /// pack `[R][bo][inj2]` into mapped payload, and publish `ready_gen[slot] = gen_out`.
    bool enqueue_send(const float* R, const float* bo, const float* inj2,
                      int n_rows, void* prod_stream,
                      int& slot_out, uint32_t& gen_out,
                      const volatile uint32_t* drop = nullptr) noexcept;

    /// Consumer side: single-CTA `<<<1, 512>>>` wait on `ready_gen[slot] >= gen`, 4x-ILP coherent
    /// unpack into `[R][bo][inj2]`, and optional reverse `free_gen[slot] = gen` release.
    bool enqueue_recv(float* R, float* bo, float* inj2,
                      int n_rows, int slot, uint32_t gen,
                      void* cons_stream, bool signal_free = true) noexcept;

    bool initialized() const noexcept { return initialized_; }
    const WddmLockfreeConfig& config() const noexcept { return cfg_; }
    size_t slot_bytes() const noexcept { return slot_bytes_; }
    int64_t hb_floats() const noexcept { return hb_floats_; }
    WddmLockfreeCtrlPage* host_ctrl() const noexcept { return h_ctrl_; }
    void* dev_payload_ptr(int slot, bool for_consumer = false) const noexcept;
    uint32_t* dev_ready_ptr(int slot, bool for_consumer = false) const noexcept;
    uint32_t* dev_free_ptr(int slot, bool for_consumer = false) const noexcept;
    uint32_t* dev_abort_ptr(bool for_consumer = false) const noexcept;
    uint32_t* dev_fault_ptr(bool for_consumer = false) const noexcept;

private:
    WddmLockfreeConfig      cfg_{};
    WddmLockfreeSlotTracker tracker_{};
    bool                    initialized_ = false;
    int                     prod_dev_    = -1;
    int                     cons_dev_    = -1;
    int64_t                 hb_floats_   = 0;
    size_t                  slot_bytes_  = 0u;

    void*                   h_payload_[kWddmLockfreeMaxSlots]      = {nullptr, nullptr};
    void*                   d_payload_prod_[kWddmLockfreeMaxSlots] = {nullptr, nullptr};
    void*                   d_payload_cons_[kWddmLockfreeMaxSlots] = {nullptr, nullptr};
    WddmLockfreeCtrlPage*   h_ctrl_      = nullptr;
    WddmLockfreeCtrlPage*   d_ctrl_prod_ = nullptr;
    WddmLockfreeCtrlPage*   d_ctrl_cons_ = nullptr;

    void*                   prod_done_ev_  = nullptr;  // cudaEvent_t on prod_dev_
    void*                   cons_done_ev_  = nullptr;  // cudaEvent_t on cons_dev_
    bool                    prod_ev_armed_ = false;
    bool                    cons_ev_armed_ = false;

    uint32_t*               d_prod_ctrs_   = nullptr;  // [kWddmLockfreeMaxSlots]
};

}  // namespace strata::agx
