#pragma once
// include/strata/agx/sm86_pf_handoff_wc.hpp - Double-buffered pinned/WC Zero-D2D & Pipelined-DMA
// streaming prefill handoff channel for Ampere sm_86 (PCIe Gen4 x4 WDDM) and Ada sm_89
// (`STRATA_SM86_PF_HANDOFF_WC`, default 0: 0=off, 1=exact 0-ULP FP32, 2=pow2-FP16 2x wire cut).
//
// Architecture:
//   - Two double-buffered host-pinned payload slots (`slot 0` / `slot 1`) supporting either
//     Zero-D2D direct `STG.E.EF.128` -> mapped host -> coherent `LDG.E.NA.128` (0 MiB extra VRAM,
//     0 Copy-Engine contention) or Pipelined-DMA slice staging (16-32 MiB VRAM, peak PCIe DMA BW).
//   - Strictly SEPARATE non-WC coherent pinned control page (`Sm86PfHandoffCtrlPage`) holding
//     per-slice monotonic `slice_ready[2][16]` / `slice_free[2][16]` semaphores plus `abort_flag`
//     and `fault_flag` (zero plain `volatile`, clean stream teardown).
//   - Pure host-testable slice partitioning, slot ping-pong credit state machine, and mode resolver.

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/cuda_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::agx {

inline constexpr int      kSm86PfHandoffMaxSlots  = 2;
inline constexpr int      kSm86PfHandoffMaxSlices = 16;
inline constexpr int      kSm86PfHandoffDefSlices = 4;
inline constexpr uint64_t kSm86PfHandoffDefToNs   = 5000000000ull;  // 5000 ms Anti-Xid watchdog

/// Inter-stage streaming prefill handoff precision mode (`STRATA_SM86_PF_HANDOFF_WC`, default 0 = off).
enum class Sm86PfHandoffWcMode : int {
    kOff       = 0,  ///< Default: upstream-identical prefill handoff
    kExactFp32 = 1,  ///< Exact 0-ULP FP32 streaming handoff (bit-exact memcmp == 0)
    kPow2Fp16  = 2,  ///< Per-stream power-of-2 scaled FP16 (2x wire compression, bit-identical to CPU ref)
};

/// Empirical WDDM / PCIe transport selector for `Sm86PfHandoffWcChannel`.
enum class Sm86PfHandoffTransport : int {
    kZeroD2dKernel = 0,  ///< 0 MiB extra VRAM: direct STG.E.EF.128 + coherent LDG.E.NA.128 (0 CE contention)
    kPipelinedDma  = 1,  ///< Peak DMA BW: direct/small-slice cudaMemcpyAsync D2H + H2D (callers must check
                         ///< `fault_flag() == 0` before consuming `dst_fp32`, as DMA runs after sem_wait)
};

/// Resolve raw integer flag (`STRATA_SM86_PF_HANDOFF_WC`) into fail-closed enum mode.
/// Modes: 0=off, 1=FP32 Pipelined-DMA, 2=pow2-FP16 Pipelined-DMA,
///        3=FP32 Zero-D2D kernel, 4=pow2-FP16 Zero-D2D kernel.
inline constexpr Sm86PfHandoffWcMode sm86_pf_handoff_resolve_mode(int raw_mode) noexcept {
    if (raw_mode == 1 || raw_mode == 3) return Sm86PfHandoffWcMode::kExactFp32;
    if (raw_mode == 2 || raw_mode == 4) return Sm86PfHandoffWcMode::kPow2Fp16;
    return Sm86PfHandoffWcMode::kOff;
}

/// Resolve raw integer flag (`STRATA_SM86_PF_HANDOFF_WC`) into transport selector.
/// Modes 1|2 -> `kPipelinedDma`; modes 3|4 -> `kZeroD2dKernel`; else `kPipelinedDma`.
inline constexpr Sm86PfHandoffTransport sm86_pf_handoff_resolve_transport(int raw_mode) noexcept {
    if (raw_mode == 3 || raw_mode == 4) return Sm86PfHandoffTransport::kZeroD2dKernel;
    return Sm86PfHandoffTransport::kPipelinedDma;
}

/// Clamp requested slice count into `[1, kSm86PfHandoffMaxSlices]`.
inline constexpr int sm86_pf_handoff_clamp_slices(int n_slices) noexcept {
    if (n_slices <= 0) return kSm86PfHandoffDefSlices;
    if (n_slices > kSm86PfHandoffMaxSlices) return kSm86PfHandoffMaxSlices;
    return n_slices;
}

/// Pure host-testable balanced row partitioning across `n_slices` slices for arbitrary `T >= 0`
/// (including odd tails `T = 1, 17, 513, 4096` and `T < n_slices`, where trailing slices get 0 rows).
inline constexpr void sm86_pf_handoff_slice_bounds(
    int64_t T, int n_slices, int slice_idx, int64_t& row0_out, int64_t& n_rows_out) noexcept {
    row0_out = 0;
    n_rows_out = 0;
    if (T <= 0 || n_slices <= 0 || slice_idx < 0 || slice_idx >= n_slices) return;
    const int64_t base = T / static_cast<int64_t>(n_slices);
    const int64_t rem  = T % static_cast<int64_t>(n_slices);
    const int64_t idx  = static_cast<int64_t>(slice_idx);
    row0_out = idx * base + (idx < rem ? idx : rem);
    n_rows_out = base + (idx < rem ? 1ll : 0ll);
}

/// Bytes required per row in host payload buffer for `(mode, D)` (16-byte aligned).
inline constexpr size_t sm86_pf_handoff_row_bytes(Sm86PfHandoffWcMode mode, int64_t D) noexcept {
    if (D <= 0) return 0u;
    if (mode == Sm86PfHandoffWcMode::kPow2Fp16) {
        const auto lay = cuda::pf_handoff_layout_pow2_fp16(D);
        return static_cast<size_t>(lay.row_bytes);
    }
    const size_t raw = static_cast<size_t>(D) * sizeof(float);
    return (raw + 15u) & ~size_t(15u);
}

/// Separate NON-WriteCombined coherent pinned control page (never co-located in a WC allocation).
/// Accessed via lock-free atomic acquire/release builtins on host and PTX `ld.acquire.sys` / `st.release.sys` on GPU.
struct alignas(64) Sm86PfHandoffCtrlPage {
    alignas(64) uint32_t slice_ready[kSm86PfHandoffMaxSlots][kSm86PfHandoffMaxSlices] = {};
    alignas(64) uint32_t slice_free[kSm86PfHandoffMaxSlots][kSm86PfHandoffMaxSlices]  = {};
    alignas(64) uint32_t abort_flag = 0u;
    uint32_t             fault_flag = 0u;
    uint32_t             _pad[14]   = {};
};
static_assert(alignof(Sm86PfHandoffCtrlPage) == 64, "Sm86PfHandoffCtrlPage must be 64B aligned");
static_assert(sizeof(Sm86PfHandoffCtrlPage) <= 4096, "Sm86PfHandoffCtrlPage fits in one 4 KiB page");

/// Pure host-testable double-buffer ping-pong (`slot 0` / `slot 1`) & per-slice monotonic generation tracker.
/// Tracking per-slice `last_gen` guarantees varying chunk sizes (e.g. T=1 followed by T=4096 on the same
/// double-buffered slot) NEVER deadlock waiting on an unused trailing slice's `slice_free`.
struct Sm86PfHandoffSlotTracker {
    uint32_t next_gen  = 1u;
    int      next_slot = 0;
    uint32_t slice_last_gen[kSm86PfHandoffMaxSlots][kSm86PfHandoffMaxSlices]  = {};
    bool     slice_in_flight[kSm86PfHandoffMaxSlots][kSm86PfHandoffMaxSlices] = {};

    void reset() noexcept {
        next_gen = 1u;
        next_slot = 0;
        for (int s = 0; s < kSm86PfHandoffMaxSlots; ++s) {
            for (int p = 0; p < kSm86PfHandoffMaxSlices; ++p) {
                slice_last_gen[s][p] = 0u;
                slice_in_flight[s][p] = false;
            }
        }
    }

    struct Ticket {
        int      slot = 0;
        uint32_t gen  = 1u;
        uint32_t wait_free_gen[kSm86PfHandoffMaxSlices] = {};  ///< Per-slice prior gen to wait on (0 if idle)
    };

    /// Issue next ping-pong `(slot, gen)` ticket for `active_slices` (`1..kSm86PfHandoffMaxSlices`);
    /// wraps cleanly past `UINT32_MAX -> 1` (never 0).
    Ticket acquire_send(int active_slices = kSm86PfHandoffMaxSlices) noexcept {
        Ticket t{};
        t.slot = next_slot;
        const int n_act = std::clamp(active_slices, 0, kSm86PfHandoffMaxSlices);
        const uint32_t g = (next_gen == 0u) ? 1u : next_gen;
        next_gen = (g == 0xFFFFFFFFu) ? 1u : (g + 1u);
        t.gen = g;
        for (int p = 0; p < n_act; ++p) {
            t.wait_free_gen[p] = slice_in_flight[t.slot][p] ? slice_last_gen[t.slot][p] : 0u;
            slice_last_gen[t.slot][p] = g;
            slice_in_flight[t.slot][p] = true;
        }
        next_slot = (next_slot + 1) & 1;
        return t;
    }

    void mark_consumed(int slot, uint32_t gen, int active_slices = kSm86PfHandoffMaxSlices) noexcept {
        if (slot < 0 || slot >= kSm86PfHandoffMaxSlots) return;
        const int n_act = std::clamp(active_slices, 0, kSm86PfHandoffMaxSlices);
        for (int p = 0; p < n_act; ++p) {
            if (slice_last_gen[slot][p] == gen) {
                slice_in_flight[slot][p] = false;
            }
        }
    }

    void mark_all_idle() noexcept {
        for (int s = 0; s < kSm86PfHandoffMaxSlots; ++s) {
            for (int p = 0; p < kSm86PfHandoffMaxSlices; ++p) {
                slice_in_flight[s][p] = false;
            }
        }
    }
};

/// Configuration for `Sm86PfHandoffWcChannel::init`.
struct Sm86PfHandoffConfig {
    Sm86PfHandoffWcMode    mode        = Sm86PfHandoffWcMode::kExactFp32;
    Sm86PfHandoffTransport transport   = Sm86PfHandoffTransport::kZeroD2dKernel;
    int64_t                max_rows    = 4096;
    int64_t                dim         = 8192;
    int                    n_slices    = kSm86PfHandoffDefSlices;
    bool                   use_wc_host = false;  ///< false=cached mapped (empirical WDDM DMA winner); true=WC mapped
    uint64_t               timeout_ns  = kSm86PfHandoffDefToNs;
    int                    prod_dev    = -1;     ///< -1 = current CUDA device
    int                    cons_dev    = -1;     ///< -1 = same as prod_dev
    void*                  ext_payload[kSm86PfHandoffMaxSlots] = {nullptr, nullptr}; ///< optional borrowed pinned slots
    size_t                 ext_payload_bytes = 0u; ///< capacity of each borrowed slot in bytes
};

/// Production-ready double-buffered ping-pong streaming prefill handoff channel.
/// Implemented in `engine/src/agx/cuda/sm86_pf_handoff_wc_agx.cu` (0 B ptxas reg-spills, Anti-Xid safe teardown).
class Sm86PfHandoffWcChannel {
public:
    Sm86PfHandoffWcChannel() noexcept = default;
    ~Sm86PfHandoffWcChannel() noexcept;

    Sm86PfHandoffWcChannel(const Sm86PfHandoffWcChannel&) = delete;
    Sm86PfHandoffWcChannel& operator=(const Sm86PfHandoffWcChannel&) = delete;

    bool init(const Sm86PfHandoffConfig& cfg) noexcept;
    void reset() noexcept;

    /// Arm Anti-Xid host abort flag (lock-free release store + seq_cst fence) to immediately
    /// release any waiting GPU semaphore kernel cleanly without resetting the GPU context.
    void signal_abort() noexcept;

    /// Read device watchdog fault flag (`0` = healthy, non-zero = timeout fault occurred).
    uint32_t fault_flag() const noexcept;

    /// Clear abort and fault flags and zero device CTA arrival counters
    /// (only call when both producer and consumer streams are idle).
    void clear_abort_and_fault() noexcept;

    /// Destroy all pinned/device resources cleanly (arms abort_flag and synchronizes channel
    /// producer/consumer completion events BEFORE freeing host/device memory; clean stream teardown).
    void destroy() noexcept;

    /// Producer side: enqueue a chunk of `T` rows (`[T, D]` FP32 in `src_fp32`) into the next ping-pong slot.
    /// Switches active CUDA device to `prod_dev_` via RAII scope guard and records `prod_done_ev_`.
    /// Outputs the issued `(slot_out, gen_out)` ticket to pass to `enqueue_recv`.
    /// On a `false` return from a mid-loop send error (`p > 0`), `signal_abort()` is armed and callers
    /// must synchronize both producer and consumer streams and call `reset()` before reusing the channel.
    bool enqueue_send(const float* src_fp32, int64_t T, void* prod_stream,
                      int& slot_out, uint32_t& gen_out) noexcept;

    /// Consumer side: wait per-slice on `(slot, gen)`, read/unpack into `dst_fp32` (`[T, D]` FP32),
    /// and publish per-slice reverse `slice_free` credit when `signal_free == true`.
    /// Switches active CUDA device to `cons_dev_` via RAII scope guard and records `cons_done_ev_`.
    /// Contract:
    ///   - Under `kPipelinedDma`, `cudaMemcpyAsync` executes after `sem_wait`, so callers must verify
    ///     `fault_flag() == 0` after synchronization before consuming `dst_fp32`.
    ///   - Passing `signal_free == false` leaves `slice_in_flight` armed on `slot`, requiring `reset()`
    ///     before reusing `slot`.
    bool enqueue_recv(float* dst_fp32, int64_t T, int slot, uint32_t gen,
                      void* cons_stream, bool signal_free = true) noexcept;

    /// Consumer sub-chunk receive: receives rows `[c0, c0 + T_sub)` out of a `T_total`-row chunk
    /// stored in `(slot, gen)` into `dst_fp32` (`[T_sub, D]` FP32).
    /// - Fast path delegates to `enqueue_recv(dst_fp32, T_total, slot, gen, cons_stream, true)` when
    ///   `c0 == 0 && T_sub == T_total && is_last_slice`.
    /// - Sub-chunked path waits on and copies/unpacks ONLY overlapping slice sub-ranges into
    ///   `dst_fp32`, and ONLY when `is_last_slice == true` waits on any unread slices of `T_total`
    ///   and publishes reverse `slice_free` for ALL active slices of `T_total` (zero slot-reuse deadlock).
    bool enqueue_recv_slice(float* dst_fp32, int64_t c0, int64_t T_sub, int64_t T_total,
                            int slot, uint32_t gen, void* cons_stream,
                            bool is_last_slice) noexcept;

    bool initialized() const noexcept { return initialized_; }
    const Sm86PfHandoffConfig& config() const noexcept { return cfg_; }
    size_t slot_bytes() const noexcept { return slot_bytes_; }
    Sm86PfHandoffCtrlPage* host_ctrl() const noexcept { return h_ctrl_; }
    uint32_t* dev_slice_ready_ptr(int slot, int slice, bool for_consumer = false) const noexcept;
    uint32_t* dev_slice_free_ptr(int slot, int slice, bool for_consumer = false) const noexcept;
    uint32_t* dev_abort_ptr(bool for_consumer = false) const noexcept;
    uint32_t* dev_fault_ptr(bool for_consumer = false) const noexcept;

private:
    Sm86PfHandoffConfig      cfg_{};
    Sm86PfHandoffSlotTracker tracker_{};
    bool                     initialized_ = false;
    int                      prod_dev_    = -1;
    int                      cons_dev_    = -1;
    size_t                   slot_bytes_  = 0u;
    size_t                   slice_stage_bytes_ = 0u;

    void*                    h_payload_[kSm86PfHandoffMaxSlots]      = {nullptr, nullptr};
    bool                     owns_payload_ = true;
    void*                    d_payload_prod_[kSm86PfHandoffMaxSlots] = {nullptr, nullptr};
    void*                    d_payload_cons_[kSm86PfHandoffMaxSlots] = {nullptr, nullptr};
    Sm86PfHandoffCtrlPage*   h_ctrl_      = nullptr;
    Sm86PfHandoffCtrlPage*   d_ctrl_prod_ = nullptr;
    Sm86PfHandoffCtrlPage*   d_ctrl_cons_ = nullptr;

    void*                    prod_done_ev_  = nullptr;  // cudaEvent_t on prod_dev_
    void*                    cons_done_ev_  = nullptr;  // cudaEvent_t on cons_dev_
    bool                     prod_ev_armed_ = false;
    bool                     cons_ev_armed_ = false;

    uint32_t*                d_prod_ctrs_  = nullptr;   // [kSm86PfHandoffMaxSlots * kSm86PfHandoffMaxSlices]
    uint32_t*                d_cons_ctrs_  = nullptr;   // [kSm86PfHandoffMaxSlots * kSm86PfHandoffMaxSlices]
    uint8_t*                 d_prod_stage_ = nullptr;   // optional 2-slice staging buffer for kPipelinedDma pow2
    uint8_t*                 d_cons_stage_ = nullptr;   // optional 2-slice staging buffer for kPipelinedDma pow2
};

}  // namespace strata::agx
