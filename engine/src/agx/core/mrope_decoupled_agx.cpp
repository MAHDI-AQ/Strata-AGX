// src/agx/core/mrope_decoupled_agx.cpp - Decoupled Prefill/Decode M-RoPE runtime state & mapped slot deltas.
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/env.hpp"

#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
#include "strata/core/on_device.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::agx {
namespace {

struct MropeDecoupledState {
    static constexpr size_t kMtpTableCap = 128u;
    static constexpr size_t kSlabBytes =
        static_cast<size_t>(kMropeMaxSlots + 1) * static_cast<size_t>(kMropeSlotStride) * sizeof(int32_t);

    std::array<std::atomic<const int32_t*>, kMropeMaxDevices> pf_tables{};
    std::atomic<int> pf_active_count{0};
    std::atomic<bool> force_global_table{false};
    std::array<std::atomic<int32_t>, kMropeMaxSlots> slot_deltas{};
    std::atomic<int32_t> solo_delta{0};
    // Lock-free pure-text fast-path masks: 0 mutex locks and 0 H2D copies when no vision slot is active!
    std::atomic<uint64_t> active_vision_bits{0};
    std::atomic<bool>     solo_vision_active{false};
    std::atomic<uint64_t> slot_reg_bits{0};

    struct Boundary3D {
        int32_t cell = -1;
        int32_t t = 0;
        int32_t h = 0;
        int32_t w = 0;
    };
    std::array<Boundary3D, kMropeMaxSlots + 1> boundaries{};  // [0..63]=slot, [64]=solo

    // Lock-free fixed MTP pointer -> slot table (written under `mu` only at init/teardown; read lock-free!).
    struct MtpSlotEntry {
        std::atomic<const void*> ptr{nullptr};
        std::atomic<int32_t>     slot{-2};
    };
    std::array<MtpSlotEntry, kMtpTableCap> mtp_table{};
    std::atomic<size_t> mtp_table_len{0};

    std::mutex mu;
    std::unordered_map<const float*, std::pair<int, int>> pooled_to_slot_dev;
    std::atomic<int> pooled_reg_count{0};

#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    // Per-device LOCAL GPU VRAM slot-record slabs (`2,080 B`/GPU = 65 * 32 B) + pinned host mirror.
    // Eliminates uncached PCIe `cudaHostAllocMapped` reads during decode (100% L2-resident ~20 ns!).
    // Intentionally leak-safe on process exit (Anti-Xid static-dtor invariant).
    int32_t* h_slot_deltas = nullptr;
    std::array<std::atomic<int32_t*>, kMropeMaxDevices> d_dev_slot_deltas{};
    std::array<cudaStream_t, kMropeMaxDevices> upload_streams{};
#endif

    MropeDecoupledState() noexcept {
        for (auto& p : pf_tables) p.store(nullptr, std::memory_order_relaxed);
        for (auto& d : slot_deltas) d.store(0, std::memory_order_relaxed);
        for (auto& b : boundaries) b = Boundary3D{};
        for (auto& m : mtp_table) {
            m.ptr.store(nullptr, std::memory_order_relaxed);
            m.slot.store(-2, std::memory_order_relaxed);
        }
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
        for (auto& p : d_dev_slot_deltas) p.store(nullptr, std::memory_order_relaxed);
        upload_streams.fill(nullptr);
#endif
    }

    ~MropeDecoupledState() noexcept = default;
};

MropeDecoupledState& state() noexcept {
    static MropeDecoupledState g{};
    return g;
}

thread_local int t_decode_mrope_suppress = 0;

inline void update_vision_active_flag_locked(MropeDecoupledState& st, int idx, int32_t delta,
                                             const MropeDecoupledState::Boundary3D& b) noexcept {
    const bool active = (delta != 0) || (b.cell >= 0);
    if (idx == kMropeMaxSlots) {
        st.solo_vision_active.store(active, std::memory_order_release);
    } else if (idx >= 0 && idx < kMropeMaxSlots) {
        const uint64_t bit = uint64_t{1} << static_cast<unsigned>(idx);
        uint64_t cur = st.active_vision_bits.load(std::memory_order_relaxed);
        const uint64_t next = active ? (cur | bit) : (cur & ~bit);
        st.active_vision_bits.store(next, std::memory_order_release);
    }
}

#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
inline void fill_host_record(int32_t* h_base, int idx, int32_t delta,
                             const MropeDecoupledState::Boundary3D& b) noexcept {
    if (h_base == nullptr || idx < 0 || idx > kMropeMaxSlots) return;
    int32_t* rec = h_base + static_cast<size_t>(idx) * static_cast<size_t>(kMropeSlotStride);
    rec[0] = delta;
    rec[1] = b.cell;
    rec[2] = b.t;
    rec[3] = b.h;
    rec[4] = b.w;
    rec[5] = 0;
    rec[6] = 0;
    rec[7] = 0;
}

inline bool host_record_equals(const int32_t* h_base, int idx, int32_t delta,
                               const MropeDecoupledState::Boundary3D& b) noexcept {
    if (h_base == nullptr || idx < 0 || idx > kMropeMaxSlots) return false;
    const int32_t* rec = h_base + static_cast<size_t>(idx) * static_cast<size_t>(kMropeSlotStride);
    return rec[0] == delta && rec[1] == b.cell && rec[2] == b.t && rec[3] == b.h && rec[4] == b.w;
}

bool ensure_host_mirror_locked(MropeDecoupledState& st) noexcept {
    if (st.h_slot_deltas != nullptr) return true;
    void* hptr = nullptr;
    if (cudaMallocHost(&hptr, MropeDecoupledState::kSlabBytes) != cudaSuccess || hptr == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    std::memset(hptr, 0, MropeDecoupledState::kSlabBytes);
    auto* hp = static_cast<int32_t*>(hptr);
    for (int s = 0; s < kMropeMaxSlots; ++s) {
        fill_host_record(hp, s, st.slot_deltas[static_cast<size_t>(s)].load(std::memory_order_relaxed),
                         st.boundaries[static_cast<size_t>(s)]);
    }
    fill_host_record(hp, kMropeMaxSlots, st.solo_delta.load(std::memory_order_relaxed),
                     st.boundaries[static_cast<size_t>(kMropeMaxSlots)]);
    st.h_slot_deltas = hp;
    return true;
}

cudaStream_t ensure_upload_stream_locked(MropeDecoupledState& st, int dev) noexcept {
    if (dev < 0 || dev >= kMropeMaxDevices) return nullptr;
    if (st.upload_streams[static_cast<size_t>(dev)] != nullptr) {
        return st.upload_streams[static_cast<size_t>(dev)];
    }
    const strata::core::OnDevice on(dev);
    cudaStream_t ustream = nullptr;
    if (cudaStreamCreateWithFlags(&ustream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    st.upload_streams[static_cast<size_t>(dev)] = ustream;
    return ustream;
}

int32_t* ensure_dev_deltas_locked(MropeDecoupledState& st, int dev) noexcept {
    if (dev < 0 || dev >= kMropeMaxDevices) return nullptr;
    if (int32_t* existing = st.d_dev_slot_deltas[static_cast<size_t>(dev)].load(std::memory_order_acquire)) {
        return existing;
    }
    if (!ensure_host_mirror_locked(st)) return nullptr;
    cudaStream_t ustream = ensure_upload_stream_locked(st, dev);
    if (ustream == nullptr) return nullptr;
    const strata::core::OnDevice on(dev);
    void* dptr = nullptr;
    if (cudaMalloc(&dptr, MropeDecoupledState::kSlabBytes) != cudaSuccess || dptr == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    // Sync on dedicated non-blocking upload stream so initial `{0, -1, ...}` table is globally
    // visible to every `cudaStreamNonBlocking` decode stream before first capture/launch!
    if (cudaMemcpyAsync(dptr, st.h_slot_deltas, MropeDecoupledState::kSlabBytes,
                        cudaMemcpyHostToDevice, ustream) != cudaSuccess ||
        cudaStreamSynchronize(ustream) != cudaSuccess) {
        (void) cudaFree(dptr);
        (void) cudaGetLastError();
        return nullptr;
    }
    auto* typed = static_cast<int32_t*>(dptr);
    st.d_dev_slot_deltas[static_cast<size_t>(dev)].store(typed, std::memory_order_release);
    return typed;
}

void publish_record_to_devices_locked(MropeDecoupledState& st, int idx, int32_t delta,
                                      const MropeDecoupledState::Boundary3D& b) noexcept {
    if (idx < 0 || idx > kMropeMaxSlots) return;
    if (st.h_slot_deltas == nullptr) return;
    if (host_record_equals(st.h_slot_deltas, idx, delta, b)) return;  // dirty-skip no-op!
    fill_host_record(st.h_slot_deltas, idx, delta, b);
    const size_t elem_off = static_cast<size_t>(idx) * static_cast<size_t>(kMropeSlotStride);
    constexpr size_t kRecBytes = static_cast<size_t>(kMropeSlotStride) * sizeof(int32_t);
    for (int d = 0; d < kMropeMaxDevices; ++d) {
        int32_t* dptr = st.d_dev_slot_deltas[static_cast<size_t>(d)].load(std::memory_order_acquire);
        if (dptr == nullptr) continue;
        cudaStream_t ustream = ensure_upload_stream_locked(st, d);
        if (ustream == nullptr) continue;
        const strata::core::OnDevice on(d);
        if (cudaMemcpyAsync(dptr + elem_off, st.h_slot_deltas + elem_off, kRecBytes,
                            cudaMemcpyHostToDevice, ustream) != cudaSuccess ||
            cudaStreamSynchronize(ustream) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
}
#endif

}  // namespace

void mrope_decoupled_register_pf_table_agx(int dev, const int32_t* d_mrope_pf) noexcept {
    if (dev < 0 || dev >= kMropeMaxDevices) return;
    auto& st = state();
    st.pf_tables[static_cast<size_t>(dev)].store(d_mrope_pf, std::memory_order_release);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    if (env().mrope_decoupled_prefill) {
        std::lock_guard<std::mutex> lk(st.mu);
        (void) ensure_dev_deltas_locked(st, dev);
        static std::atomic<bool> s_logged_mrope{false};
        if (!s_logged_mrope.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] mrope_decoupled: active (dev=%d)\n", dev);
        }
    }
#endif
}

int32_t* mrope_decoupled_pf_table_for_dev_agx(int dev) noexcept {
    if (dev < 0 || dev >= kMropeMaxDevices) return nullptr;
    return const_cast<int32_t*>(state().pf_tables[static_cast<size_t>(dev)].load(std::memory_order_acquire));
}

bool mrope_decoupled_upload_pf_on_stream_agx(int dev,
                                             const int32_t* mrope_host,
                                             int64_t upload_cells,
                                             void* stream) noexcept {
    if (mrope_host == nullptr || upload_cells <= 0) return false;
#ifdef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    (void) stream;
    const int eff_dev = (dev < 0) ? 0 : dev;
    int32_t* d_pf = mrope_decoupled_pf_table_for_dev_agx(eff_dev);
    if (d_pf == nullptr) return false;
    std::memcpy(d_pf, mrope_host, static_cast<size_t>(upload_cells) * 3u * sizeof(int32_t));
    return true;
#else
    int eff_dev = dev;
    if (eff_dev < 0) {
        if (cudaGetDevice(&eff_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    int32_t* d_pf = mrope_decoupled_pf_table_for_dev_agx(eff_dev);
    if (d_pf == nullptr) return false;
    const size_t bytes = static_cast<size_t>(upload_cells) * 3u * sizeof(int32_t);
    if (cudaMemcpyAsync(d_pf, mrope_host, bytes, cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#endif
}

const int32_t* mrope_decoupled_active_table_agx(int dev, const int32_t* global_raw) noexcept {
    if (!env().mrope_decoupled_prefill) return global_raw;
    auto& st = state();
    if (st.force_global_table.load(std::memory_order_acquire)) {
        if (dev >= 0 && dev < kMropeMaxDevices) {
            const int32_t* pf = st.pf_tables[static_cast<size_t>(dev)].load(std::memory_order_acquire);
            if (pf != nullptr) return pf;
        }
        return global_raw;
    }
    if (t_decode_mrope_suppress > 0) return nullptr;
    if (st.pf_active_count.load(std::memory_order_acquire) <= 0) return nullptr;
    if (dev < 0 || dev >= kMropeMaxDevices) return nullptr;
    return st.pf_tables[static_cast<size_t>(dev)].load(std::memory_order_acquire);
}

bool mrope_decoupled_pf_is_active_agx() noexcept {
    if (!env().mrope_decoupled_prefill) return false;
    if (t_decode_mrope_suppress > 0) return false;
    auto& st = state();
    if (st.force_global_table.load(std::memory_order_acquire)) return false;
    return st.pf_active_count.load(std::memory_order_acquire) > 0;
}

void mrope_decoupled_set_force_global_agx(bool force) noexcept {
    state().force_global_table.store(force, std::memory_order_release);
}

bool mrope_decoupled_force_global_agx() noexcept {
    return state().force_global_table.load(std::memory_order_acquire);
}

ScopedPrefillMropeActive::ScopedPrefillMropeActive(bool enable) noexcept {
    if (enable && env().mrope_decoupled_prefill) {
        state().pf_active_count.fetch_add(1, std::memory_order_acq_rel);
        active = true;
    }
}

ScopedPrefillMropeActive::~ScopedPrefillMropeActive() noexcept {
    if (active) {
        state().pf_active_count.fetch_sub(1, std::memory_order_acq_rel);
    }
}

ScopedDecodeMropeNull::ScopedDecodeMropeNull() noexcept {
    if (env().mrope_decoupled_prefill) {
        ++t_decode_mrope_suppress;
        active = true;
    }
}

ScopedDecodeMropeNull::~ScopedDecodeMropeNull() noexcept {
    if (active) {
        --t_decode_mrope_suppress;
    }
}

bool mrope_decoupled_compute_delta_agx(const std::vector<int64_t>& ids,
                                       int64_t image_pad_id,
                                       const std::vector<int32_t>& mrope_host,
                                       int64_t n,
                                       int64_t idx_block,
                                       int32_t& out_delta) noexcept {
    out_delta = 0;
    if (n <= 0 || static_cast<size_t>(n) > ids.size()) return false;
    const int64_t cells = static_cast<int64_t>(mrope_host.size() / 3u);
    if (n > cells) return false;
    const int64_t blk = std::max<int64_t>(1, idx_block);

    int64_t last_img = -1;
    for (int64_t i = n - 1; i >= 0; --i) {
        if (ids[static_cast<size_t>(i)] == image_pad_id) {
            last_img = i;
            break;
        }
    }
    if (last_img < 0) {
        out_delta = 0;
        return true;
    }
    // Fail closed if the prompt ends on an image token or if the first QSA block completed by
    // Verifier (at pos = n - 1, starting at `((n - 1) / idx_block) * idx_block`) lands inside
    // `<|image_pad|>` (where t != h != w). Also prevents `blk_off == mrope_host.size()` when `n == cells`.
    if (last_img == n - 1) return false;
    const int64_t trailing_blk_start = ((n - 1) / blk) * blk;
    if (trailing_blk_start <= last_img) return false;

    const size_t last_off = static_cast<size_t>(n - 1) * 3u;
    const int32_t lt = mrope_host[last_off];
    const int32_t lh = mrope_host[last_off + 1u];
    const int32_t lw = mrope_host[last_off + 2u];
    if (lt != lh || lt != lw) return false;

    const int64_t p_end = (n < cells) ? static_cast<int64_t>(mrope_host[static_cast<size_t>(n) * 3u])
                                      : (static_cast<int64_t>(lt) + 1);
    if (n < cells) {
        const size_t next_off = static_cast<size_t>(n) * 3u;
        if (mrope_host[next_off] != mrope_host[next_off + 1u] ||
            mrope_host[next_off] != mrope_host[next_off + 2u]) {
            return false;
        }
    }
    if (p_end != static_cast<int64_t>(lt) + 1) return false;
    // Also verify trailing block start cell is post-image text with exact scalar delta.
    const int64_t delta = p_end - n;
    const size_t blk_off = static_cast<size_t>(trailing_blk_start) * 3u;
    if (static_cast<int64_t>(mrope_host[blk_off]) != trailing_blk_start + delta ||
        mrope_host[blk_off] != mrope_host[blk_off + 1u] ||
        mrope_host[blk_off] != mrope_host[blk_off + 2u]) {
        return false;
    }
    out_delta = static_cast<int32_t>(delta);
    return true;
}

bool mrope_decoupled_compute_post_prompt_delta_agx(const std::vector<int32_t>& mrope_host,
                                                   int64_t n,
                                                   int32_t& out_delta) noexcept {
    out_delta = 0;
    const int64_t cells = static_cast<int64_t>(mrope_host.size() / 3u);
    if (n <= 0 || n > cells) return false;
    const size_t last_off = static_cast<size_t>(n - 1) * 3u;
    const int32_t lt = mrope_host[last_off];
    if (lt != mrope_host[last_off + 1u] || lt != mrope_host[last_off + 2u]) return false;
    const int64_t p_end = (n < cells) ? static_cast<int64_t>(mrope_host[static_cast<size_t>(n) * 3u])
                                      : (static_cast<int64_t>(lt) + 1);
    if (n < cells) {
        const size_t next_off = static_cast<size_t>(n) * 3u;
        if (mrope_host[next_off] != mrope_host[next_off + 1u] ||
            mrope_host[next_off] != mrope_host[next_off + 2u]) {
            return false;
        }
    }
    if (p_end != static_cast<int64_t>(lt) + 1) return false;
    out_delta = static_cast<int32_t>(p_end - n);
    return true;
}

bool mrope_decoupled_upload_pf_agx(int dev,
                                   int32_t* d_mrope_pf,
                                   const int32_t* mrope_host,
                                   int64_t upload_cells) noexcept {
    if (d_mrope_pf == nullptr || mrope_host == nullptr || upload_cells <= 0) return false;
#ifdef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    (void) dev;
    std::memcpy(d_mrope_pf, mrope_host, static_cast<size_t>(upload_cells) * 3u * sizeof(int32_t));
    return true;
#else
    if (dev < 0 || dev >= kMropeMaxDevices) return false;
    auto& st = state();
    cudaStream_t ustream = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        const strata::core::OnDevice on(dev);
        if (st.upload_streams[static_cast<size_t>(dev)] == nullptr) {
            if (cudaStreamCreateWithFlags(&st.upload_streams[static_cast<size_t>(dev)],
                                          cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        ustream = st.upload_streams[static_cast<size_t>(dev)];
    }
    const strata::core::OnDevice on(dev);
    const size_t bytes = static_cast<size_t>(upload_cells) * 3u * sizeof(int32_t);
    // Sync ONLY the dedicated mrope upload stream (NEVER cudaDeviceSynchronize across active decode!).
    if (cudaMemcpyAsync(d_mrope_pf, mrope_host, bytes, cudaMemcpyHostToDevice, ustream) != cudaSuccess ||
        cudaStreamSynchronize(ustream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#endif
}

void mrope_decoupled_register_pooled_slot_agx(const float* idx_pooled, int slot, int dev) noexcept {
    if (idx_pooled == nullptr || slot < -1 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    if (env().mrope_decoupled_prefill && dev >= 0 && dev < kMropeMaxDevices) {
        (void) ensure_dev_deltas_locked(st, dev);
    }
#endif
    st.pooled_to_slot_dev[idx_pooled] = {slot, dev};
    st.pooled_reg_count.store(static_cast<int>(st.pooled_to_slot_dev.size()), std::memory_order_release);
}

void mrope_decoupled_unregister_pooled_agx(const float* idx_pooled) noexcept {
    if (idx_pooled == nullptr) return;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.pooled_to_slot_dev.erase(idx_pooled);
    st.pooled_reg_count.store(static_cast<int>(st.pooled_to_slot_dev.size()), std::memory_order_release);
}

const int32_t* mrope_decoupled_pooled_delta_dev_ptr_agx(const float* idx_pooled) noexcept {
    if (!env().mrope_decoupled_prefill || idx_pooled == nullptr) return nullptr;
    auto& st = state();
    if (st.force_global_table.load(std::memory_order_acquire)) return nullptr;
    if (st.pooled_reg_count.load(std::memory_order_acquire) <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.pooled_to_slot_dev.find(idx_pooled);
    if (it == st.pooled_to_slot_dev.end()) return nullptr;
    const int slot = it->second.first;
    const int dev  = it->second.second;
#ifdef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    (void) slot; (void) dev;
    return nullptr;
#else
    int32_t* base = ensure_dev_deltas_locked(st, dev);
    if (base == nullptr) return nullptr;
    const int idx = (slot >= 0 && slot < kMropeMaxSlots) ? slot : kMropeMaxSlots;
    return base + static_cast<size_t>(idx) * static_cast<size_t>(kMropeSlotStride);
#endif
}

const int32_t* mrope_decoupled_delta_base_dev_ptr_agx(int dev) noexcept {
    if (!env().mrope_decoupled_prefill) return nullptr;
    auto& st = state();
    if (st.force_global_table.load(std::memory_order_acquire)) return nullptr;
    if (st.pooled_reg_count.load(std::memory_order_acquire) <= 0) return nullptr;
#ifdef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    (void) dev;
    return nullptr;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    if (dev < 0 || dev >= kMropeMaxDevices) return nullptr;
    // Lock-free fast path (safe under `cudaStreamCaptureModeGlobal`, 0 mutex locks!).
    if (int32_t* fast = st.d_dev_slot_deltas[static_cast<size_t>(dev)].load(std::memory_order_acquire)) {
        return fast;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    return ensure_dev_deltas_locked(st, dev);
#endif
}

uint8_t mrope_decoupled_pooled_slot_id_agx(const float* idx_pooled) noexcept {
    if (!env().mrope_decoupled_prefill || idx_pooled == nullptr) return 0xFFu;
    auto& st = state();
    if (st.force_global_table.load(std::memory_order_acquire)) return 0xFFu;
    if (st.pooled_reg_count.load(std::memory_order_acquire) <= 0) return 0xFFu;
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.pooled_to_slot_dev.find(idx_pooled);
    if (it == st.pooled_to_slot_dev.end()) return 0xFFu;
    const int slot = it->second.first;
    return static_cast<uint8_t>((slot >= 0 && slot < kMropeMaxSlots) ? slot : kMropeMaxSlots);
}

bool mrope_decoupled_slot_is_fast_text_agx(int slot) noexcept {
    if (slot < 0 || slot >= kMropeMaxSlots) return false;
    auto& st = state();
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot);
    return ((st.slot_reg_bits.load(std::memory_order_acquire) & bit) != 0ULL) &&
           ((st.active_vision_bits.load(std::memory_order_acquire) & bit) == 0ULL);
}

void mrope_decoupled_mark_slot_registered_agx(int slot) noexcept {
    if (slot < 0 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot);
    st.slot_reg_bits.fetch_or(bit, std::memory_order_release);
}

void mrope_decoupled_register_mtp_agx(const void* mtp_ptr, int slot) noexcept {
    if (mtp_ptr == nullptr || slot < -1 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const size_t n = st.mtp_table_len.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        if (st.mtp_table[i].ptr.load(std::memory_order_relaxed) == mtp_ptr) {
            st.mtp_table[i].slot.store(slot, std::memory_order_release);
            return;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (st.mtp_table[i].ptr.load(std::memory_order_relaxed) == nullptr) {
            st.mtp_table[i].slot.store(slot, std::memory_order_relaxed);
            st.mtp_table[i].ptr.store(mtp_ptr, std::memory_order_release);
            return;
        }
    }
    if (n < MropeDecoupledState::kMtpTableCap) {
        st.mtp_table[n].slot.store(slot, std::memory_order_relaxed);
        st.mtp_table[n].ptr.store(mtp_ptr, std::memory_order_release);
        st.mtp_table_len.store(n + 1u, std::memory_order_release);
    }
}

void mrope_decoupled_unregister_mtp_agx(const void* mtp_ptr) noexcept {
    if (mtp_ptr == nullptr) return;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const size_t n = st.mtp_table_len.load(std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        if (st.mtp_table[i].ptr.load(std::memory_order_relaxed) == mtp_ptr) {
            st.mtp_table[i].ptr.store(nullptr, std::memory_order_release);
            st.mtp_table[i].slot.store(-2, std::memory_order_release);
            return;
        }
    }
}

void mrope_decoupled_set_slot_delta_agx(int slot, int32_t delta) noexcept {
    if (slot < 0 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot);
    // Lock-free pure-text dirty-skip: 0 mutexes & 0 H2D copies when slot is already clean text!
    if (delta == 0 && (st.active_vision_bits.load(std::memory_order_acquire) & bit) == 0ULL) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    st.slot_deltas[static_cast<size_t>(slot)].store(delta, std::memory_order_release);
    if (delta == 0) {
        st.boundaries[static_cast<size_t>(slot)] = MropeDecoupledState::Boundary3D{};
    }
    const auto b = st.boundaries[static_cast<size_t>(slot)];
    update_vision_active_flag_locked(st, slot, delta, b);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    publish_record_to_devices_locked(st, slot, delta, b);
#endif
}

int32_t mrope_decoupled_slot_delta_agx(int slot) noexcept {
    if (!env().mrope_decoupled_prefill || slot < 0 || slot >= kMropeMaxSlots) return 0;
    auto& st = state();
    if (st.active_vision_bits.load(std::memory_order_acquire) == 0ULL) return 0;
    if (st.force_global_table.load(std::memory_order_acquire)) return 0;
    return st.slot_deltas[static_cast<size_t>(slot)].load(std::memory_order_acquire);
}

void mrope_decoupled_set_solo_delta_agx(int32_t delta) noexcept {
    auto& st = state();
    if (delta == 0 && !st.solo_vision_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    st.solo_delta.store(delta, std::memory_order_release);
    if (delta == 0) {
        st.boundaries[static_cast<size_t>(kMropeMaxSlots)] = MropeDecoupledState::Boundary3D{};
    }
    const auto b = st.boundaries[static_cast<size_t>(kMropeMaxSlots)];
    update_vision_active_flag_locked(st, kMropeMaxSlots, delta, b);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    publish_record_to_devices_locked(st, kMropeMaxSlots, delta, b);
#endif
}

int32_t mrope_decoupled_solo_delta_agx() noexcept {
    if (!env().mrope_decoupled_prefill) return 0;
    auto& st = state();
    if (!st.solo_vision_active.load(std::memory_order_acquire)) return 0;
    if (st.force_global_table.load(std::memory_order_acquire)) return 0;
    return st.solo_delta.load(std::memory_order_acquire);
}

void mrope_decoupled_set_solo_boundary_agx(int32_t boundary_cell, int32_t bt, int32_t bh, int32_t bw) noexcept {
    auto& st = state();
    if (boundary_cell < 0 && !st.solo_vision_active.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(st.mu);
    auto& b = st.boundaries[static_cast<size_t>(kMropeMaxSlots)];
    b.cell = boundary_cell;
    b.t = bt;
    b.h = bh;
    b.w = bw;
    const int32_t d = st.solo_delta.load(std::memory_order_acquire);
    update_vision_active_flag_locked(st, kMropeMaxSlots, d, b);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    publish_record_to_devices_locked(st, kMropeMaxSlots, d, b);
#endif
}

void mrope_decoupled_set_slot_boundary_agx(int slot, int32_t boundary_cell, int32_t bt, int32_t bh, int32_t bw) noexcept {
    if (slot < 0 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot);
    if (boundary_cell < 0 && (st.active_vision_bits.load(std::memory_order_acquire) & bit) == 0ULL) return;
    std::lock_guard<std::mutex> lk(st.mu);
    auto& b = st.boundaries[static_cast<size_t>(slot)];
    b.cell = boundary_cell;
    b.t = bt;
    b.h = bh;
    b.w = bw;
    const int32_t d = st.slot_deltas[static_cast<size_t>(slot)].load(std::memory_order_acquire);
    update_vision_active_flag_locked(st, slot, d, b);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    publish_record_to_devices_locked(st, slot, d, b);
#endif
}

void mrope_decoupled_copy_solo_boundary_to_slot_agx(int slot) noexcept {
    if (slot < 0 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const auto b = st.boundaries[static_cast<size_t>(kMropeMaxSlots)];
    st.boundaries[static_cast<size_t>(slot)] = b;
    const int32_t d = st.slot_deltas[static_cast<size_t>(slot)].load(std::memory_order_acquire);
    update_vision_active_flag_locked(st, slot, d, b);
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    publish_record_to_devices_locked(st, slot, d, b);
#endif
}

void mrope_decoupled_solo_boundary_agx(int32_t& boundary_cell, int32_t& bt, int32_t& bh, int32_t& bw) noexcept {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const auto b = st.boundaries[static_cast<size_t>(kMropeMaxSlots)];
    boundary_cell = b.cell; bt = b.t; bh = b.h; bw = b.w;
}

void mrope_decoupled_slot_boundary_agx(int slot, int32_t& boundary_cell, int32_t& bt, int32_t& bh, int32_t& bw) noexcept {
    boundary_cell = -1; bt = bh = bw = 0;
    if (slot < 0 || slot >= kMropeMaxSlots) return;
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const auto b = st.boundaries[static_cast<size_t>(slot)];
    boundary_cell = b.cell; bt = b.t; bh = b.h; bw = b.w;
}

int32_t mrope_decoupled_mtp_delta_agx(const void* mtp_ptr) noexcept {
    if (!env().mrope_decoupled_prefill || mtp_ptr == nullptr) return 0;
    auto& st = state();
    // 1-instruction lock-free pure-text fast path: 0 mutexes, 0 scans on 100% pure-text decode!
    if (st.active_vision_bits.load(std::memory_order_acquire) == 0ULL &&
        !st.solo_vision_active.load(std::memory_order_acquire)) {
        return 0;
    }
    if (st.force_global_table.load(std::memory_order_acquire)) return 0;
    const size_t n = st.mtp_table_len.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
        if (st.mtp_table[i].ptr.load(std::memory_order_acquire) == mtp_ptr) {
            const int32_t slot = st.mtp_table[i].slot.load(std::memory_order_acquire);
            if (slot == -1) return st.solo_delta.load(std::memory_order_acquire);
            if (slot >= 0 && slot < kMropeMaxSlots) {
                return st.slot_deltas[static_cast<size_t>(slot)].load(std::memory_order_acquire);
            }
            return 0;
        }
    }
    return 0;
}

void mrope_decoupled_reset_for_tests_agx() noexcept {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    for (auto& p : st.pf_tables) p.store(nullptr, std::memory_order_relaxed);
    st.pf_active_count.store(0, std::memory_order_relaxed);
    st.force_global_table.store(false, std::memory_order_relaxed);
    for (auto& d : st.slot_deltas) d.store(0, std::memory_order_relaxed);
    st.solo_delta.store(0, std::memory_order_relaxed);
    st.active_vision_bits.store(0ULL, std::memory_order_relaxed);
    st.solo_vision_active.store(false, std::memory_order_relaxed);
    st.slot_reg_bits.store(0ULL, std::memory_order_relaxed);
    for (auto& b : st.boundaries) b = MropeDecoupledState::Boundary3D{};
    st.pooled_to_slot_dev.clear();
    for (auto& m : st.mtp_table) {
        m.ptr.store(nullptr, std::memory_order_relaxed);
        m.slot.store(-2, std::memory_order_relaxed);
    }
    st.mtp_table_len.store(0, std::memory_order_relaxed);
    st.pooled_reg_count.store(0, std::memory_order_relaxed);
    t_decode_mrope_suppress = 0;
#ifndef STRATA_MROPE_DECOUPLED_CPU_STANDALONE
    if (st.h_slot_deltas != nullptr) {
        for (int s = 0; s <= kMropeMaxSlots; ++s) {
            publish_record_to_devices_locked(st, s, 0, MropeDecoupledState::Boundary3D{});
        }
    }
#endif
}

}  // namespace strata::agx
