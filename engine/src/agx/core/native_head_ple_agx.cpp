// src/agx/core/native_head_ple_agx.cpp - Distributed Per-GPU BF16 PLE Hot VRAM + UVA Cache.
//
// Allocates a balanced 1.0-1.5 GiB BF16 PLE shard on EACH stage GPU (instead of pinning 4 GiB
// onto CUDA0 alone), probes peer accessibility via PartialP2pMatrix, strictly accounts for
// upstream `ple_raw_dev` VRAM reservations, and enforces Anti-Xid teardown.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/ple_vram_cache.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::agx {

struct DistributedPleVramCache::Impl {
    static constexpr uint8_t kSlotFree     = 0u;
    static constexpr uint8_t kSlotReady    = 1u;
    static constexpr uint8_t kSlotInFlight = 2u;
    static constexpr uint8_t kSlotFilling  = 3u;

    struct PackedShardSlice {
        uint32_t cnt = 0;
        size_t   off_set = 0;
        size_t   off_tag4 = 0;
        size_t   off_way = 0;
        size_t   total_bytes = 0;
    };

    struct ShardAlloc {
        int device = -1;
        bool p2p_readable = false;
        uint32_t log2_sets = 0;
        uint32_t set_mask = 0;
        uint32_t n_sets = 0;
        bool is_pow2 = true;
        PleFastDiv32 sets_div{};
        uint64_t local_n_rows = 0;
        uint64_t pool_bytes = 0;
        uint64_t tag_bytes = 0;
        uint32_t* d_tag4 = nullptr;
        uint8_t*  d_vram_pool = nullptr;
        // Double-buffered [2] packed contiguous host + device staging (1x cudaMemcpyAsync per shard)
        size_t    prom_pack_cap = 0;
        uint8_t*  d_prom_pack[2] = {nullptr, nullptr};
        uint8_t*  h_prom_pack[2] = {nullptr, nullptr};
        cudaEvent_t prom_copy_done[2] = {nullptr, nullptr};
        bool      prom_copy_in_flight[2] = {false, false};
        cudaEvent_t prom_install_done = nullptr;  // Peer non-blocking completion event for primary_stream
        cudaStream_t install_stream = nullptr;
        PackedShardSlice slice[2]{};
        PleVramShardDir dir;
    };

    static size_t compute_pack_cap(uint32_t rb_dev) noexcept {
        auto a16 = [](size_t v) noexcept -> size_t { return (v + 15u) & ~size_t(15u); };
        const size_t s0 = a16(static_cast<size_t>(kPleVramPromoteMax) * rb_dev);
        const size_t s1 = a16(s0 + kPleVramPromoteMax * sizeof(uint32_t));
        const size_t s2 = a16(s1 + kPleVramPromoteMax * sizeof(uint32_t));
        return a16(s2 + kPleVramPromoteMax * sizeof(uint8_t));
    }

    bool active = false;
    int primary_dev = 0;
    const uint8_t* host_raw = nullptr;
    uint64_t n_rows = 0;
    uint64_t table_bytes = 0;
    uint32_t rb_dev = 0;
    uint32_t rb_host = 0;
    uint32_t head_dim = 128;
    PleVramFormat fmt = PleVramFormat::BF16;

    std::vector<ShardAlloc> shards;
    PleVramWeightedPlan weighted_plan{};
    cuda::PleVramDevDesc dev_desc{};
    cudaEvent_t ev_pre_install = nullptr;  // Primary-stream barrier event before peer eviction installs
    std::vector<void*> uva_reg_ptrs;

    bool try_register_uva_flags(uintptr_t reg_start, size_t reg_bytes, unsigned int flags,
                                void*& out_base_dev_ptr, cudaError_t& out_err) {
        out_base_dev_ptr = nullptr;
        out_err = cudaSuccess;
        auto cleanup_partial = [&] {
            for (void* p : uva_reg_ptrs) {
                if (p != nullptr) (void) cudaHostUnregister(p);
            }
            uva_reg_ptrs.clear();
            (void) cudaGetLastError();
        };

        cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(reg_start), reg_bytes, flags);
        if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered) {
            if (e == cudaSuccess) uva_reg_ptrs.push_back(reinterpret_cast<void*>(reg_start));
            else (void) cudaGetLastError();
            void* dp = nullptr;
            const cudaError_t dp_e = cudaHostGetDevicePointer(&dp, reinterpret_cast<void*>(reg_start), 0);
            if (dp_e == cudaSuccess && dp != nullptr) {
                out_base_dev_ptr = dp;
                return true;
            }
            out_err = (dp_e != cudaSuccess) ? dp_e : cudaErrorInvalidValue;
            cleanup_partial();
            return false;
        }
        out_err = e;
        (void) cudaGetLastError();

        // Fallback: 1 GiB contiguous chunk registration for large (20-40+ GiB) PLE tables.
        constexpr size_t kChunkBytes = size_t(1) << 30;
        if (reg_bytes <= kChunkBytes) return false;
        void* dp0 = nullptr;
        for (size_t off = 0; off < reg_bytes; off += kChunkBytes) {
            const size_t chunk = std::min<size_t>(kChunkBytes, reg_bytes - off);
            void* cptr = reinterpret_cast<void*>(reg_start + off);
            const cudaError_t ce = cudaHostRegister(cptr, chunk, flags);
            if (ce != cudaSuccess && ce != cudaErrorHostMemoryAlreadyRegistered) {
                out_err = ce;
                cleanup_partial();
                return false;
            }
            if (ce == cudaSuccess) uva_reg_ptrs.push_back(cptr);
            else (void) cudaGetLastError();
            void* dpi = nullptr;
            const cudaError_t dpe = cudaHostGetDevicePointer(&dpi, cptr, 0);
            if (dpe != cudaSuccess || dpi == nullptr) {
                out_err = (dpe != cudaSuccess) ? dpe : cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
            if (off == 0) {
                dp0 = dpi;
            } else if (reinterpret_cast<uintptr_t>(dpi) != reinterpret_cast<uintptr_t>(dp0) + off) {
                out_err = cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
        }
        out_base_dev_ptr = dp0;
        return dp0 != nullptr;
    }

    // Miss ring + head on primary device
    uint32_t* d_miss_head = nullptr;
    uint32_t* h_miss_ring = nullptr;
    uint32_t* m_miss_ring = nullptr;
    uint32_t* h_miss_head = nullptr;

    std::mutex mu;
    std::mutex dir_mu;   // Guards host ShardAlloc::dir strictly off-hot-path (promoter_loop + boot prewarm_rows only)
    std::mutex fill_mu;  // Serializes slot-fill between promoter_loop and boot/test prewarm_rows (zero lock on hot path)
    std::condition_variable cv;
    std::atomic<bool> stop_promoter{false};
    std::thread promoter;
    uint32_t miss_tail = 0;
    std::atomic<uint8_t> slot_state[2]{{kSlotFree}, {kSlotFree}};
    int next_fill_slot = 0;
    int next_consume_slot = 0;
    std::atomic<bool> staged_ready{false};
    std::atomic<bool> reclaim_req{false};
    std::atomic<uint64_t> promoted_total{0};
    std::atomic<uint64_t> misses_total{0};
    std::atomic<uint64_t> deferred_installs{0};

    void route_row(uint32_t global_row, uint32_t& shard_out, uint32_t& local_row_out) const noexcept {
        if (dev_desc.weighted_sharding != 0u && weighted_plan.n_shards > 1u) {
            ple_vram_route_weighted(weighted_plan, global_row, shard_out, local_row_out);
            return;
        }
        const uint32_t ns = static_cast<uint32_t>(shards.size());
        if (ns <= 1u) {
            shard_out = 0u;
            local_row_out = global_row;
        } else if (dev_desc.shard_pow2 > 0u) {
            shard_out = global_row & (ns - 1u);
            local_row_out = global_row >> dev_desc.shard_pow2;
        } else {
            shard_out = global_row % ns;
            local_row_out = global_row / ns;
        }
    }

    // O(1) stack/member open-addressing dedup table for distinct `(shard, set)` keys per install batch.
    struct FastKeySet {
        static constexpr size_t kCap = 2048u;  // >= 2x kPleVramPromoteMax (1024), power-of-two
        static constexpr uint64_t kEmpty = ~0ull;
        uint64_t tab[kCap];
        void clear() noexcept { std::fill_n(tab, kCap, kEmpty); }
        bool contains(uint64_t key) const noexcept {
            size_t i = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> 53) & (kCap - 1u);
            for (size_t probe = 0; probe < kCap; ++probe) {
                const uint64_t v = tab[i];
                if (v == kEmpty) return false;
                if (v == key) return true;
                i = (i + 1u) & (kCap - 1u);
            }
            return false;
        }
        void insert(uint64_t key) noexcept {
            size_t i = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> 53) & (kCap - 1u);
            for (size_t probe = 0; probe < kCap; ++probe) {
                const uint64_t v = tab[i];
                if (v == kEmpty || v == key) { tab[i] = key; return; }
                i = (i + 1u) & (kCap - 1u);
            }
        }
    };

    // Off-thread pack of `(rows, set, tag4, way)` into 1 contiguous pinned buffer per shard for slot `b`.
    void pack_items_into_slot(int b, const std::vector<PleVramPromoteItem>& items) noexcept {
        auto a16 = [](size_t v) noexcept -> size_t { return (v + 15u) & ~size_t(15u); };
        const uint32_t pad = rb_dev - rb_host;
        for (size_t sh = 0; sh < shards.size(); ++sh) {
            ShardAlloc& sa = shards[sh];
            sa.slice[b] = {};
            if (!sa.p2p_readable || sa.d_vram_pool == nullptr || sa.h_prom_pack[b] == nullptr) continue;
            uint32_t cnt = 0;
            for (const auto& it : items) {
                if (it.shard == sh && cnt < kPleVramPromoteMax) ++cnt;
            }
            if (cnt == 0u) continue;
            const size_t off_set     = a16(static_cast<size_t>(cnt) * rb_dev);
            const size_t off_tag4    = a16(off_set + static_cast<size_t>(cnt) * sizeof(uint32_t));
            const size_t off_way     = a16(off_tag4 + static_cast<size_t>(cnt) * sizeof(uint32_t));
            const size_t total_bytes = a16(off_way + static_cast<size_t>(cnt) * sizeof(uint8_t));
            if (total_bytes > sa.prom_pack_cap) continue;

            uint8_t*  h_rows = sa.h_prom_pack[b];
            uint32_t* h_set  = reinterpret_cast<uint32_t*>(sa.h_prom_pack[b] + off_set);
            uint32_t* h_tag4 = reinterpret_cast<uint32_t*>(sa.h_prom_pack[b] + off_tag4);
            uint8_t*  h_way  = sa.h_prom_pack[b] + off_way;

            uint32_t idx = 0;
            for (const auto& it : items) {
                if (it.shard != sh || idx >= cnt) continue;
                uint8_t* dst = h_rows + static_cast<size_t>(idx) * rb_dev;
                std::memcpy(dst, host_raw + static_cast<size_t>(it.global_row_id) * rb_host, rb_host);
                if (pad > 0u) std::memset(dst + rb_host, 0, pad);
                h_set[idx]  = it.set;
                h_tag4[idx] = it.new_tag4;
                h_way[idx]  = it.way;
                ++idx;
            }
            sa.slice[b] = PackedShardSlice{cnt, off_set, off_tag4, off_way, total_bytes};
        }
    }

    // Non-blocking reclaim of any kSlotInFlight slot via cudaEventQuery (0 ns stall).
    bool try_reclaim_inflight_slots() noexcept {
        bool any_free = false;
        for (int s = 0; s < 2; ++s) {
            const uint8_t st = slot_state[s].load(std::memory_order_acquire);
            if (st == kSlotFree) {
                any_free = true;
                continue;
            }
            if (st != kSlotInFlight) continue;
            bool all_done = true;
            for (auto& sa : shards) {
                if (!sa.prom_copy_in_flight[s]) continue;
                if (sa.prom_copy_done[s] == nullptr) {
                    sa.prom_copy_in_flight[s] = false;
                    continue;
                }
                const strata::core::OnDevice on(sa.device);
                const cudaError_t q = cudaEventQuery(sa.prom_copy_done[s]);
                if (q == cudaSuccess) {
                    sa.prom_copy_in_flight[s] = false;
                } else if (q == cudaErrorNotReady) {
                    all_done = false;
                } else {
                    (void) cudaGetLastError();
                    sa.prom_copy_in_flight[s] = false;
                }
            }
            if (all_done) {
                slot_state[s].store(kSlotFree, std::memory_order_release);
                any_free = true;
            } else {
                deferred_installs.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        return any_free;
    }

    // Non-blocking launch of an already-packed slot `b`:
    //   - P0 peer-eviction race guard: records `ev_pre_install` on `primary_stream` BEFORE any peer
    //     shard runs `ple_install_promoted_agx`, and waits `cudaStreamWaitEvent(install_stream, ev_pre_install, 0)`
    //     so prior in-flight BAR1 gathers NEVER see torn evicted rows (`KL == 0.0`).
    //   - Fail-closed: if `any_peer_work` cannot record `ev_pre_install`, returns `false` BEFORE touching
    //     any shard so the caller keeps slot `b` Ready and preserves strict FIFO directory/tag4 parity.
    //   - 1 contiguous cudaMemcpyAsync per shard (zero CPU memcpy on main thread)
    //   - Peer shards use non-blocking cudaEventRecord(prom_install_done) + cudaStreamWaitEvent(primary_stream)
    //     (ZERO blocking cudaStreamSynchronize / cudaEventSynchronize on hot path).
    bool launch_packed_slot(int b, cudaStream_t primary_stream) noexcept {
        if (!active) return false;
        bool peer_installed[cuda::kPleVramMaxShards] = {};
        bool any_peer = false;
        bool any_peer_work = false;
        for (size_t sh = 0; sh < shards.size(); ++sh) {
            const ShardAlloc& sa = shards[sh];
            const PackedShardSlice& sl = sa.slice[b];
            if (sa.device != primary_dev && sl.cnt > 0u && sa.p2p_readable &&
                sa.d_vram_pool != nullptr && sa.h_prom_pack[b] != nullptr && sa.d_prom_pack[b] != nullptr) {
                any_peer_work = true;
                break;
            }
        }

        if (any_peer_work) {
            if (ev_pre_install == nullptr) return false;
            const strata::core::OnDevice on_p(primary_dev);
            if (cudaEventRecord(ev_pre_install, primary_stream) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        for (size_t sh = 0; sh < shards.size(); ++sh) {
            ShardAlloc& sa = shards[sh];
            const PackedShardSlice& sl = sa.slice[b];
            if (sl.cnt == 0u || !sa.p2p_readable || sa.d_vram_pool == nullptr ||
                sa.h_prom_pack[b] == nullptr || sa.d_prom_pack[b] == nullptr) {
                continue;
            }
            const bool is_peer = (sa.device != primary_dev);
            const strata::core::OnDevice on(sa.device);
            // Always serialize local primary_dev installs on primary_stream (including stream 0 when nullptr)
            // so local gathers on stream 0 never race against non-blocking sa.install_stream.
            cudaStream_t st = is_peer ? sa.install_stream : primary_stream;
            if (cudaMemcpyAsync(sa.d_prom_pack[b], sa.h_prom_pack[b], sl.total_bytes,
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            if (is_peer) {
                // Wait strictly for prior primary_stream gathers to finish before overwriting evicted VRAM rows.
                if (cudaStreamWaitEvent(st, ev_pre_install, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (sa.prom_copy_done[b] != nullptr && cudaEventRecord(sa.prom_copy_done[b], st) == cudaSuccess) {
                        sa.prom_copy_in_flight[b] = true;
                    }
                    continue;
                }
            }
            const uint8_t*  d_rows = sa.d_prom_pack[b];
            const uint32_t* d_set  = reinterpret_cast<const uint32_t*>(sa.d_prom_pack[b] + sl.off_set);
            const uint32_t* d_tag4 = reinterpret_cast<const uint32_t*>(sa.d_prom_pack[b] + sl.off_tag4);
            const uint8_t*  d_way  = sa.d_prom_pack[b] + sl.off_way;
            cuda::ple_install_promoted_agx(d_rows, d_set, d_way, d_tag4,
                                           sa.d_vram_pool, sa.d_tag4, rb_dev, sl.cnt, st);
            // Record slot-reclaim event AFTER ple_install_promoted_agx so d_prom_pack[b] is never reused early.
            if (sa.prom_copy_done[b] != nullptr && cudaEventRecord(sa.prom_copy_done[b], st) == cudaSuccess) {
                sa.prom_copy_in_flight[b] = true;
            }
            if (is_peer && sa.prom_install_done != nullptr) {
                if (cudaEventRecord(sa.prom_install_done, st) == cudaSuccess) {
                    if (sh < cuda::kPleVramMaxShards) {
                        peer_installed[sh] = true;
                        any_peer = true;
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            promoted_total.fetch_add(sl.cnt, std::memory_order_relaxed);
        }

        if (any_peer) {
            const strata::core::OnDevice on_p(primary_dev);
            for (size_t sh = 0; sh < shards.size() && sh < cuda::kPleVramMaxShards; ++sh) {
                if (peer_installed[sh] && shards[sh].prom_install_done != nullptr) {
                    if (cudaStreamWaitEvent(primary_stream, shards[sh].prom_install_done, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
        return true;
    }

    void promoter_loop() {
        std::vector<uint32_t> cands;
        cands.reserve(4096);
        std::vector<PleVramPromoteItem> batch;
        batch.reserve(kPleVramPromoteMax);
        FastKeySet used_keys{};
        while (!stop_promoter.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                    return stop_promoter.load(std::memory_order_acquire);
                });
            }
            if (stop_promoter.load(std::memory_order_acquire)) break;

            std::lock_guard<std::mutex> flk(fill_mu);
            if (stop_promoter.load(std::memory_order_acquire)) break;

            // Strict FIFO double-buffer fill: NEVER skip ahead to `1 - next_fill_slot` so batch k+1
            // (whose `new_tag4` snapshots depend on batch k) can never install out of order.
            int b = -1;
            {
                uint8_t exp = kSlotFree;
                if (slot_state[next_fill_slot].compare_exchange_strong(exp, kSlotFilling, std::memory_order_acq_rel)) {
                    b = next_fill_slot;
                }
            }
            if (b < 0) {
                // Next FIFO slot is still occupied (Ready or InFlight) -> nudge non-blocking reclaim.
                reclaim_req.store(true, std::memory_order_release);
                continue;
            }

            cands.clear();
            volatile uint32_t* const ring = h_miss_ring;
            if (ring == nullptr) {
                slot_state[b].store(kSlotFree, std::memory_order_release);
                continue;
            }
            constexpr uint32_t kDrainMax = 4096u;
            uint32_t scanned = 0u;
            for (; scanned < kDrainMax; ++scanned) {
                const uint32_t idx = (miss_tail + scanned) & (kPleVramMissRingCap - 1u);
                const uint32_t r = ring[idx];
                if (r == kPleVramMissEmpty) break;
                ring[idx] = kPleVramMissEmpty;
                cands.push_back(r);
            }
            miss_tail += scanned;
            if (cands.empty()) {
                slot_state[b].store(kSlotFree, std::memory_order_release);
                continue;
            }
            misses_total.fetch_add(cands.size(), std::memory_order_relaxed);

            batch.clear();
            // Enforce distinct (shard, set) pairs per install batch so parallel GPU blocks never race on d_tag4[set].
            used_keys.clear();
            {
                std::lock_guard<std::mutex> dlk(dir_mu);
                for (uint32_t r : cands) {
                    if (batch.size() >= kPleVramPromoteMax) break;
                    if (static_cast<uint64_t>(r) >= n_rows) continue;
                    uint32_t sh = 0, lrow = 0;
                    route_row(r, sh, lrow);
                    if (sh >= shards.size() || !shards[sh].p2p_readable) continue;
                    uint32_t s = 0u;
                    uint8_t dummy_tag = 0u;
                    shards[sh].dir.set_and_tag(lrow, s, dummy_tag);
                    const uint64_t key = (static_cast<uint64_t>(sh) << 32) | static_cast<uint64_t>(s);
                    if (used_keys.contains(key)) continue;
                    PleVramPromoteItem item{};
                    if (shards[sh].dir.consider_miss(r, lrow, sh, item, false)) {
                        used_keys.insert(key);
                        batch.push_back(item);
                    }
                }
            }
            if (!batch.empty()) {
                // Pack host_raw rows & metadata into pinned slot `b` strictly OFF the main thread.
                pack_items_into_slot(b, batch);
                slot_state[b].store(kSlotReady, std::memory_order_release);
                staged_ready.store(true, std::memory_order_release);
                next_fill_slot = 1 - b;
            } else {
                slot_state[b].store(kSlotFree, std::memory_order_release);
            }
        }
    }

    // Boot-time / test synchronous helper used ONLY by prewarm_rows() (never hot decode path).
    void install_items_blocking_prewarm(const std::vector<PleVramPromoteItem>& items, cudaStream_t primary_stream) noexcept {
        if (items.empty() || !active) return;
        std::lock_guard<std::mutex> flk(fill_mu);
        // Drain any already-staged promoter batches strictly in FIFO order before installing prewarm items,
        // preventing deadlock when slot 0 is Ready and preserving exact tag4 temporal order.
        for (int pass = 0; pass < 2; ++pass) {
            const int c = next_consume_slot;
            if (slot_state[c].load(std::memory_order_acquire) == kSlotReady) {
                if (launch_packed_slot(c, primary_stream)) {
                    slot_state[c].store(kSlotInFlight, std::memory_order_release);
                    next_consume_slot = 1 - c;
                }
            }
        }
        staged_ready.store(false, std::memory_order_release);
        reclaim_req.store(false, std::memory_order_release);
        for (int s = 0; s < 2; ++s) {
            for (auto& sa : shards) {
                if (sa.prom_copy_in_flight[s] && sa.prom_copy_done[s] != nullptr) {
                    const strata::core::OnDevice on(sa.device);
                    (void) cudaEventSynchronize(sa.prom_copy_done[s]);
                    sa.prom_copy_in_flight[s] = false;
                }
            }
            slot_state[s].store(kSlotFree, std::memory_order_release);
        }
        const int b = next_fill_slot;
        slot_state[b].store(kSlotFilling, std::memory_order_release);
        pack_items_into_slot(b, items);
        (void) launch_packed_slot(b, primary_stream);
        for (auto& sa : shards) {
            if (sa.prom_copy_in_flight[b] && sa.prom_copy_done[b] != nullptr) {
                const strata::core::OnDevice on(sa.device);
                (void) cudaEventSynchronize(sa.prom_copy_done[b]);
                sa.prom_copy_in_flight[b] = false;
            }
        }
        slot_state[b].store(kSlotFree, std::memory_order_release);
    }

    void cleanup() {
        ple_set_pre_close_hook(nullptr);
        stop_promoter.store(true, std::memory_order_release);
        cv.notify_all();
        if (promoter.joinable()) promoter.join();

        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            shards.clear();
            slot_state[0].store(kSlotFree, std::memory_order_relaxed);
            slot_state[1].store(kSlotFree, std::memory_order_relaxed);
            staged_ready.store(false, std::memory_order_relaxed);
            reclaim_req.store(false, std::memory_order_relaxed);
            ev_pre_install = nullptr;
            d_miss_head = nullptr;
            weighted_plan = {};
            h_miss_ring = nullptr;
            m_miss_ring = nullptr;
            h_miss_head = nullptr;
            uva_reg_ptrs.clear();
            dev_desc = {};
            active = false;
            return;
        }

        for (auto& sa : shards) {
            if (sa.device < 0) continue;
            const strata::core::OnDevice on(sa.device);
            (void) cudaDeviceSynchronize();
            if (sa.install_stream) {
                (void) cudaStreamSynchronize(sa.install_stream);
                (void) cudaStreamDestroy(sa.install_stream);
                sa.install_stream = nullptr;
            }
            for (int b = 0; b < 2; ++b) {
                if (sa.prom_copy_done[b]) {
                    (void) cudaEventDestroy(sa.prom_copy_done[b]);
                    sa.prom_copy_done[b] = nullptr;
                }
                sa.prom_copy_in_flight[b] = false;
                if (sa.d_prom_pack[b]) { (void) cudaFree(sa.d_prom_pack[b]); sa.d_prom_pack[b] = nullptr; }
                if (sa.h_prom_pack[b]) { (void) cudaFreeHost(sa.h_prom_pack[b]); sa.h_prom_pack[b] = nullptr; }
            }
            if (sa.prom_install_done) {
                (void) cudaEventDestroy(sa.prom_install_done);
                sa.prom_install_done = nullptr;
            }
            if (sa.d_tag4) { (void) cudaFree(sa.d_tag4); sa.d_tag4 = nullptr; }
            if (sa.d_vram_pool) { (void) cudaFree(sa.d_vram_pool); sa.d_vram_pool = nullptr; }
            (void) cudaGetLastError();
        }
        shards.clear();
        slot_state[0].store(kSlotFree, std::memory_order_relaxed);
        slot_state[1].store(kSlotFree, std::memory_order_relaxed);
        staged_ready.store(false, std::memory_order_relaxed);
        reclaim_req.store(false, std::memory_order_relaxed);

        if (d_miss_head || ev_pre_install) {
            const strata::core::OnDevice on(primary_dev);
            (void) cudaDeviceSynchronize();
            if (ev_pre_install) {
                (void) cudaEventDestroy(ev_pre_install);
                ev_pre_install = nullptr;
            }
            if (d_miss_head) {
                (void) cudaFree(d_miss_head);
                d_miss_head = nullptr;
            }
        }
        weighted_plan = {};
        if (h_miss_ring) { (void) cudaFreeHost(h_miss_ring); h_miss_ring = nullptr; m_miss_ring = nullptr; }
        if (h_miss_head) { (void) cudaFreeHost(h_miss_head); h_miss_head = nullptr; }
        for (void* p : uva_reg_ptrs) {
            if (p != nullptr) (void) cudaHostUnregister(p);
        }
        uva_reg_ptrs.clear();
        (void) cudaGetLastError();
        dev_desc = {};
        active = false;
    }
};

DistributedPleVramCache::DistributedPleVramCache() : impl_(new Impl()) {}
DistributedPleVramCache::~DistributedPleVramCache() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool DistributedPleVramCache::init(const InitOptions& opts, std::string& err) {
    shutdown();
    const bool has_spec_list = !opts.per_gpu_budget_specs.empty();
    const bool has_budget_list = !has_spec_list && !opts.per_gpu_budgets_mib.empty();
    bool any_list_budget = false;
    if (has_spec_list) {
        for (const auto& sp : opts.per_gpu_budget_specs) {
            if (sp.active()) { any_list_budget = true; break; }
        }
    } else if (has_budget_list) {
        for (uint64_t b : opts.per_gpu_budgets_mib) {
            if (b > 0ull) { any_list_budget = true; break; }
        }
    }
    if (opts.host_raw_table == nullptr || opts.n_rows == 0 ||
        (!has_spec_list && !has_budget_list && opts.per_gpu_budget_mib == 0) ||
        ((has_spec_list || has_budget_list) && !any_list_budget)) {
        err = "ple_vram_cache: requires in-memory host PLE table and positive per-GPU budget";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(opts.host_raw_table) & 7u) != 0u) {
        err = "ple_vram_cache: host PLE table base is not 8-byte aligned";
        return false;
    }

    struct DevReq {
        int dev = -1;
        uint64_t req_mib = 0;
        uint64_t reserve_mib = 0;
        bool is_auto = false;
        uint64_t avail_bytes = 0;
        uint32_t n_sets = 0;
    };

    std::vector<int> candidate_devs = opts.stage_devices;
    if (candidate_devs.empty()) candidate_devs.push_back(opts.primary_ple_device);

    // Pair each logical stage GPU with its requested cap or `auto:<reserve>` spec (explicit 0 skips cleanly).
    std::vector<DevReq> raw_reqs;
    raw_reqs.reserve(candidate_devs.size());
    for (size_t i = 0; i < candidate_devs.size(); ++i) {
        const int d = candidate_devs[i];
        bool dup = false;
        for (const auto& r : raw_reqs) {
            if (r.dev == d) { dup = true; break; }
        }
        if (dup) continue;
        DevReq dr{};
        dr.dev = d;
        if (has_spec_list) {
            if (i >= opts.per_gpu_budget_specs.size() || !opts.per_gpu_budget_specs[i].active()) {
                std::fprintf(stderr, "strata-agx ple_vram: GPU%d skipped (explicit 0 MiB cap)\n", d);
                continue;
            }
            const auto& sp = opts.per_gpu_budget_specs[i];
            dr.is_auto = sp.is_auto;
            dr.req_mib = sp.cap_mib;
            dr.reserve_mib = sp.reserve_mib;
        } else if (has_budget_list) {
            const uint64_t req_mib = (i < opts.per_gpu_budgets_mib.size()) ? opts.per_gpu_budgets_mib[i] : 0ull;
            if (req_mib == 0ull) {
                std::fprintf(stderr, "strata-agx ple_vram: GPU%d skipped (explicit 0 MiB cap)\n", d);
                continue;
            }
            dr.req_mib = req_mib;
        } else {
            dr.req_mib = opts.per_gpu_budget_mib;
        }
        raw_reqs.push_back(dr);
    }
    if (raw_reqs.empty()) {
        err = "ple_vram_cache: all candidate GPUs have 0 MiB requested cap";
        return false;
    }

    // Place primary_ple_device first (shard 0 local to PLE stage) whenever it has an active spec.
    std::vector<DevReq> ordered_reqs;
    for (const auto& r : raw_reqs) {
        if (r.dev == opts.primary_ple_device) ordered_reqs.push_back(r);
    }
    for (const auto& r : raw_reqs) {
        if (r.dev != opts.primary_ple_device) ordered_reqs.push_back(r);
    }
    if (ordered_reqs.size() > cuda::kPleVramMaxShards) ordered_reqs.resize(cuda::kPleVramMaxShards);

    // Filter peer shards to those that are either local OR P2P-reachable from primary_ple_device
    // (safe under X570 chipset / strict IOMMU where non-P2P GPUs cannot serve direct pointer loads).
    std::vector<DevReq> active_reqs;
    for (const auto& r : ordered_reqs) {
        if (r.dev == opts.primary_ple_device) {
            active_reqs.push_back(r);
            continue;
        }
        int can_p2p = 0;
        if (cudaDeviceCanAccessPeer(&can_p2p, opts.primary_ple_device, r.dev) == cudaSuccess &&
            can_p2p != 0 &&
            partial_p2p_try_enable(opts.primary_ple_device, r.dev, "ple-vram")) {
            active_reqs.push_back(r);
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr,
                         "strata-agx ple_vram: GPU%d skipped (no BAR1-P2P access from primary GPU%d)\n",
                         r.dev, opts.primary_ple_device);
        }
    }
    if (active_reqs.empty()) {
        err = "ple_vram_cache: no local or P2P-reachable GPU available for requested PLE shards";
        return false;
    }

    const uint32_t rb_h = ple_vram_row_stride_host(opts.fmt, opts.head_dim);
    const uint32_t rb_d = ple_vram_row_stride_dev(opts.fmt, opts.head_dim);

    // Query free VRAM independently per GPU and compute capped per-GPU budget
    // (`auto:<reserve>` takes `free - max(reserve, floor) - ple_raw_dev`; explicit takes `min(req, free - reserve)`).
    std::vector<DevReq> fitted_reqs;
    for (auto r : active_reqs) {
        const strata::core::OnDevice on(r.dev);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        const uint64_t headroom_b = (r.is_auto && r.reserve_mib > 0ull)
            ? ple_vram_resolve_reserve_bytes(r.reserve_mib)
            : opts.min_free_headroom_bytes;
        const uint64_t dev_reserve = opts.ple_raw_dev_bytes + headroom_b;
        if (static_cast<uint64_t>(free_b) <= dev_reserve) {
            std::fprintf(stderr,
                         "strata-agx ple_vram: GPU%d skipped (free=%.1f MiB <= reserve=%.1f MiB incl. ple_raw_dev=%.1f MiB)\n",
                         r.dev, static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(dev_reserve) / (1024.0 * 1024.0),
                         static_cast<double>(opts.ple_raw_dev_bytes) / (1024.0 * 1024.0));
            continue;
        }
        const uint64_t avail = static_cast<uint64_t>(free_b) - dev_reserve;
        r.avail_bytes = r.is_auto ? avail : std::min<uint64_t>(r.req_mib << 20, avail);
        fitted_reqs.push_back(r);
    }

    // Iteratively build 64-bucket capacity-proportional weighted plan and drop any GPU whose
    // weighted local row slice cannot satisfy exact 8-bit quotient tagging `< 255` (converges in <= K steps).
    PleVramWeightedPlan weighted_plan{};
    while (!fitted_reqs.empty()) {
        std::vector<uint64_t> avail_vec;
        avail_vec.reserve(fitted_reqs.size());
        for (const auto& r : fitted_reqs) avail_vec.push_back(r.avail_bytes);
        if (!ple_vram_build_weighted_plan(avail_vec, opts.n_rows, opts.bigram_end, weighted_plan)) {
            fitted_reqs.clear();
            break;
        }
        bool dropped_any = false;
        std::vector<DevReq> next_reqs;
        next_reqs.reserve(fitted_reqs.size());
        for (size_t i = 0; i < fitted_reqs.size(); ++i) {
            auto r = fitted_reqs[i];
            const uint64_t local_rows = weighted_plan.local_n_rows[i];
            const uint32_t ns = ple_vram_select_n_sets(r.avail_bytes, opts.fmt, opts.head_dim, local_rows);
            if (ns == 0u) {
                std::fprintf(stderr,
                             "strata-agx ple_vram: GPU%d skipped (budget=%.1f MiB insufficient for bijective tagging at %llu weighted local rows, w=%u/64)\n",
                             r.dev, static_cast<double>(r.avail_bytes) / (1024.0 * 1024.0),
                             static_cast<unsigned long long>(local_rows),
                             static_cast<unsigned>(weighted_plan.shard_weight[i]));
                dropped_any = true;
            } else {
                r.n_sets = ns;
                next_reqs.push_back(r);
            }
        }
        fitted_reqs.swap(next_reqs);
        if (!dropped_any) break;
    }
    if (fitted_reqs.empty()) {
        err = "ple_vram_cache: insufficient free VRAM headroom on all candidate GPUs";
        return false;
    }

    impl_->primary_dev = opts.primary_ple_device;
    impl_->host_raw = opts.host_raw_table;
    impl_->n_rows = opts.n_rows;
    impl_->table_bytes = opts.n_rows * rb_h;
    impl_->rb_host = rb_h;
    impl_->rb_dev = rb_d;
    impl_->head_dim = opts.head_dim;
    impl_->fmt = opts.fmt;

    // Register page-aligned host BF16 PLE table for UVA zero-copy miss fallback.
    // Tries RW Portable|Mapped first (anon RAM), then falls back to 1 GiB chunks and
    // cudaHostRegisterReadOnly (required on Linux PROT_READ file-backed --ple-io ram/mmap VMAs).
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(opts.host_raw_table);
    const uintptr_t reg_start = raw_addr & ~static_cast<uintptr_t>(4095u);
    const uintptr_t reg_end =
        (raw_addr + static_cast<uintptr_t>(impl_->table_bytes) + 4095u) & ~static_cast<uintptr_t>(4095u);
    const size_t reg_bytes = static_cast<size_t>(reg_end - reg_start);
    const size_t subpage_off = static_cast<size_t>(raw_addr - reg_start);

    // WDDM / WSL2 (/dev/dxg): skip >64 MiB cudaHostRegister to prevent D3DKMTLock2 non-paged
    // pool exhaustion on Windows/WSL2 systems (clean fallback to standard host PLE path).
    const DeviceProfile ple_prof = device_profile_agx(opts.primary_ple_device);
    const DevicePolicy ple_pol   = device_policy_agx(opts.primary_ple_device);
    if (ple_prof.is_wddm() && ple_pol.wddm_max_host_register_bytes > 0ull &&
        reg_bytes > ple_pol.wddm_max_host_register_bytes) {
        impl_->cleanup();
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "ple_vram_cache: skipping cudaHostRegister on WDDM/WSL2 (bytes=%.1f MiB > %.1f MiB cap)",
                      static_cast<double>(reg_bytes) / 1048576.0,
                      static_cast<double>(ple_pol.wddm_max_host_register_bytes) / 1048576.0);
        err = msg;
        return false;
    }

    // Proactively ensure an anonymous private mapping is PROT_READ|PROT_WRITE before
    // cudaHostRegister so Linux pin_user_pages(FOLL_WRITE) succeeds on the first attempt
    // with zero first-chance CUDA API errors.
    if (ple_vma_is_anon_private(reg_start)) {
        (void) ple_prepare_uva_writable_range(reg_start, reg_bytes);
    }

    const strata::core::OnDevice on_primary(opts.primary_ple_device);
    void* base_dev_ptr = nullptr;
    cudaError_t last_e = cudaSuccess;
    bool reg_ok = impl_->try_register_uva_flags(
        reg_start, reg_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped, base_dev_ptr, last_e);
    int ro_supported = 0;
#ifdef cudaHostRegisterReadOnly
    // Skip ReadOnly retries when registration already failed with cudaErrorMemoryAllocation (avoids
    // repeated multi-GiB pinned-memory OOM storms under WSL2/WDDM that can starve later stream creation).
    if (!reg_ok && last_e != cudaErrorMemoryAllocation) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
        if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported,
                                   opts.primary_ple_device) != cudaSuccess) {
            (void) cudaGetLastError();
            ro_supported = 0;
        }
#else
        ro_supported = 1;
#endif
        if (ro_supported != 0) {
            reg_ok = impl_->try_register_uva_flags(
                reg_start, reg_bytes,
                cudaHostRegisterReadOnly | cudaHostRegisterPortable | cudaHostRegisterMapped,
                base_dev_ptr, last_e);
            if (!reg_ok) {
                reg_ok = impl_->try_register_uva_flags(
                    reg_start, reg_bytes,
                    cudaHostRegisterReadOnly | cudaHostRegisterPortable,
                    base_dev_ptr, last_e);
            }
        }
    }
#endif
    if (!reg_ok || base_dev_ptr == nullptr) {
        (void) cudaGetLastError();
        impl_->cleanup();
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "ple_vram_cache: cudaHostRegister UVA failed (%s; bytes=%zu, subpage=%zu, ro_attr=%d)",
                      cudaGetErrorString(last_e), reg_bytes, subpage_off, ro_supported);
        err = msg;
        return false;
    }
    const uint8_t* dev_uva_ptr = static_cast<const uint8_t*>(base_dev_ptr) + subpage_off;

    // Allocate independently-sized per-GPU shards using the exact 64-bucket capacity-proportional plan.
    const uint32_t final_n_shards = static_cast<uint32_t>(fitted_reqs.size());
    impl_->weighted_plan = weighted_plan;

    impl_->shards.resize(final_n_shards);
    for (uint32_t i = 0; i < final_n_shards; ++i) {
        auto& sa = impl_->shards[i];
        const auto& rq = fitted_reqs[i];
        const uint64_t shard_sets = static_cast<uint64_t>(rq.n_sets);
        const uint64_t shard_pool_bytes = static_cast<uint64_t>(kPleVramWays) * shard_sets * rb_d;
        const uint64_t shard_tag_bytes = shard_sets * sizeof(uint32_t);
        sa.device = rq.dev;
        int can_p2p = 0;
        sa.p2p_readable = (rq.dev == opts.primary_ple_device) ||
                          (cudaDeviceCanAccessPeer(&can_p2p, opts.primary_ple_device, rq.dev) == cudaSuccess &&
                           can_p2p != 0 &&
                           partial_p2p_try_enable(opts.primary_ple_device, rq.dev, "ple-vram"));
        if (!sa.p2p_readable) (void) cudaGetLastError();
        sa.local_n_rows = weighted_plan.local_n_rows[i];
        sa.pool_bytes = shard_pool_bytes;
        sa.tag_bytes = shard_tag_bytes;
        if (!sa.dir.init_sets(rq.n_sets, weighted_plan.local_n_rows[i], weighted_plan.local_bigram_end[i])) {
            impl_->cleanup();
            err = "ple_vram_cache: host shard directory init failed";
            return false;
        }
        sa.n_sets = sa.dir.n_sets();
        sa.is_pow2 = sa.dir.is_pow2();
        sa.log2_sets = sa.dir.log2_sets();
        sa.set_mask = sa.dir.set_mask();
        sa.sets_div = sa.dir.sets_div();

        const strata::core::OnDevice on_d(sa.device);
        sa.prom_pack_cap = Impl::compute_pack_cap(rb_d);
        const bool alloc_ok =
            cudaStreamCreateWithFlags(&sa.install_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&sa.prom_copy_done[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&sa.prom_copy_done[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&sa.prom_install_done, cudaEventDisableTiming) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_tag4), static_cast<size_t>(shard_tag_bytes)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_vram_pool), static_cast<size_t>(shard_pool_bytes)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_prom_pack[0]), sa.prom_pack_cap) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&sa.d_prom_pack[1]), sa.prom_pack_cap) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&sa.h_prom_pack[0]), sa.prom_pack_cap,
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&sa.h_prom_pack[1]), sa.prom_pack_cap,
                          cudaHostAllocPortable) == cudaSuccess &&
            cudaMemset(sa.d_tag4, 0xFF, static_cast<size_t>(shard_tag_bytes)) == cudaSuccess;
        if (!alloc_ok) {
            (void) cudaGetLastError();
            impl_->cleanup();
            err = "ple_vram_cache: GPU shard allocation failed on GPU" + std::to_string(sa.device);
            return false;
        }
    }

    // Allocate miss ring + head + P0 peer-eviction barrier event on primary device.
    const bool host_ok =
        cudaEventCreateWithFlags(&impl_->ev_pre_install, cudaEventDisableTiming) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&impl_->d_miss_head), sizeof(uint32_t)) == cudaSuccess &&
        cudaMemset(impl_->d_miss_head, 0, sizeof(uint32_t)) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_miss_ring), kPleVramMissRingCap * sizeof(uint32_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl_->m_miss_ring), impl_->h_miss_ring, 0) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_miss_head), sizeof(uint32_t), cudaHostAllocPortable) == cudaSuccess;
    if (!host_ok) {
        (void) cudaGetLastError();
        impl_->cleanup();
        err = "ple_vram_cache: pinned host ring/staging allocation failed";
        return false;
    }
    std::fill_n(impl_->h_miss_ring, kPleVramMissRingCap, kPleVramMissEmpty);
    *impl_->h_miss_head = 0u;

    // Populate fixed-address device descriptor (passed by value into captured CUDA graphs).
    auto& dd = impl_->dev_desc;
    dd = {};
    dd.tag4 = impl_->shards[0].d_tag4;
    dd.vram_pool = impl_->shards[0].d_vram_pool;
    dd.host_uva_ple = dev_uva_ptr;
    dd.miss_ring = impl_->m_miss_ring;
    dd.miss_head = impl_->d_miss_head;
    dd.set_mask = impl_->shards[0].set_mask;
    dd.log2_sets = impl_->shards[0].log2_sets;
    dd.n_sets = impl_->shards[0].n_sets;
    dd.div_m = impl_->shards[0].sets_div.m;
    dd.div_sh = impl_->shards[0].sets_div.sh;
    dd.is_pow2 = impl_->shards[0].is_pow2 ? 1u : 0u;
    dd.n_rows = opts.n_rows;
    dd.rb_dev = rb_d;
    dd.rb_host = rb_h;
    dd.head_dim = opts.head_dim;
    dd.fmt = static_cast<uint8_t>(opts.fmt);
    dd.n_shards = static_cast<uint8_t>(final_n_shards);
    dd.shard_pow2 = 0;
    if (final_n_shards > 1u && (final_n_shards & (final_n_shards - 1u)) == 0u) {
        uint8_t p = 0;
        for (uint32_t v = final_n_shards; v > 1u; v >>= 1) ++p;
        dd.shard_pow2 = p;
    }
    dd.weighted_sharding = (final_n_shards > 1u) ? 1u : 0u;
    for (uint32_t i = 0; i < cuda::kPleVramMaxShards; ++i) {
        dd.shard_weight[i] = weighted_plan.shard_weight[i];
    }
    for (uint32_t b = 0; b < kPleVramBuckets; ++b) {
        dd.bucket_shard[b] = weighted_plan.bucket_shard[b];
        dd.bucket_rank[b] = weighted_plan.bucket_rank[b];
    }
    for (uint32_t i = 0; i < final_n_shards; ++i) {
        dd.shards[i].tag4 = impl_->shards[i].d_tag4;
        dd.shards[i].vram_pool = impl_->shards[i].d_vram_pool;
        dd.shards[i].set_mask = impl_->shards[i].set_mask;
        dd.shards[i].log2_sets = impl_->shards[i].log2_sets;
        dd.shards[i].n_sets = impl_->shards[i].n_sets;
        dd.shards[i].div_m = impl_->shards[i].sets_div.m;
        dd.shards[i].div_sh = impl_->shards[i].sets_div.sh;
        dd.shards[i].is_pow2 = impl_->shards[i].is_pow2 ? 1u : 0u;
        dd.shards[i].device = impl_->shards[i].device;
        dd.shards[i].p2p_readable = impl_->shards[i].p2p_readable ? 1u : 0u;
    }

    impl_->active = true;
    ple_set_pre_close_hook(&ple_vram_shutdown_agx);
    impl_->stop_promoter.store(false, std::memory_order_release);
    impl_->promoter = std::thread([this] { impl_->promoter_loop(); });
    return true;
}

void DistributedPleVramCache::shutdown() {
    if (impl_ != nullptr) impl_->cleanup();
}

bool DistributedPleVramCache::active() const noexcept {
    return impl_ != nullptr && impl_->active;
}

bool DistributedPleVramCache::has_pre_install_event() const noexcept {
    return impl_ != nullptr && impl_->ev_pre_install != nullptr;
}

const cuda::PleVramDevDesc& DistributedPleVramCache::dev_desc() const noexcept {
    return impl_->dev_desc;
}

int DistributedPleVramCache::shard_count() const noexcept {
    return impl_ ? static_cast<int>(impl_->shards.size()) : 0;
}

uint64_t DistributedPleVramCache::total_vram_bytes() const noexcept {
    if (!impl_) return 0;
    uint64_t sum = 0;
    for (const auto& s : impl_->shards) sum += s.pool_bytes + s.tag_bytes;
    return sum;
}

uint64_t DistributedPleVramCache::per_gpu_vram_bytes(int device) const noexcept {
    if (!impl_) return 0;
    for (const auto& s : impl_->shards) {
        if (s.device == device) return s.pool_bytes + s.tag_bytes;
    }
    return 0;
}

void DistributedPleVramCache::maybe_install_promoted(void* primary_stream) noexcept {
    if (!active()) return;
    // Lock-free 0-sync hot-path fast exit: 0 cudaStreamIsCapturing, 0 mutex, 0 CV on non-install steps.
    const bool ready   = impl_->staged_ready.load(std::memory_order_acquire);
    const bool reclaim = impl_->reclaim_req.load(std::memory_order_acquire);
    if (!ready && !reclaim) return;

    cudaStream_t cs = static_cast<cudaStream_t>(primary_stream);
    if (cs != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return;
        }
    }

    // Reclaim any finished in-flight slots via non-blocking cudaEventQuery (0 ns stall).
    if (impl_->try_reclaim_inflight_slots()) {
        impl_->reclaim_req.store(false, std::memory_order_release);
    }

    if (!ready) return;

    // Strict FIFO consumption: ONLY consume `next_consume_slot` so batch k+1 can never overtake batch k.
    const int b = impl_->next_consume_slot;
    if (impl_->slot_state[b].load(std::memory_order_acquire) != Impl::kSlotReady) {
        impl_->staged_ready.store(false, std::memory_order_release);
        return;
    }

    if (!impl_->launch_packed_slot(b, cs)) {
        // Fail closed: keep slot `b` Ready and do NOT advance `next_consume_slot`.
        impl_->staged_ready.store(true, std::memory_order_release);
        return;
    }
    impl_->slot_state[b].store(Impl::kSlotInFlight, std::memory_order_release);
    impl_->next_consume_slot = 1 - b;
    const bool other_ready =
        (impl_->slot_state[1 - b].load(std::memory_order_acquire) == Impl::kSlotReady);
    impl_->staged_ready.store(other_ready, std::memory_order_release);
}

size_t DistributedPleVramCache::prewarm_rows(const uint32_t* row_ids, size_t n_rows_in, void* stream) {
    if (!active() || row_ids == nullptr || n_rows_in == 0) return 0;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    size_t installed = 0;
    std::vector<PleVramPromoteItem> batch;
    batch.reserve(kPleVramPromoteMax);
    Impl::FastKeySet used_keys{};
    used_keys.clear();

    for (size_t i = 0; i < n_rows_in; ++i) {
        const uint32_t r = row_ids[i];
        if (static_cast<uint64_t>(r) >= impl_->n_rows) continue;
        uint32_t sh = 0, lrow = 0;
        impl_->route_row(r, sh, lrow);
        if (sh >= impl_->shards.size()) continue;
        uint32_t s = 0u;
        uint8_t dummy_tag = 0u;
        {
            std::lock_guard<std::mutex> dlk(impl_->dir_mu);
            impl_->shards[sh].dir.set_and_tag(lrow, s, dummy_tag);
        }
        const uint64_t key = (static_cast<uint64_t>(sh) << 32) | static_cast<uint64_t>(s);
        if (used_keys.contains(key) || batch.size() >= kPleVramPromoteMax) {
            impl_->install_items_blocking_prewarm(batch, cs);
            installed += batch.size();
            batch.clear();
            used_keys.clear();
        }
        PleVramPromoteItem item{};
        bool admitted = false;
        {
            std::lock_guard<std::mutex> dlk(impl_->dir_mu);
            admitted = impl_->shards[sh].dir.consider_miss(r, lrow, sh, item, true);
        }
        if (admitted) {
            used_keys.insert(key);
            batch.push_back(item);
        }
    }
    if (!batch.empty()) {
        impl_->install_items_blocking_prewarm(batch, cs);
        installed += batch.size();
    }
    return installed;
}

uint64_t DistributedPleVramCache::deferred_install_count() const noexcept {
    return impl_ ? impl_->deferred_installs.load(std::memory_order_relaxed) : 0ull;
}

uint64_t DistributedPleVramCache::promoted_count() const noexcept {
    return impl_ ? impl_->promoted_total.load(std::memory_order_relaxed) : 0ull;
}

std::string DistributedPleVramCache::telemetry_summary() const {
    if (!active()) return "ple_vram: inactive";
    std::string per_gpu = "[";
    for (size_t i = 0; i < impl_->shards.size(); ++i) {
        if (i > 0) per_gpu += ",";
        char sb[64];
        std::snprintf(sb, sizeof sb, "GPU%d:%.1f(w%u/64)",
                      impl_->shards[i].device,
                      static_cast<double>(impl_->shards[i].pool_bytes + impl_->shards[i].tag_bytes) / (1024.0 * 1024.0),
                      static_cast<unsigned>(impl_->weighted_plan.shard_weight[i]));
        per_gpu += sb;
    }
    per_gpu += "]";
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "ple_vram: %d shards %s, total=%.1f MiB, promoted=%llu, misses=%llu",
                  shard_count(), per_gpu.c_str(),
                  static_cast<double>(total_vram_bytes()) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(impl_->promoted_total.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(impl_->misses_total.load(std::memory_order_relaxed)));
    return buf;
}

// ---- Global singleton wired through thin core_hooks.hpp ----
namespace {
DistributedPleVramCache& global_ple_vram_cache() {
    static DistributedPleVramCache cache;
    return cache;
}
}  // namespace

DistributedPleVramCache* active_ple_vram_cache_ptr() noexcept {
    auto& c = global_ple_vram_cache();
    return c.active() ? &c : nullptr;
}

bool ple_vram_boot_init_agx(const std::vector<int>& stage_devices, int primary_ple_dev,
                            const uint8_t* host_raw_table, uint64_t n_rows, uint32_t head_dim,
                            uint64_t bigram_end, int64_t prefill_chunk, bool is_bf16,
                            std::string& summary, std::string& err) {
    if (ple_vram_compact_enabled()) {
        const PleHostTableFormat hfmt = is_bf16 ? PleHostTableFormat::BF16 : PleHostTableFormat::GGML_Q8_0;
        return ple_compact_boot_init_agx(stage_devices, primary_ple_dev, host_raw_table, n_rows, head_dim,
                                         bigram_end, prefill_chunk, hfmt, summary, err);
    }
    const auto& e = env();
    std::vector<PleVramGpuBudgetSpec> spec_list;
    const bool use_list = ple_vram_parse_per_gpu_budget_specs(e.ple_vram_per_gpu_mib_list, spec_list);
    const uint64_t per_gpu_mib = use_list ? 0ull : ple_vram_resolve_per_gpu_mib(
        e.ple_vram_cache_mib, e.ple_vram_per_gpu_mib,
        static_cast<int>(std::max<size_t>(1, stage_devices.size())),
        e.ple_vram_distributed);
    if (!use_list && per_gpu_mib == 0ull) return false;

    DistributedPleVramCache::InitOptions opts{};
    if (!e.ple_vram_distributed) {
        // Strictly restrict to primary_ple_dev when STRATA_PLE_VRAM_DISTRIBUTED=0.
        opts.stage_devices = {primary_ple_dev};
        if (use_list) {
            size_t p_idx = 0;
            for (size_t i = 0; i < stage_devices.size(); ++i) {
                if (stage_devices[i] == primary_ple_dev) { p_idx = i; break; }
            }
            if (p_idx >= spec_list.size() || !spec_list[p_idx].active()) return false;
            opts.per_gpu_budget_specs = {spec_list[p_idx]};
        }
    } else {
        opts.stage_devices = stage_devices;
        if (use_list) opts.per_gpu_budget_specs = std::move(spec_list);
    }
    opts.primary_ple_device = primary_ple_dev;
    opts.per_gpu_budget_mib = per_gpu_mib;
    opts.min_free_headroom_bytes = ple_vram_resolve_reserve_bytes(e.ple_vram_reserve_mib);
    opts.head_dim = head_dim;
    opts.bigram_end = bigram_end;
    opts.host_raw_table = host_raw_table;
    opts.n_rows = n_rows;
    opts.fmt = is_bf16 ? PleVramFormat::BF16 : PleVramFormat::Q8_0;
    opts.ple_raw_dev_bytes = ple_raw_dev_reserve_bytes(
        prefill_chunk, 16u, ple_vram_row_stride_host(opts.fmt, head_dim));

    if (!global_ple_vram_cache().init(opts, err)) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata-agx ple_vram: inactive (%s)\n", err.c_str());
        return false;
    }
    summary = global_ple_vram_cache().telemetry_summary();
    std::fprintf(stderr, "strata-agx %s\n", summary.c_str());
    return true;
}

void ple_vram_shutdown_agx() noexcept {
    ple_compact_shutdown_agx();
    global_ple_vram_cache().shutdown();
}

bool ple_vram_active_agx() noexcept {
    return ple_compact_active_agx() || global_ple_vram_cache().active();
}

}  // namespace strata::agx
