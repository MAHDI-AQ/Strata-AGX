// src/agx/core/gdn_cow_fork_agx.cpp - Refcounted GPU Copy-on-Write (COW) GDN Recurrent State Pool.
//
// Implements GdnCowForkPool (compiled identically in strata_engine AND offline CPU unit tests) plus
// thin Strata SessionState / generate.cpp integration hooks gated strictly behind STRATA_GDN_COW_FORK=1.

#include "strata/agx/gdn_cow_fork.hpp"
#include "strata/agx/env.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

#ifndef STRATA_GDN_COW_CPU_STANDALONE
#include "../../core/conversation_copy.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>
#endif

namespace strata::agx {

namespace {

uint64_t resolve_snapshot_cap_from_env() noexcept {
    const uint64_t mib = env().gdn_cow_pool_mib;
    if (mib > 0ull) return mib << 20;
    return kGdnCowDefaultSnapshotCapBytes;
}

#ifdef STRATA_GDN_COW_CPU_STANDALONE

void* cpu_aligned_alloc(uint64_t bytes) noexcept {
    if (bytes == 0ull) return nullptr;
    const uint64_t padded = (bytes + 63ull) & ~63ull;
#if defined(_WIN32)
    return _aligned_malloc(static_cast<size_t>(padded), 64u);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64u, static_cast<size_t>(padded)) != 0) return nullptr;
    return p;
#endif
}

void cpu_aligned_free(void* ptr) noexcept {
    if (ptr == nullptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

#endif  // STRATA_GDN_COW_CPU_STANDALONE

}  // namespace

GdnCowBackend make_default_gdn_cow_backend() {
    GdnCowBackend b{};
#ifndef STRATA_GDN_COW_CPU_STANDALONE
    b.alloc_block = [](int32_t device, uint64_t bytes) -> void* {
        const strata::core::OnDevice on(device);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (static_cast<uint64_t>(free_b) < bytes + kGdnCowMinFreeVramHeadroomBytes) {
            // Fail closed to direct home evacuation before breaching per-GPU VRAM headroom floor.
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, static_cast<size_t>(bytes)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return p;
    };
    b.free_block = [](int32_t device, void* ptr) {
        if (ptr == nullptr) return;
        const strata::core::OnDevice on(device);
        (void) cudaFree(ptr);
        (void) cudaGetLastError();
    };
    b.clone_batch = [](int32_t device, const GdnCowCloneBatch& batch, void* stream) -> bool {
        const strata::core::OnDevice on(device);
        return cuda::gdn_cow_clone_all_layers(batch, stream);
    };
    b.is_capturing = [](void* stream) -> bool {
        return cuda::gdn_cow_stream_is_capturing(stream);
    };
    b.create_event = [](int32_t device) -> void* {
        const strata::core::OnDevice on(device);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return static_cast<void*>(ev);
    };
    b.destroy_event = [](int32_t device, void* ev) {
        if (ev == nullptr) return;
        const strata::core::OnDevice on(device);
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
        (void) cudaGetLastError();
    };
    b.record_event = [](int32_t device, void* ev, void* stream) -> bool {
        if (ev == nullptr) return true;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    b.wait_event = [](int32_t device, void* ev, void* stream) -> bool {
        if (ev == nullptr) return true;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(ev), 0u);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    b.sync_stream = [](int32_t device, void* stream) -> bool {
        const strata::core::OnDevice on(device);
        const cudaError_t e = stream != nullptr ? cudaStreamSynchronize(static_cast<cudaStream_t>(stream))
                                                : cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    b.flush_replay_ssm = [](float* home_base, void* stream) {
        if (home_base != nullptr) session_flush_gdn_replay_ssm_all_agx(home_base, stream);
    };
    b.invalidate_replay_ssm = [](float* home_base, void* stream) {
        if (home_base != nullptr) session_reset_gdn_replay_ssm_agx(home_base, stream);
    };
    b.release_replay_ssm = [](float* home_base) {
        if (home_base != nullptr) session_release_gdn_replay_ssm_agx(home_base);
    };
#else
    b.alloc_block = [](int32_t, uint64_t bytes) -> void* { return cpu_aligned_alloc(bytes); };
    b.free_block = [](int32_t, void* ptr) { cpu_aligned_free(ptr); };
    b.clone_batch = [](int32_t, const GdnCowCloneBatch& batch, void*) -> bool {
        if (batch.n < 0 || batch.n > kGdnCowMaxBatchLayers) return false;
        for (int32_t i = 0; i < batch.n; ++i) {
            if (batch.bytes[i] == 0ull) continue;
            if (batch.src[i] == nullptr || batch.dst[i] == nullptr) return false;
            if (batch.src[i] != batch.dst[i]) {
                std::memcpy(batch.dst[i], batch.src[i], static_cast<size_t>(batch.bytes[i]));
            }
        }
        return true;
    };
    b.is_capturing = [](void*) -> bool { return false; };
    b.sync_stream = [](int32_t, void*) -> bool { return true; };
#endif
    return b;
}

// =================================================================================================
// GdnCowForkPool Implementation
// =================================================================================================

GdnCowForkPool::GdnCowForkPool(GdnCowBackend backend, uint64_t snapshot_cap_bytes)
    : backend_(std::move(backend)), snapshot_cap_bytes_(snapshot_cap_bytes) {
    // Index 0 is the reserved null sentinel block.
    blocks_.emplace_back();
}

GdnCowForkPool::~GdnCowForkPool() {
    clear();
}

GdnCowForkPool& GdnCowForkPool::instance() {
    static GdnCowForkPool pool(make_default_gdn_cow_backend(), resolve_snapshot_cap_from_env());
    return pool;
}

void GdnCowForkPool::set_snapshot_cap_bytes(uint64_t cap_bytes) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    snapshot_cap_bytes_ = cap_bytes;
}

uint64_t GdnCowForkPool::snapshot_cap_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return snapshot_cap_bytes_;
}

uint64_t GdnCowForkPool::free_pool_key(int32_t device, uint64_t bytes) noexcept {
    const uint64_t d = static_cast<uint64_t>(static_cast<uint32_t>(device) & 0xffffu);
    return (d << 48) | (bytes & ((1ull << 48) - 1ull));
}

uint32_t GdnCowForkPool::acquire_snapshot_block_locked(int32_t device, uint64_t bytes) noexcept {
    if (bytes == 0ull) return 0u;
    const uint64_t key = free_pool_key(device, bytes);
    auto it = free_blocks_.find(key);
    if (it != free_blocks_.end() && !it->second.empty()) {
        const uint32_t bid = it->second.back();
        it->second.pop_back();
        ++stats_.snapshot_blocks_reused;
        return bid;
    }
    if (!backend_.alloc_block) return 0u;
    if (allocated_snapshot_bytes_ + bytes > snapshot_cap_bytes_) return 0u;
    void* ptr = backend_.alloc_block(device, bytes);
    if (ptr == nullptr) return 0u;

    GdnCowPhysicalBlock blk{};
    blk.ptr = ptr;
    blk.refcount = 0u;
    blk.home_slot = -1;
    blk.home_layer = -1;
    blk.device = device;
    blk.bytes = bytes;
    blk.generation = next_generation_++;
    blk.owned_vram = true;
    if (backend_.create_event) {
        blk.ready_event = backend_.create_event(device);
    }
    const uint32_t bid = static_cast<uint32_t>(blocks_.size());
    blocks_.push_back(blk);
    allocated_snapshot_bytes_ += bytes;
    ++stats_.snapshot_blocks_alloc;
    return bid;
}

void GdnCowForkPool::return_snapshot_block_locked(uint32_t bid) noexcept {
    if (bid == 0u || bid >= blocks_.size()) return;
    GdnCowPhysicalBlock& blk = blocks_[bid];
    if (!blk.owned_vram || blk.refcount != 0u) return;
    free_blocks_[free_pool_key(blk.device, blk.bytes)].push_back(bid);
}

void GdnCowForkPool::release_block_ref_locked(uint32_t bid) noexcept {
    if (bid == 0u || bid >= blocks_.size()) return;
    GdnCowPhysicalBlock& blk = blocks_[bid];
    if (blk.refcount > 0u) {
        --blk.refcount;
        if (blk.refcount == 0u && blk.owned_vram) {
            return_snapshot_block_locked(bid);
        }
    }
}

bool GdnCowForkPool::execute_copy_stage_locked(int32_t device, const std::vector<CopyOp>& ops,
                                               void* stream) noexcept {
    if (ops.empty()) return true;
    if (!backend_.clone_batch) return false;

    // Cross-stream GPU ordering: if any source block has a pending write on a DIFFERENT stream,
    // enqueue a lightweight GPU-side cudaStreamWaitEvent (zero host sync stall).
    if (backend_.wait_event) {
        std::unordered_set<uint32_t> waited;
        for (const CopyOp& op : ops) {
            if (op.src_bid == 0u || op.src_bid >= blocks_.size()) return false;
            const GdnCowPhysicalBlock& sb = blocks_[op.src_bid];
            if (sb.has_pending_write && sb.last_write_stream != stream && sb.ready_event != nullptr) {
                if (waited.insert(op.src_bid).second) {
                    if (!backend_.wait_event(device, sb.ready_event, stream)) return false;
                }
            }
        }
    }

    size_t offset = 0;
    while (offset < ops.size()) {
        GdnCowCloneBatch batch{};
        const size_t chunk = std::min<size_t>(static_cast<size_t>(kGdnCowMaxBatchLayers), ops.size() - offset);
        uint64_t chunk_bytes = 0ull;
        for (size_t i = 0; i < chunk; ++i) {
            const CopyOp& op = ops[offset + i];
            if (op.src_bid == 0u || op.src_bid >= blocks_.size() ||
                op.dst_bid == 0u || op.dst_bid >= blocks_.size()) {
                return false;
            }
            batch.src[i] = blocks_[op.src_bid].ptr;
            batch.dst[i] = blocks_[op.dst_bid].ptr;
            batch.bytes[i] = op.bytes;
            chunk_bytes += op.bytes;
        }
        batch.n = static_cast<int32_t>(chunk);
        if (!backend_.clone_batch(device, batch, stream)) {
            return false;
        }
        ++stats_.cow_batched_launches;
        stats_.cow_layers_cloned += static_cast<uint64_t>(chunk);
        stats_.cow_bytes_cloned += chunk_bytes;
        offset += chunk;
    }

    // Stamp destination blocks with stream + GPU event so any future reader on another stream orders cleanly.
    for (const CopyOp& op : ops) {
        GdnCowPhysicalBlock& db = blocks_[op.dst_bid];
        db.generation = next_generation_++;
        db.last_write_stream = stream;
        db.has_pending_write = true;
        if (db.ready_event == nullptr && backend_.create_event) {
            db.ready_event = backend_.create_event(device);
        }
        if (db.ready_event != nullptr && backend_.record_event) {
            (void) backend_.record_event(device, db.ready_event, stream);
        }
    }
    return true;
}

bool GdnCowForkPool::plan_evacuate_block_locked(uint32_t target_bid, int32_t skip_slot, int32_t layer,
                                                int32_t device, uint64_t layer_bytes,
                                                std::vector<CopyOp>& copies,
                                                std::vector<RebindOp>& rebinds,
                                                std::vector<uint32_t>& acquired_snaps,
                                                std::vector<float*>& replay_invalidate,
                                                uint64_t& promotions_out,
                                                uint64_t& direct_evacs_out) noexcept {
    std::vector<SlotEntry*> sharers;
    for (auto& kv : slots_) {
        SlotEntry& other = kv.second;
        if (other.slot_id == skip_slot) continue;
        if (layer < other.n_layers && other.layer_blocks[static_cast<size_t>(layer)] == target_bid) {
            sharers.push_back(&other);
        }
    }
    if (sharers.empty()) return true;

    // Fast path 1: exactly one other sharer whose own fixed home block is currently unreferenced.
    // Materialize it directly into its own home buffer (0 extra snapshot VRAM).
    if (sharers.size() == 1u) {
        SlotEntry* s = sharers[0];
        if (s->pinned_home && layer < static_cast<int32_t>(s->home_blocks.size())) {
            const uint32_t other_home = s->home_blocks[static_cast<size_t>(layer)];
            if (other_home != 0u && other_home != target_bid && blocks_[other_home].refcount == 0u) {
                copies.push_back(CopyOp{target_bid, other_home, layer_bytes});
                rebinds.push_back(RebindOp{s->slot_id, layer, target_bid, other_home});
                if (s->home_base != nullptr) replay_invalidate.push_back(s->home_base);
                ++direct_evacs_out;
                return true;
            }
        }
    }

    // Fast path 2: promote target block ONCE into a pooled GPU snapshot block and rebind ALL N sharers in O(N).
    const uint32_t snap_bid = acquire_snapshot_block_locked(device, layer_bytes);
    if (snap_bid != 0u) {
        acquired_snaps.push_back(snap_bid);
        copies.push_back(CopyOp{target_bid, snap_bid, layer_bytes});
        for (SlotEntry* s : sharers) {
            rebinds.push_back(RebindOp{s->slot_id, layer, target_bid, snap_bid});
        }
        ++promotions_out;
        return true;
    }

    // Graceful fallback when snapshot VRAM cap is exhausted: directly materialize each sharer into its home block.
    for (SlotEntry* s : sharers) {
        if (!s->pinned_home || layer >= static_cast<int32_t>(s->home_blocks.size())) {
            return false;
        }
        const uint32_t other_home = s->home_blocks[static_cast<size_t>(layer)];
        if (other_home == 0u || other_home == target_bid || blocks_[other_home].refcount != 0u) {
            return false;
        }
        copies.push_back(CopyOp{target_bid, other_home, layer_bytes});
        rebinds.push_back(RebindOp{s->slot_id, layer, target_bid, other_home});
        if (s->home_base != nullptr) replay_invalidate.push_back(s->home_base);
        ++direct_evacs_out;
    }
    return true;
}

void GdnCowForkPool::apply_rebinds_locked(const std::vector<RebindOp>& rebinds) noexcept {
    // Increment new refs first, then decrement old refs so no block transiently hits refcount == 0.
    for (const RebindOp& r : rebinds) {
        if (r.new_bid != 0u && r.new_bid < blocks_.size()) {
            ++blocks_[r.new_bid].refcount;
        }
    }
    for (const RebindOp& r : rebinds) {
        auto it = slots_.find(r.slot_id);
        if (it != slots_.end() && r.layer >= 0 && r.layer < it->second.n_layers) {
            it->second.layer_blocks[static_cast<size_t>(r.layer)] = r.new_bid;
        }
        release_block_ref_locked(r.old_bid);
    }
}

bool GdnCowForkPool::register_slot(int32_t slot_id, float* home_base, int32_t n_layers, uint64_t layer_bytes,
                                   int32_t device, bool pinned_home) noexcept {
    if (slot_id < 0 || n_layers <= 0 || layer_bytes == 0ull) return false;
    if (pinned_home && home_base == nullptr) return false;

    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it != slots_.end()) {
        const SlotEntry& e = it->second;
        return e.home_base == home_base && e.n_layers == n_layers &&
               e.layer_bytes == layer_bytes && e.device == device && e.pinned_home == pinned_home;
    }

    SlotEntry entry{};
    entry.slot_id = slot_id;
    entry.home_base = home_base;
    entry.device = device;
    entry.n_layers = n_layers;
    entry.layer_bytes = layer_bytes;
    entry.pinned_home = pinned_home;
    entry.layer_blocks.resize(static_cast<size_t>(n_layers), 0u);
    entry.home_blocks.resize(static_cast<size_t>(n_layers), 0u);

    if (pinned_home) {
        uint8_t* base_bytes = reinterpret_cast<uint8_t*>(home_base);
        for (int32_t l = 0; l < n_layers; ++l) {
            GdnCowPhysicalBlock blk{};
            blk.ptr = base_bytes + static_cast<uint64_t>(l) * layer_bytes;
            blk.refcount = 1u;
            blk.home_slot = slot_id;
            blk.home_layer = l;
            blk.device = device;
            blk.bytes = layer_bytes;
            blk.generation = next_generation_++;
            blk.owned_vram = false;
            const uint32_t bid = static_cast<uint32_t>(blocks_.size());
            blocks_.push_back(blk);
            entry.home_blocks[static_cast<size_t>(l)] = bid;
            entry.layer_blocks[static_cast<size_t>(l)] = bid;
        }
    } else {
        std::vector<uint32_t> acquired;
        acquired.reserve(static_cast<size_t>(n_layers));
        for (int32_t l = 0; l < n_layers; ++l) {
            const uint32_t bid = acquire_snapshot_block_locked(device, layer_bytes);
            if (bid == 0u) {
                for (uint32_t b : acquired) return_snapshot_block_locked(b);
                return false;
            }
            acquired.push_back(bid);
        }
        for (int32_t l = 0; l < n_layers; ++l) {
            const uint32_t bid = acquired[static_cast<size_t>(l)];
            blocks_[bid].refcount = 1u;
            entry.layer_blocks[static_cast<size_t>(l)] = bid;
        }
    }

    slots_.emplace(slot_id, std::move(entry));
    return true;
}

bool GdnCowForkPool::register_pool_slot(int32_t slot_id, int32_t n_layers, uint64_t layer_bytes,
                                        int32_t device) noexcept {
    return register_slot(slot_id, nullptr, n_layers, layer_bytes, device, /*pinned_home=*/false);
}

bool GdnCowForkPool::fork_session(int32_t src_slot, int32_t dst_slot, void* stream) noexcept {
    if (src_slot == dst_slot) return true;
    std::lock_guard<std::mutex> lk(mu_);

    if (backend_.is_capturing && backend_.is_capturing(stream)) {
        ++stats_.capture_blocked;
        return false;
    }

    auto src_it = slots_.find(src_slot);
    auto dst_it = slots_.find(dst_slot);
    if (src_it == slots_.end() || dst_it == slots_.end()) return false;

    SlotEntry& src = src_it->second;
    SlotEntry& dst = dst_it->second;
    if (src.device != dst.device || src.n_layers != dst.n_layers || src.layer_bytes != dst.layer_bytes) {
        return false;
    }

    // Validate all source block handles BEFORE mutating any layer or touching ReplaySSM.
    for (int32_t l = 0; l < src.n_layers; ++l) {
        const uint32_t src_bid = src.layer_blocks[static_cast<size_t>(l)];
        if (src_bid == 0u || src_bid >= blocks_.size()) return false;
    }

    // Flush source ReplaySSM ring into physical S_0 BEFORE sharing so forked children observe exact
    // committed state; invalidate destination ReplaySSM ring so stale ring entries never leak across fork.
    if (src.home_base != nullptr && backend_.flush_replay_ssm) {
        backend_.flush_replay_ssm(src.home_base, stream);
        ++stats_.replay_ssm_flushes;
    }
    if (dst.home_base != nullptr && backend_.invalidate_replay_ssm) {
        backend_.invalidate_replay_ssm(dst.home_base, stream);
        ++stats_.replay_ssm_invalidations;
    }

    // O(1) per-layer pointer/refcount bump (0 bytes copied, 0 GPU launches).
    // Increment src refcounts BEFORE decrementing dst refcounts to preserve ping-pong fork safety.
    for (int32_t l = 0; l < src.n_layers; ++l) {
        const uint32_t src_bid = src.layer_blocks[static_cast<size_t>(l)];
        const uint32_t dst_old_bid = dst.layer_blocks[static_cast<size_t>(l)];
        if (src_bid == dst_old_bid) continue;
        ++blocks_[src_bid].refcount;
        dst.layer_blocks[static_cast<size_t>(l)] = src_bid;
        release_block_ref_locked(dst_old_bid);
    }

    ++stats_.forks_total;
    return true;
}

bool GdnCowForkPool::materialize_layers_locked(SlotEntry& slot, int32_t layer_begin, int32_t layer_end,
                                               bool detach_only, void* stream) noexcept {
    if (layer_begin < 0 || layer_end > slot.n_layers || layer_begin >= layer_end) return false;

    // Step 1: O(1) read-only check — if every requested layer is already exclusive (& resident in home if pinned),
    // return immediately with ZERO copies and ZERO capture interference.
    bool needs_work = false;
    for (int32_t l = layer_begin; l < layer_end; ++l) {
        const uint32_t cur_bid = slot.layer_blocks[static_cast<size_t>(l)];
        if (cur_bid == 0u || cur_bid >= blocks_.size()) {
            needs_work = true;
            break;
        }
        const bool exclusive = (blocks_[cur_bid].refcount == 1u);
        const bool in_home = !slot.pinned_home || (cur_bid == slot.home_blocks[static_cast<size_t>(l)]);
        if (!exclusive || !in_home) {
            needs_work = true;
            break;
        }
    }
    if (!needs_work) {
        ++stats_.fast_writable_hits;
        return true;
    }

    // Step 2: Strict CUDA Graph capture guard — NEVER allocate/mutate refcounts or launch COW copies inside capture.
    if (backend_.is_capturing && backend_.is_capturing(stream)) {
        ++stats_.capture_blocked;
        return false;
    }

    // Step 3: Build transactional 2-stage copy & rebind plan (stage 1 evacuates any readers of target home
    // blocks; stage 2 copies shared source blocks into this slot's exclusive target blocks).
    std::vector<CopyOp> stage1_copies;
    std::vector<RebindOp> stage1_rebinds;
    std::vector<CopyOp> stage2_copies;
    std::vector<RebindOp> stage2_rebinds;
    std::vector<uint32_t> acquired_snaps;
    std::vector<float*> stage1_replay_inval;
    std::vector<float*> replay_inval;
    uint64_t plan_promotions = 0;
    uint64_t plan_direct_evacs = 0;
    uint64_t plan_detach_zero = 0;

    auto rollback_snaps = [&]() {
        for (uint32_t sb : acquired_snaps) {
            return_snapshot_block_locked(sb);
        }
    };

    for (int32_t l = layer_begin; l < layer_end; ++l) {
        const uint32_t cur_bid = slot.layer_blocks[static_cast<size_t>(l)];
        if (slot.pinned_home) {
            const uint32_t home_bid = slot.home_blocks[static_cast<size_t>(l)];
            if (cur_bid == home_bid) {
                if (blocks_[home_bid].refcount <= 1u) continue;
                // Parent holds its own home block while other children still share it: evacuate children first.
                if (!plan_evacuate_block_locked(home_bid, slot.slot_id, l, slot.device, slot.layer_bytes,
                                                stage1_copies, stage1_rebinds, acquired_snaps, stage1_replay_inval,
                                                plan_promotions, plan_direct_evacs)) {
                    rollback_snaps();
                    return false;
                }
            } else {
                // Forked child currently pointing to foreign block (or detached cur_bid == 0).
                // First evacuate any third party still referencing this slot's home_bid (rare transitive case).
                if (blocks_[home_bid].refcount > 0u) {
                    if (!plan_evacuate_block_locked(home_bid, slot.slot_id, l, slot.device, slot.layer_bytes,
                                                    stage1_copies, stage1_rebinds, acquired_snaps, stage1_replay_inval,
                                                    plan_promotions, plan_direct_evacs)) {
                        rollback_snaps();
                        return false;
                    }
                }
                if (detach_only || cur_bid == 0u) {
                    ++plan_detach_zero;
                } else {
                    stage2_copies.push_back(CopyOp{cur_bid, home_bid, slot.layer_bytes});
                }
                stage2_rebinds.push_back(RebindOp{slot.slot_id, l, cur_bid, home_bid});
                if (slot.home_base != nullptr) replay_inval.push_back(slot.home_base);
            }
        } else {
            // Pure pool-block mode (pinned_home == false): allocate fresh block when refcount > 1 or unmapped.
            if (cur_bid != 0u && blocks_[cur_bid].refcount == 1u) continue;
            const uint32_t new_bid = acquire_snapshot_block_locked(slot.device, slot.layer_bytes);
            if (new_bid == 0u) {
                rollback_snaps();
                return false;
            }
            acquired_snaps.push_back(new_bid);
            if (detach_only || cur_bid == 0u) {
                ++plan_detach_zero;
            } else {
                stage2_copies.push_back(CopyOp{cur_bid, new_bid, slot.layer_bytes});
            }
            stage2_rebinds.push_back(RebindOp{slot.slot_id, l, cur_bid, new_bid});
        }
    }

    // Step 4: Execute GPU copies BEFORE mutating handle table so launch errors leave metadata 100% intact.
    if (!execute_copy_stage_locked(slot.device, stage1_copies, stream)) {
        rollback_snaps();
        return false;
    }
    if (!execute_copy_stage_locked(slot.device, stage2_copies, stream)) {
        // Stage 1 already wrote to its targets cleanly; if stage 2 failed, still commit stage 1 so no
        // acquired snapshot leaks, and fail without committing stage 2.
        if (!stage1_rebinds.empty()) {
            apply_rebinds_locked(stage1_rebinds);
        }
        if (backend_.invalidate_replay_ssm && !stage1_replay_inval.empty()) {
            std::unordered_set<float*> unique_s1(stage1_replay_inval.begin(), stage1_replay_inval.end());
            for (float* base : unique_s1) {
                backend_.invalidate_replay_ssm(base, stream);
                ++stats_.replay_ssm_invalidations;
            }
        }
        // Return any unused snaps from stage 2 (refcount == 0).
        for (uint32_t sb : acquired_snaps) {
            if (blocks_[sb].refcount == 0u) return_snapshot_block_locked(sb);
        }
        return false;
    }

    // Step 5: Commit refcounts & layer bindings atomically.
    if (!stage1_rebinds.empty()) apply_rebinds_locked(stage1_rebinds);
    if (!stage2_rebinds.empty()) apply_rebinds_locked(stage2_rebinds);

    // Step 6: Invalidate ReplaySSM rings on all slots whose physical state moved / reset.
    if (backend_.invalidate_replay_ssm && (!stage1_replay_inval.empty() || !replay_inval.empty() || detach_only)) {
        std::unordered_set<float*> unique_bases(stage1_replay_inval.begin(), stage1_replay_inval.end());
        unique_bases.insert(replay_inval.begin(), replay_inval.end());
        if (detach_only && slot.home_base != nullptr) unique_bases.insert(slot.home_base);
        for (float* base : unique_bases) {
            backend_.invalidate_replay_ssm(base, stream);
            ++stats_.replay_ssm_invalidations;
        }
    }

    if (!stage1_copies.empty() || !stage2_copies.empty()) {
        ++stats_.cow_materializations;
    }
    stats_.parent_promotions += plan_promotions;
    stats_.direct_evacuations += plan_direct_evacs;
    stats_.detach_zero_copies += plan_detach_zero;
    return true;
}

bool GdnCowForkPool::ensure_writable(int32_t slot_id, int32_t layer, void* stream) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    if (layer < 0 || layer >= it->second.n_layers) return false;
    return materialize_layers_locked(it->second, layer, layer + 1, /*detach_only=*/false, stream);
}

bool GdnCowForkPool::ensure_all_writable(int32_t slot_id, void* stream) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    return materialize_layers_locked(it->second, 0, it->second.n_layers, /*detach_only=*/false, stream);
}

bool GdnCowForkPool::detach_for_overwrite(int32_t slot_id, void* stream) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    return materialize_layers_locked(it->second, 0, it->second.n_layers, /*detach_only=*/true, stream);
}

bool GdnCowForkPool::release_slot(int32_t slot_id, void* stream) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    SlotEntry& slot = it->second;

    if (slot.home_base != nullptr && backend_.invalidate_replay_ssm) {
        if (!(backend_.is_capturing && backend_.is_capturing(stream))) {
            backend_.invalidate_replay_ssm(slot.home_base, stream);
            ++stats_.replay_ssm_invalidations;
        }
    }

    for (int32_t l = 0; l < slot.n_layers; ++l) {
        const uint32_t old_bid = slot.layer_blocks[static_cast<size_t>(l)];
        slot.layer_blocks[static_cast<size_t>(l)] = 0u;
        release_block_ref_locked(old_bid);
    }
    ++stats_.slot_releases;
    return true;
}

bool GdnCowForkPool::unregister_slot(int32_t slot_id, void* stream) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    SlotEntry& slot = it->second;

    // Transactional evacuation: plan and execute evacuation of all OTHER slots pointing into
    // `slot.home_blocks[l]` BEFORE mutating `slot.layer_blocks` or releasing `slot`'s own refs,
    // so any planning/copy failure leaves `slot` 100% intact and returns false cleanly.
    bool evacuated_any = false;
    std::vector<CopyOp> copies;
    std::vector<RebindOp> rebinds;
    std::vector<uint32_t> acquired_snaps;
    std::vector<float*> stage1_replay_inval;
    std::vector<float*> replay_inval;
    uint64_t promos = 0, direct = 0;
    if (slot.pinned_home) {
        for (int32_t l = 0; l < slot.n_layers; ++l) {
            const uint32_t hbid = slot.home_blocks[static_cast<size_t>(l)];
            if (hbid == 0u || hbid >= blocks_.size()) continue;
            const uint32_t self_ref = (slot.layer_blocks[static_cast<size_t>(l)] == hbid) ? 1u : 0u;
            if (blocks_[hbid].refcount > self_ref) {
                if (!plan_evacuate_block_locked(hbid, slot.slot_id, l, slot.device, slot.layer_bytes,
                                                copies, rebinds, acquired_snaps, replay_inval, promos, direct)) {
                    for (uint32_t sb : acquired_snaps) return_snapshot_block_locked(sb);
                    return false;
                }
            }
        }
        if (!copies.empty()) {
            if (!execute_copy_stage_locked(slot.device, copies, stream)) {
                for (uint32_t sb : acquired_snaps) return_snapshot_block_locked(sb);
                return false;
            }
            evacuated_any = true;
        }
    }

    // Commit phase (infallible): release this slot's own logical references, apply rebinds, and tear down home blocks.
    for (int32_t l = 0; l < slot.n_layers; ++l) {
        const uint32_t old_bid = slot.layer_blocks[static_cast<size_t>(l)];
        slot.layer_blocks[static_cast<size_t>(l)] = 0u;
        release_block_ref_locked(old_bid);
    }

    if (slot.pinned_home) {
        if (!rebinds.empty()) {
            apply_rebinds_locked(rebinds);
        }
        if (backend_.invalidate_replay_ssm && !replay_inval.empty()) {
            std::unordered_set<float*> unique_bases(replay_inval.begin(), replay_inval.end());
            for (float* base : unique_bases) {
                backend_.invalidate_replay_ssm(base, stream);
                ++stats_.replay_ssm_invalidations;
            }
        }
        stats_.parent_promotions += promos;
        stats_.direct_evacuations += direct;

        // Ensure all evacuation kernels finish reading `home_base` before caller invokes cudaFree.
        if (evacuated_any && backend_.sync_stream) {
            (void) backend_.sync_stream(slot.device, stream);
        }

        for (uint32_t hbid : slot.home_blocks) {
            if (hbid != 0u && hbid < blocks_.size()) {
                if (blocks_[hbid].ready_event != nullptr && backend_.destroy_event) {
                    backend_.destroy_event(blocks_[hbid].device, blocks_[hbid].ready_event);
                    blocks_[hbid].ready_event = nullptr;
                }
                blocks_[hbid].ptr = nullptr;
                blocks_[hbid].home_slot = -1;
            }
        }
    }

    if (slot.home_base != nullptr && backend_.release_replay_ssm) {
        backend_.release_replay_ssm(slot.home_base);
    }

    slots_.erase(it);
    ++stats_.slot_unregisters;
    return true;
}

size_t GdnCowForkPool::trim_free_snapshots() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (backend_.sync_stream) {
        std::unordered_set<int32_t> synced_devs;
        for (const auto& kv : free_blocks_) {
            for (uint32_t bid : kv.second) {
                if (bid == 0u || bid >= blocks_.size()) continue;
                const GdnCowPhysicalBlock& blk = blocks_[bid];
                if (blk.owned_vram && blk.refcount == 0u && blk.ptr != nullptr &&
                    synced_devs.insert(blk.device).second) {
                    (void) backend_.sync_stream(blk.device, /*stream=*/nullptr);
                }
            }
        }
    }
    size_t freed = 0;
    for (auto& kv : free_blocks_) {
        for (uint32_t bid : kv.second) {
            if (bid == 0u || bid >= blocks_.size()) continue;
            GdnCowPhysicalBlock& blk = blocks_[bid];
            if (blk.owned_vram && blk.refcount == 0u && blk.ptr != nullptr) {
                if (blk.ready_event != nullptr && backend_.destroy_event) {
                    backend_.destroy_event(blk.device, blk.ready_event);
                    blk.ready_event = nullptr;
                }
                if (backend_.free_block) {
                    backend_.free_block(blk.device, blk.ptr);
                }
                blk.ptr = nullptr;
                blk.owned_vram = false;
                if (allocated_snapshot_bytes_ >= blk.bytes) {
                    allocated_snapshot_bytes_ -= blk.bytes;
                } else {
                    allocated_snapshot_bytes_ = 0ull;
                }
                ++stats_.snapshot_blocks_freed;
                ++freed;
            }
        }
        kv.second.clear();
    }
    free_blocks_.clear();
    return freed;
}

void GdnCowForkPool::clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (backend_.sync_stream) {
        std::unordered_set<int32_t> synced_devs;
        for (size_t i = 1; i < blocks_.size(); ++i) {
            const GdnCowPhysicalBlock& blk = blocks_[i];
            if ((blk.ready_event != nullptr || (blk.owned_vram && blk.ptr != nullptr)) &&
                synced_devs.insert(blk.device).second) {
                (void) backend_.sync_stream(blk.device, /*stream=*/nullptr);
            }
        }
    }
    for (size_t i = 1; i < blocks_.size(); ++i) {
        GdnCowPhysicalBlock& blk = blocks_[i];
        if (blk.ready_event != nullptr && backend_.destroy_event) {
            backend_.destroy_event(blk.device, blk.ready_event);
            blk.ready_event = nullptr;
        }
        if (blk.owned_vram && blk.ptr != nullptr && backend_.free_block) {
            backend_.free_block(blk.device, blk.ptr);
            blk.ptr = nullptr;
            ++stats_.snapshot_blocks_freed;
        }
    }
    blocks_.clear();
    blocks_.emplace_back();  // null sentinel
    slots_.clear();
    free_blocks_.clear();
    allocated_snapshot_bytes_ = 0ull;
}

bool GdnCowForkPool::has_slot(int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return slots_.find(slot_id) != slots_.end();
}

void* GdnCowForkPool::resolve_layer_ptr(int32_t slot_id, int32_t layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end() || layer < 0 || layer >= it->second.n_layers) return nullptr;
    const uint32_t bid = it->second.layer_blocks[static_cast<size_t>(layer)];
    if (bid == 0u || bid >= blocks_.size()) return nullptr;
    return blocks_[bid].ptr;
}

uint32_t GdnCowForkPool::block_id_of(int32_t slot_id, int32_t layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end() || layer < 0 || layer >= it->second.n_layers) return 0u;
    return it->second.layer_blocks[static_cast<size_t>(layer)];
}

uint32_t GdnCowForkPool::refcount_of(int32_t slot_id, int32_t layer) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end() || layer < 0 || layer >= it->second.n_layers) return 0u;
    const uint32_t bid = it->second.layer_blocks[static_cast<size_t>(layer)];
    if (bid == 0u || bid >= blocks_.size()) return 0u;
    return blocks_[bid].refcount;
}

bool GdnCowForkPool::is_shared(int32_t slot_id, int32_t layer) const noexcept {
    return refcount_of(slot_id, layer) > 1u;
}

bool GdnCowForkPool::is_any_layer_shared(int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    for (uint32_t bid : it->second.layer_blocks) {
        if (bid != 0u && bid < blocks_.size() && blocks_[bid].refcount > 1u) return true;
    }
    return false;
}

size_t GdnCowForkPool::live_snapshot_blocks() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (size_t i = 1; i < blocks_.size(); ++i) {
        if (blocks_[i].owned_vram && blocks_[i].refcount > 0u) ++n;
    }
    return n;
}

size_t GdnCowForkPool::free_snapshot_blocks() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto& kv : free_blocks_) n += kv.second.size();
    return n;
}

uint64_t GdnCowForkPool::allocated_snapshot_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_snapshot_bytes_;
}

uint64_t GdnCowForkPool::total_live_refcounts() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t sum = 0ull;
    for (size_t i = 1; i < blocks_.size(); ++i) {
        sum += static_cast<uint64_t>(blocks_[i].refcount);
    }
    return sum;
}

GdnCowStats GdnCowForkPool::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

// =================================================================================================
// SessionState / generate.cpp Integration Hooks (compiled into strata_engine, disabled in standalone CPU test)
// =================================================================================================

#ifndef STRATA_GDN_COW_CPU_STANDALONE

namespace {

class GdnCowSessionRegistry {
  public:
    static GdnCowSessionRegistry& instance() {
        static GdnCowSessionRegistry reg;
        return reg;
    }

    int32_t get_or_register(float* gdn_base, int32_t n_layers, uint64_t layer_bytes, int32_t device) noexcept {
        if (gdn_base == nullptr || n_layers <= 0 || layer_bytes == 0ull) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = base_to_slot_.find(gdn_base);
        if (it != base_to_slot_.end()) {
            const int32_t sid = it->second;
            if (GdnCowForkPool::instance().register_slot(sid, gdn_base, n_layers, layer_bytes, device, true)) {
                return sid;
            }
            return -1;
        }
        const int32_t sid = next_slot_id_++;
        if (!GdnCowForkPool::instance().register_slot(sid, gdn_base, n_layers, layer_bytes, device, true)) {
            return -1;
        }
        base_to_slot_.emplace(gdn_base, sid);
        return sid;
    }

    int32_t find_slot(float* gdn_base) const noexcept {
        if (gdn_base == nullptr) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = base_to_slot_.find(gdn_base);
        return (it != base_to_slot_.end()) ? it->second : -1;
    }

    int32_t erase_slot(float* gdn_base) noexcept {
        if (gdn_base == nullptr) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = base_to_slot_.find(gdn_base);
        if (it == base_to_slot_.end()) return -1;
        const int32_t sid = it->second;
        base_to_slot_.erase(it);
        return sid;
    }

  private:
    mutable std::mutex mu_;
    std::unordered_map<float*, int32_t> base_to_slot_;
    int32_t next_slot_id_ = 1;
};

bool copy_small_d2d(void* dst, const void* src, size_t bytes, cudaStream_t cs, std::string& error) {
    if (bytes == 0u) return true;
    if (dst == nullptr || src == nullptr) {
        error = "gdn_cow_fork: missing non-GDN running-state buffer";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess) {
        error = std::string("gdn_cow_fork: metadata D2D copy failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

bool gdn_cow_try_checkpoint_copy_agx(const strata::core::SessionState& from,
                                     strata::core::SessionState& to,
                                     const std::vector<int32_t>& ids,
                                     const strata::core::ModelGeometry& g,
                                     std::string& error,
                                     bool queued,
                                     void* stream) {
    if (!env().gdn_cow_fork) {
        return strata::core::conversation_checkpoint_copy(from, to, ids, g, error, queued);
    }

    // Fall back cleanly to upstream copy for degenerate/elastic-unmapped/deferred/replay-GDN sessions.
    if (from.gdn_state == nullptr || to.gdn_state == nullptr || from.gdn_state == to.gdn_state ||
        from.gdn_alloc <= 0 || from.gdn_alloc != to.gdn_alloc ||
        from.gdn_defer != nullptr || to.gdn_defer != nullptr ||
        gdn_replay_ssm_or_state16_active_agx() ||
        !strata::core::session_gdn_elastic_is_mapped(from) ||
        !strata::core::session_gdn_elastic_is_mapped(to)) {
        return strata::core::conversation_checkpoint_copy(from, to, ids, g, error, queued);
    }

    strata::core::ConversationStateSizes zf{}, zt{};
    if (!strata::core::conversation_session_sizes(g, from, zf, error) ||
        !strata::core::conversation_session_sizes(g, to, zt, error)) {
        return false;
    }
    if (zf.gdn == 0u || zf.gdn != zt.gdn || zf.tail != zt.tail || zf.dead != zt.dead ||
        zf.block_pos != zt.block_pos || from.qsa_alloc != to.qsa_alloc ||
        (from.ple_hist != nullptr) != (to.ple_hist != nullptr)) {
        return strata::core::conversation_checkpoint_copy(from, to, ids, g, error, queued);
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return strata::core::conversation_checkpoint_copy(from, to, ids, g, error, queued);
    }

    const uint64_t layer_bytes = static_cast<uint64_t>(zf.gdn) / static_cast<uint64_t>(from.gdn_alloc);
    auto& reg = GdnCowSessionRegistry::instance();
    const int32_t src_sid = reg.get_or_register(from.gdn_state, static_cast<int32_t>(from.gdn_alloc), layer_bytes, dev);
    const int32_t dst_sid = reg.get_or_register(to.gdn_state, static_cast<int32_t>(to.gdn_alloc), layer_bytes, dev);
    if (src_sid < 0 || dst_sid < 0) {
        return strata::core::conversation_checkpoint_copy(from, to, ids, g, error, queued);
    }

    // O(1) instant GPU COW fork for all GDN layers on the caller's active stream (0 bytes copied, < 0.01 ms).
    if (!GdnCowForkPool::instance().fork_session(src_sid, dst_sid, stream)) {
        return strata::core::conversation_checkpoint_copy(from, to, ids, g, error, queued);
    }

    // Copy ONLY the tiny non-GDN running state (PLE conv hist + QSA indexer tail/dead/block_pos/pooled[row])
    // on conversation_detail::private_stream so it stays strictly FIFO-ordered with conversation_kv_copy()
    // even when !b.idx_pooled_shared and queued == true (eliminates cross-stream write race on idx_pooled[row]).
    const cudaStream_t ver_cs = static_cast<cudaStream_t>(stream);
    cudaStream_t meta_cs = ver_cs;
    cudaStream_t priv_cs = nullptr;
    if (strata::core::conversation_detail::private_stream(priv_cs) == cudaSuccess && priv_cs != nullptr) {
        meta_cs = priv_cs;
        if (ver_cs != meta_cs) {
            cudaEvent_t fence = nullptr;
            if (cudaEventCreateWithFlags(&fence, cudaEventDisableTiming) == cudaSuccess) {
                bool wait_ok = false;
                if (cudaEventRecord(fence, ver_cs) == cudaSuccess &&
                    cudaStreamWaitEvent(meta_cs, fence, 0u) == cudaSuccess) {
                    wait_ok = true;
                } else {
                    (void) cudaGetLastError();
                }
                (void) cudaEventDestroy(fence);
                if (!wait_ok && cudaStreamSynchronize(ver_cs) != cudaSuccess) {
                    error = std::string("gdn_cow_fork: fence sync failed: ") +
                            cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else {
                (void) cudaGetLastError();
                if (cudaStreamSynchronize(ver_cs) != cudaSuccess) {
                    error = std::string("gdn_cow_fork: fallback sync failed: ") +
                            cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
    }
    if (from.ple_hist != nullptr && !copy_small_d2d(to.ple_hist, from.ple_hist, zf.ple, meta_cs, error)) {
        return false;
    }
    const size_t n_qsa = static_cast<size_t>(std::max<int64_t>(from.qsa_alloc, 0));
    const size_t idx_block = static_cast<size_t>(strata::kernels::qsa_real_shapes().idx_block);
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& a = from.qsa_states[static_cast<size_t>(from.qsa_ord0) + j];
        const auto& b = to.qsa_states[static_cast<size_t>(to.qsa_ord0) + j];
        if (!copy_small_d2d(b.idx_tail, a.idx_tail, zf.tail, meta_cs, error) ||
            !copy_small_d2d(b.idx_dead, a.idx_dead, zf.dead, meta_cs, error) ||
            !copy_small_d2d(b.idx_block_pos, a.idx_block_pos, zf.block_pos, meta_cs, error)) {
            return false;
        }
        if (!ids.empty() && !b.idx_pooled_shared) {
            const size_t row = ids.size() / idx_block;
            const bool zs_wrote = qsa_indexer_tc_write_inplace_dead_row_agx(
                b.idx_pooled, static_cast<int64_t>(row), a.idx_dead, false, meta_cs, false);
            if (!zs_wrote) {
                if (qsa_indexer_tc_pooled_row_bytes_for_ptr_agx(b.idx_pooled, zf.dead) != zf.dead) {
                    error = "gdn_cow_fork: zero-shadow dead-row write failed";
                    return false;
                }
                if (!copy_small_d2d(b.idx_pooled + row * static_cast<size_t>(g.idx_key_dim), a.idx_dead, zf.dead, meta_cs, error)) {
                    return false;
                }
                qsa_indexer_tc_resync_pooled_agx(b.idx_pooled, static_cast<int64_t>(row), 1, meta_cs, false);
                if (b.idx_pooled_q8 != nullptr && b.idx_pooled_q8_meta != nullptr) {
                    strata::kernels::e12_decode_quantize_pooled_rows(
                        b.idx_pooled, b.idx_pooled_q8, b.idx_pooled_q8_meta, static_cast<int64_t>(row), 1, meta_cs);
                }
            }
        }
    }
    if (!queued) {
        const cudaError_t se = cudaStreamSynchronize(meta_cs);
        if (se != cudaSuccess) {
            error = std::string("gdn_cow_fork: metadata sync failed: ") + cudaGetErrorString(se);
            return false;
        }
        if (ver_cs != meta_cs) {
            const cudaError_t se2 = cudaStreamSynchronize(ver_cs);
            if (se2 != cudaSuccess) {
                error = std::string("gdn_cow_fork: stream sync failed: ") + cudaGetErrorString(se2);
                return false;
            }
        }
    }
    const size_t tokens = ids.size();
    to.ple_prev[0] = tokens >= 2u ? ids[tokens - 2u] : -1;
    to.ple_prev[1] = tokens >= 1u ? ids[tokens - 1u] : -1;
    return true;
}

bool session_gdn_cow_ensure_all_writable_agx(float* gdn_state_base, void* stream) noexcept {
    if (!env().gdn_cow_fork || gdn_state_base == nullptr) return true;
    const int32_t sid = GdnCowSessionRegistry::instance().find_slot(gdn_state_base);
    if (sid < 0) return true;
    return GdnCowForkPool::instance().ensure_all_writable(sid, stream);
}

bool session_gdn_cow_ensure_writable_layer_agx(float* gdn_state_base, int64_t local_layer, void* stream) noexcept {
    (void) local_layer;
    if (!env().gdn_cow_fork || gdn_state_base == nullptr) return true;
    const int32_t sid = GdnCowSessionRegistry::instance().find_slot(gdn_state_base);
    if (sid < 0) return true;
    // On first write to a pinned-home Strata session (e.g. layer 0 of Prefill), materialize ALL shared layers
    // in ONE single-launch uint4 kernel so layers 1..29 hit the O(1) zero-copy fast path.
    return GdnCowForkPool::instance().ensure_all_writable(sid, stream);
}

bool session_gdn_cow_detach_overwrite_agx(float* gdn_state_base, void* stream) noexcept {
    if (!env().gdn_cow_fork || gdn_state_base == nullptr) return true;
    const int32_t sid = GdnCowSessionRegistry::instance().find_slot(gdn_state_base);
    if (sid < 0) return true;
    return GdnCowForkPool::instance().detach_for_overwrite(sid, stream);
}

void session_gdn_cow_release_slot_agx(float* gdn_state_base, void* stream) noexcept {
    if (!env().gdn_cow_fork || gdn_state_base == nullptr) return;
    const int32_t sid = GdnCowSessionRegistry::instance().find_slot(gdn_state_base);
    if (sid < 0) return;
    (void) GdnCowForkPool::instance().release_slot(sid, stream);
}

void session_gdn_cow_unregister_agx(float* gdn_state_base) noexcept {
    if (gdn_state_base == nullptr) return;
    const int32_t sid = GdnCowSessionRegistry::instance().erase_slot(gdn_state_base);
    if (sid < 0) return;
    (void) GdnCowForkPool::instance().unregister_slot(sid, /*stream=*/nullptr);
}

#endif  // !STRATA_GDN_COW_CPU_STANDALONE

}  // namespace strata::agx
