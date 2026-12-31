// src/agx/program/generate_badmit_agx.cpp - BADMIT concurrency prefill cap & zero-drain warm-delta async restore.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/device.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

namespace strata::agx {
namespace {

constexpr int kPbMaxSlots = 64;
constexpr int kPbMaxStages = 8;

struct PbSlotCommitEvents {
    std::mutex mu;
    std::array<std::array<cudaEvent_t, kPbMaxStages>, kPbMaxSlots> ev{};
    std::array<std::array<int, kPbMaxStages>, kPbMaxSlots> dev{};
    std::array<std::array<bool, kPbMaxStages>, kPbMaxSlots> recorded{};

    PbSlotCommitEvents() noexcept {
        for (auto& row : dev) row.fill(-1);
    }

    // Anti-Xid teardown invariant: NEVER invoke CUDA runtime APIs (`cudaSetDevice`,
    // `cudaEventDestroy`) from a static destructor during `__cxa_finalize`, when cudart
    // may already be unloading (`cudaErrorCudartUnloading` / exit Xid hazard).
    // Like ZsRegistry, events are intentionally leak-safe on process exit (or released
    // explicitly via `warm_piggyback_reset_commit_events_agx()` before shutdown).
    ~PbSlotCommitEvents() noexcept = default;
};

PbSlotCommitEvents& pb_commit_events() noexcept {
    static PbSlotCommitEvents g{};
    return g;
}

void record_commit_ev_locked(PbSlotCommitEvents& st, int slot, int stage_idx, int device, void* stream) noexcept {
    if (stream == nullptr) {
        st.recorded[slot][stage_idx] = false;
        return;
    }
    const strata::core::OnDevice on(device);
    cudaEvent_t& e = st.ev[slot][stage_idx];
    if (e != nullptr && st.dev[slot][stage_idx] != device) {
        // Fail closed if stage device mapping ever changes mid-process.
        st.recorded[slot][stage_idx] = false;
        return;
    }
    if (e == nullptr) {
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            e = nullptr;
            st.recorded[slot][stage_idx] = false;
            (void) cudaGetLastError();
            return;
        }
        st.dev[slot][stage_idx] = device;
    }
    if (cudaEventRecord(e, static_cast<cudaStream_t>(stream)) == cudaSuccess) {
        st.recorded[slot][stage_idx] = true;
    } else {
        st.recorded[slot][stage_idx] = false;
        (void) cudaGetLastError();
    }
}

bool pb_commit_tracking_enabled() noexcept {
    if (env().badmit_piggyback_warm || (env().slot_read_cold && env().slot_read_cold_nodrain) ||
        pp_micro_green_enabled_agx()) {
        return true;
    }
    const char* cg = std::getenv("STRATA_BADMIT_CONC_GREEN");
    return cg != nullptr && std::atoi(cg) != 0;
}

bool badmit_conc_allow_warm_ckpt_enabled() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_CONC_ALLOW_WARM_CKPT");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

}  // namespace

void warm_piggyback_record_commit_ev_agx(int slot, int stage_idx, int device, void* stream) noexcept {
    if (!pb_commit_tracking_enabled()) return;
    if (slot < 0 || slot >= kPbMaxSlots || stage_idx < 0 || stage_idx >= kPbMaxStages) return;
    auto& st = pb_commit_events();
    std::lock_guard<std::mutex> lk(st.mu);
    record_commit_ev_locked(st, slot, stage_idx, device, stream);
}

void warm_piggyback_record_commit_stage_agx(const int* rows, int S, int stage_idx, int device, void* stream) noexcept {
    if (!pb_commit_tracking_enabled() || rows == nullptr || S <= 0) return;
    if (stage_idx < 0 || stage_idx >= kPbMaxStages) return;
    uint64_t seen_mask = 0;
    auto& st = pb_commit_events();
    std::lock_guard<std::mutex> lk(st.mu);
    for (int t = 0; t < S; ++t) {
        const int slot = rows[t];
        if (slot < 0 || slot >= kPbMaxSlots) continue;
        const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot);
        if ((seen_mask & bit) != 0) continue;
        seen_mask |= bit;
        if (stage_idx == 0) {
            // Invalidate downstream stage flags so a partial forced window can never inherit
            // stale completed commit events from an earlier turn.
            for (int k = 1; k < kPbMaxStages; ++k) {
                st.recorded[slot][k] = false;
            }
        }
        record_commit_ev_locked(st, slot, stage_idx, device, stream);
    }
}

void warm_piggyback_invalidate_slot_commit_ev_agx(int slot) noexcept {
    if (slot < 0 || slot >= kPbMaxSlots) return;
    auto& st = pb_commit_events();
    std::lock_guard<std::mutex> lk(st.mu);
    st.recorded[slot].fill(false);
}

void warm_piggyback_reset_commit_events_agx() noexcept {
    auto& st = pb_commit_events();
    std::lock_guard<std::mutex> lk(st.mu);
    for (int b = 0; b < kPbMaxSlots; ++b) {
        for (int k = 0; k < kPbMaxStages; ++k) {
            st.recorded[b][k] = false;
            if (st.ev[b][k] != nullptr) {
                const strata::core::OnDevice on(st.dev[b][k] >= 0 ? st.dev[b][k] : strata::core::primary_device());
                (void) cudaEventDestroy(st.ev[b][k]);
                st.ev[b][k] = nullptr;
                st.dev[b][k] = -1;
            }
        }
    }
    (void) cudaGetLastError();
}

bool warm_piggyback_slot_commit_ready_agx(int slot, int n_pipe) noexcept {
    if (!pb_commit_tracking_enabled()) return false;
    if (slot < 0 || slot >= kPbMaxSlots || n_pipe <= 0 || n_pipe > kPbMaxStages) return false;
    auto& st = pb_commit_events();
    std::lock_guard<std::mutex> lk(st.mu);
    for (int k = 0; k < n_pipe; ++k) {
        if (!st.recorded[slot][k] || st.ev[slot][k] == nullptr) return false;
        const strata::core::OnDevice on(st.dev[slot][k] >= 0 ? st.dev[slot][k] : strata::core::primary_device());
        const cudaError_t q = cudaEventQuery(st.ev[slot][k]);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

int badmit_effective_max_agx(int batch_admit_max) noexcept {
    const int base = std::max(1, batch_admit_max);
    const char* pc = std::getenv("STRATA_PF_PACKED_CONVEYOR");
    const bool wide_pack = (pc != nullptr && pc[0] != '\0' && pc[0] != '0') || pp_micro_green_enabled_agx();
    if (!env().badmit_conc_prefill || wide_pack || env().contig_snapshot_clone) return base;
    const int cap = env().badmit_cold_cap;
    return (cap > 0) ? std::min(base, cap) : base;
}

int warm_piggyback_restore_ckpt_async_agx(
    const strata::core::ConversationCheckpoint& ckpt,
    strata::core::SessionState& ss,
    const strata::core::ModelGeometry& g,
    void* vk_stream,
    std::string& err) noexcept {
    if ((!env().badmit_piggyback_warm && !pp_micro_green_enabled_agx() &&
         !badmit_conc_allow_warm_ckpt_enabled()) ||
        vk_stream == nullptr) {
        return 0;
    }

    // Forbid async H2D checkpoint restore while `vk_stream` is actively capturing a CUDA Graph
    // (zero cross-context / non-capturable host-buffer capture hazards; zero cudaDeviceSynchronize).
    const cudaStream_t cs = static_cast<cudaStream_t>(vk_stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return 0;
    }

    // Fail-closed guards: non-ring VRAM-slot checkpoints (`ckpt.dev_tag != 0 && !park_per_device_ring`),
    // compressed GDN blobs, deferred GDN heads, GDN CoW fork, or non-DeltaLog ReplaySSM/State16 sidecar rings
    // defer cleanly to stock synchronous restore. When `park_per_device_ring` is active, `conversation_checkpoint_join`
    // below joins the background D2H into `cgdn` before staging async H2D.
    // DeltaLog Split-4 & In-Place Zero-Shadow (144 B INT8 / 256 B FP16) ARE supported asynchronously below.
    if ((ckpt.dev_tag != 0 && !env().park_per_device_ring) || ckpt.gdn_l2_compressed ||
        ss.gdn_defer != nullptr || env().gdn_cow_fork ||
        (gdn_replay_ssm_or_state16_active_agx() && !gdn_deltalog_split4_enabled_agx())) {
        return 0;
    }

    const auto& cgdn       = ckpt.shared_payload ? ckpt.shared_payload->gdn       : ckpt.gdn;
    const auto& cple       = ckpt.shared_payload ? ckpt.shared_payload->ple       : ckpt.ple;
    const auto& ctails     = ckpt.shared_payload ? ckpt.shared_payload->tails     : ckpt.tails;
    const auto& cdead      = ckpt.shared_payload ? ckpt.shared_payload->dead      : ckpt.dead;
    const auto& cblock_pos = ckpt.shared_payload ? ckpt.shared_payload->block_pos : ckpt.block_pos;

    if (!strata::core::conversation_checkpoint_validate(ckpt, ss, g, err)) return -1;
    strata::core::ConversationStateSizes z{};
    if (!strata::core::conversation_session_sizes(g, ss, z, err)) return -1;
    if (cgdn.size() != z.gdn) return 0;

    const size_t n_qsa = static_cast<size_t>(std::max<int64_t>(ss.qsa_alloc, 0));
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& st = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j];
        if ((st.idx_pooled_q8 != nullptr && st.idx_pooled_q8_meta != nullptr) ||
            st.idx_pooled_f16) {
            return 0;  // Fail closed to stock restore when E12/FP16-non-ZS pooled layout requires resync.
        }
    }

    // Join any background async checkpoint save writing into `cgdn` before staging H2D.
    (void) strata::core::conversation_checkpoint_join(cgdn.data());

    auto h2d = [&](void* dst, const void* src, size_t bytes) -> bool {
        if (bytes == 0) return true;
        if (dst == nullptr || src == nullptr) {
            err = "warm_piggyback_restore_ckpt_async: null buffer";
            return false;
        }
        const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs);
        if (e != cudaSuccess) {
            err = std::string("warm_piggyback_restore_ckpt_async: ") + cudaGetErrorString(e);
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };

    if (!h2d(ss.gdn_state, cgdn.data(), cgdn.size())) return -1;
    if (gdn_deltalog_split4_enabled_agx() && ss.gdn_state != nullptr) {
        // Clear any stale DeltaLog ring entries on vk_stream after restoring canonical checkpoint gdn_state.
        session_reset_gdn_deltalog_noalloc_agx(ss.gdn_state, vk_stream);
    }
    if (!h2d(ss.ple_hist, cple.data(), cple.size())) return -1;

    const int64_t idx_blk = std::max<int64_t>(1, strata::kernels::qsa_real_shapes().idx_block);
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& st = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j];
        if (z.tail > 0 && !h2d(st.idx_tail, ctails.data() + j * z.tail, z.tail)) return -1;
        if (z.dead > 0 && !h2d(st.idx_dead, cdead.data() + j * z.dead, z.dead)) return -1;
        if (z.block_pos > 0 && !h2d(st.idx_block_pos, cblock_pos.data() + j * z.block_pos, z.block_pos)) return -1;
        if (!ckpt.ids.empty() && !st.idx_pooled_shared) {
            const size_t row = ckpt.ids.size() / static_cast<size_t>(idx_blk);
            if (qsa_indexer_tc_snapshot_tag_agx(st.idx_pooled) != 0) {
                // In-Place Zero-Shadow (144 B INT8 / 256 B FP16):
                // Skip raw 512 B FP32 H2D (which would overwrite ~3.55 rows) and quantize directly
                // from `st.idx_dead` (already queued on `vk_stream` above) with 0 mutexes & 0 syncs.
                if (!qsa_indexer_tc_write_inplace_dead_row_agx(
                        st.idx_pooled, static_cast<int64_t>(row), st.idx_dead,
                        /*src_is_host=*/false, vk_stream, /*sync_stream=*/false)) {
                    err = "warm_piggyback_restore_ckpt_async: zero-shadow dead-row quantize failed";
                    return -1;
                }
            } else if (z.dead > 0) {
                if (st.idx_pooled == nullptr || cdead.data() == nullptr) {
                    err = "warm_piggyback_restore_ckpt_async: null pooled indexer buffer";
                    return -1;
                }
                if (!h2d(st.idx_pooled + row * static_cast<size_t>(g.idx_key_dim),
                         cdead.data() + j * z.dead, z.dead)) {
                    return -1;
                }
                qsa_indexer_tc_resync_pooled_agx(st.idx_pooled, static_cast<int64_t>(row), 1, vk_stream, false);
            }
        }
    }

    const size_t tokens = ckpt.ids.size();
    ss.ple_prev[0] = (tokens >= 2) ? ckpt.ids[tokens - 2] : -1;
    ss.ple_prev[1] = (tokens >= 1) ? ckpt.ids[tokens - 1] : -1;
    return 1;
}

}  // namespace strata::agx
