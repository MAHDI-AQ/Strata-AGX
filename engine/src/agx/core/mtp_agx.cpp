// src/agx/core/mtp_agx.cpp - Multi-Pool (2/3/4-Pool) Group-Distributed MTP, Per-Pair BAR1-P2P &
// Async Pinned Host-Bounce, Packed WideLaunchBundle PoolWorkers[4], and cross-device staging helpers.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/mtp_group_dist.hpp"
#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/x570_asymmetric_hop.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/device.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/spec/window_rule.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::agx {

struct MtpDrafterExt {
    GroupDistMtpPlan plan{};
    MtpMergedPassState* merged = nullptr;
    ~MtpDrafterExt() { destroy_mtp_merged_state(merged); merged = nullptr; }
};

template <>
void ExtDeleter<MtpDrafterExt>::operator()(MtpDrafterExt* p) const noexcept {
    delete p;
}

MtpMergedPassState*& mtp_ext_merged_state_agx(ExtPtr<MtpDrafterExt>& ext) {
    if (!ext) ext.reset(new MtpDrafterExt());
    return ext->merged;
}

MtpMergedPassState* mtp_ext_merged_state_peek_agx(const ExtPtr<MtpDrafterExt>& ext) noexcept {
    return ext ? ext->merged : nullptr;
}

bool mtp_native_embed_in_vram_agx() noexcept {
    const strata::core::NativeEmbed* ne = strata::core::native_embed();
    return ne != nullptr && ne->in_vram();
}

int mtp_native_head_device_agx(const strata::core::NativeHead* head) noexcept {
    return (head != nullptr) ? head->device() : -1;
}

bool mtp_stream_wait_event_agx(int device, void* stream, void* event) noexcept {
    if (stream == nullptr || event == nullptr) return false;
    const strata::core::OnDevice on_dev(device);
    return cudaStreamWaitEvent(static_cast<cudaStream_t>(stream),
                               static_cast<cudaEvent_t>(event), 0) == cudaSuccess;
}

bool mtp_copy_kv_xdev_agx(strata::core::MtpDrafter& src, strata::core::MtpDrafter& dst,
                          const strata::core::ModelGeometry& g, int64_t upto, std::string& err) {
    strata::core::ConversationKv image;
    {
        const strata::core::OnDevice on_src(src.device());
        if (!src.idle(err)) return false;
        if (!strata::core::conversation_kv_save(image, src.kv_state(), g, upto, false, err)) return false;
    }
    {
        const strata::core::OnDevice on_dst(dst.device());
        if (!dst.idle(err)) return false;
        if (!strata::core::conversation_kv_restore(image, dst.kv_state(), g, upto, false, err)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("mtp xdev kv copy sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        dst.set_prompt_len(upto);
    }
    return true;
}

GroupDistMtpPlan mtp_dist_plan_compute_agx(int num_stages, int batch_size, int batch_groups,
                                           int home_stage, int peer_stage, int home_dev, int peer_dev,
                                           bool draft_vocab_ok, bool peer_has_qsa,
                                           uint64_t unalloc_experts_bytes,
                                           uint64_t unalloc_ple_vram_bytes,
                                           uint64_t unalloc_ple_raw_dev_bytes) {
    uint64_t peer_free_now = 0;
    if (num_stages >= 2 && peer_dev >= 0) {
        const strata::core::OnDevice on_peer(peer_dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
            peer_free_now = static_cast<uint64_t>(fb);
        } else {
            (void) cudaGetLastError();
        }
    }
    GroupDistMtpInputs in{};
    in.flag_enabled = group_dist_mtp_requested_pools_agx() >= 2;
    in.num_stages = num_stages;
    in.batch_size = batch_size;
    in.batch_groups = batch_groups;
    in.home_stage = home_stage;
    in.peer_stage = peer_stage;
    in.home_dev = home_dev;
    in.peer_dev = peer_dev;
    in.draft_vocab_ok = draft_vocab_ok;
    in.peer_has_qsa = peer_has_qsa;
    in.peer_free_est_bytes = estimate_peer_post_load_free_bytes(
        peer_free_now, unalloc_experts_bytes, unalloc_ple_vram_bytes,
        unalloc_ple_raw_dev_bytes, uint64_t(256) << 20);
    const GroupDistMtpPlan plan = plan_group_distributed_mtp(in);
    if (plan.active) {
        std::fprintf(stderr,
                     "strata-agx mtp: 2-pool group-distributed MTP active (%d groups x %d slots): "
                     "even groups -> CUDA%d, odd groups -> CUDA%d (peer post-load est free %.0f MiB >= %llu MiB)\n",
                     plan.n_groups, plan.group_size, plan.home_dev, plan.peer_dev,
                     static_cast<double>(plan.peer_free_est_bytes) / (1024.0 * 1024.0),
                     static_cast<unsigned long long>(kGroupDistMtpMinHeadroomMib));
    } else if (in.flag_enabled && plan.fallback_reason != nullptr) {
        std::fprintf(stderr,
                     "strata-agx mtp: STRATA_GROUP_DIST_MTP=1 fallback to CUDA%d-only (%s; "
                     "peer CUDA%d est free %.0f MiB)\n",
                     home_dev, plan.fallback_reason, peer_dev,
                     static_cast<double>(plan.peer_free_est_bytes) / (1024.0 * 1024.0));
    }
    return plan;
}

GroupDistMtpPlan mtp_dist_plan_compute_multi_agx(int requested_pools, int num_stages,
                                                 int batch_size, int batch_groups,
                                                 int home_stage, int home_dev,
                                                 bool draft_vocab_ok,
                                                 const GroupDistMtpPeerCandidate* peer_specs,
                                                 int n_peers,
                                                 bool all_stage0_single_pool) {
    GroupDistMtpMultiInputs in{};
    in.requested_pools = requested_pools;
    in.all_stage0_single_pool = all_stage0_single_pool;
    in.num_stages = num_stages;
    in.batch_size = batch_size;
    in.batch_groups = batch_groups;
    in.home_stage = home_stage;
    in.home_dev = home_dev;
    in.draft_vocab_ok = draft_vocab_ok;
    in.min_post_alloc_free_bytes = kGroupDistMtpPostAllocFloorBytes;
    in.protected_dev_mask = env().group_dist_mtp_exclude_mask;
    if (in.protected_dev_mask != 0u) {
        static std::atomic<bool> s_logged_excl{false};
        if (!s_logged_excl.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] group_dist_mtp_exclude_devs: active (mask=0x%x)\n",
                         in.protected_dev_mask);
        }
    }
    const int np = (peer_specs != nullptr && n_peers > 0)
                       ? (std::min)(n_peers, GroupDistMtpPlan::kMaxPools)
                       : 0;
    in.n_peers = np;
    for (int i = 0; i < np; ++i) {
        in.peers[i] = peer_specs[i];
        if (in.peers[i].free_now_bytes == 0 && in.peers[i].dev >= 0 && num_stages >= 2) {
            const strata::core::OnDevice on_peer(in.peers[i].dev);
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                in.peers[i].free_now_bytes = static_cast<uint64_t>(fb);
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    const GroupDistMtpPlan plan = plan_group_distributed_mtp_multi(in);
    if (plan.active && plan.n_pools == 1) {
        std::fprintf(stderr,
                     "strata-agx mtp: 1-pool all-stage0 MTP active (%d groups x %d slots, "
                     "floor >= %llu MiB, exclude_mask=0x%x, bounce_kick=%d): "
                     "P0=CUDA%d(%s,%d slots,post-free=%.0fMiB)\n",
                     plan.n_groups, plan.group_size,
                     static_cast<unsigned long long>(kGroupDistMtpPostAllocFloorMib),
                     in.protected_dev_mask,
                     mtp_bounce_kick_enabled_agx() ? 1 : 0,
                     plan.pool_devs[0],
                     (plan.pool_devs[0] == home_dev) ? "home-stage0" : "peer-stage0",
                     plan.slots_for_pool(0),
                     static_cast<double>(plan.pool_free_est_bytes[0]) / (1024.0 * 1024.0));
    } else if (plan.active) {
        std::string map_str;
        for (int p = 0; p < plan.n_pools; ++p) {
            if (p > 0) map_str += ", ";
            char buf[128];
            if (p == 0) {
                std::snprintf(buf, sizeof(buf), "P0=CUDA%d(home,%d slots)",
                              plan.pool_devs[p], plan.slots_for_pool(p));
            } else {
                std::snprintf(buf, sizeof(buf), "P%d=CUDA%d(%d slots,post-free=%.0fMiB)",
                              p, plan.pool_devs[p], plan.slots_for_pool(p),
                              static_cast<double>(plan.pool_free_est_bytes[p]) / (1024.0 * 1024.0));
            }
            map_str += buf;
        }
        std::fprintf(stderr,
                     "strata-agx mtp: %d-pool%s group-distributed MTP active (%d groups x %d slots, "
                     "floor >= %llu MiB, exclude_mask=0x%x): %s\n",
                     plan.n_pools,
                     plan.degraded ? " (degraded from requested)" : "",
                     plan.n_groups, plan.group_size,
                     static_cast<unsigned long long>(kGroupDistMtpPostAllocFloorMib),
                     in.protected_dev_mask,
                     map_str.c_str());
    } else if (all_stage0_single_pool && plan.fallback_reason != nullptr) {
        std::fprintf(stderr,
                     "strata-agx mtp: STRATA_PP2_MTP_ALL_STAGE0=1 fail-closed fallback to home CUDA%d (%s; "
                     "post-alloc floor %llu MiB)\n",
                     home_dev, plan.fallback_reason,
                     static_cast<unsigned long long>(kGroupDistMtpPostAllocFloorMib));
    } else if (requested_pools >= 2 && plan.fallback_reason != nullptr) {
        std::fprintf(stderr,
                     "strata-agx mtp: STRATA_GROUP_DIST_MTP=%d fail-closed fallback to 1-pool CUDA%d (%s; "
                     "post-alloc floor %llu MiB)\n",
                     requested_pools, home_dev, plan.fallback_reason,
                     static_cast<unsigned long long>(kGroupDistMtpPostAllocFloorMib));
    }
    return plan;
}

bool mtp_dist_plan_log_agx(int num_stages, int batch_size, int batch_groups,
                           int home_stage, int peer_stage, int home_dev, int peer_dev,
                           bool draft_vocab_ok, bool peer_has_qsa, uint64_t peer_free_bytes,
                           uint64_t ple_per_gpu_bytes, uint64_t ple_raw_dev_bytes) {
    GroupDistMtpInputs in{};
    in.flag_enabled = group_dist_mtp_requested_pools_agx() >= 2;
    in.num_stages = num_stages;
    in.batch_size = batch_size;
    in.batch_groups = batch_groups;
    in.home_stage = home_stage;
    in.peer_stage = peer_stage;
    in.home_dev = home_dev;
    in.peer_dev = peer_dev;
    in.draft_vocab_ok = draft_vocab_ok;
    in.peer_has_qsa = peer_has_qsa;
    in.peer_free_est_bytes = estimate_peer_post_load_free_bytes(
        peer_free_bytes, 0ull, ple_per_gpu_bytes, ple_raw_dev_bytes, uint64_t(256) << 20);
    const GroupDistMtpPlan plan = plan_group_distributed_mtp(in);
    if (plan.active) {
        std::fprintf(stderr,
                     "strata-agx mtp: 2-pool group-distributed MTP active (home=GPU%d, peer=GPU%d, "
                     "groups=%d x %d slots, peer_free_est=%.1f MiB)\n",
                     plan.home_dev, plan.peer_dev, plan.n_groups, plan.group_size,
                     static_cast<double>(plan.peer_free_est_bytes) / (1024.0 * 1024.0));
    } else if (in.flag_enabled && plan.fallback_reason != nullptr) {
        std::fprintf(stderr, "strata-agx mtp: group-distributed MTP fallback (%s)\n", plan.fallback_reason);
    }
    return plan.active;
}

// =================================================================================================
// Opt-in Tier 0 (phi) stream priority for GDIST=3 / GPU-SAM / bounce streams (STRATA_MTP_AGX_STREAM_PRIO=1, default=0).
// =================================================================================================

static bool mtp_agx_stream_prio_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_AGX_STREAM_PRIO");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

static int mtp_agx_stream_prio_level(int* out_plo = nullptr) noexcept {
    if (out_plo != nullptr) *out_plo = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!mtp_agx_stream_prio_enabled()) return 0;
    int plo = 0, phi = 0;
    if (cudaDeviceGetStreamPriorityRange(&plo, &phi) == cudaSuccess && plo != phi) {
        if (out_plo != nullptr) *out_plo = plo;
        return phi;
    }
    (void) cudaGetLastError();
#endif
    return 0;
}

static void mtp_agx_log_stream_prio(std::atomic<bool>& once_flag, const char* tag,
                                    cudaStream_t s, int phi, int plo) noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!once_flag.exchange(true, std::memory_order_relaxed)) {
        int got = 0;
        if (cudaStreamGetPriority(s, &got) != cudaSuccess) {
            (void) cudaGetLastError();
            got = phi;
        }
        std::fprintf(stderr,
                     "strata-agx mtp: STRATA_MTP_AGX_STREAM_PRIO=1: %s prio=%d (phi=%d, plo=%d)\n",
                     tag, got, phi, plo);
    }
#else
    (void) once_flag; (void) tag; (void) s; (void) phi; (void) plo;
#endif
}

static cudaError_t mtp_agx_create_stream(cudaStream_t* out, std::atomic<bool>* once_flag = nullptr,
                                         const char* tag = "") noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (mtp_agx_stream_prio_enabled()) {
        int plo = 0;
        const int phi = mtp_agx_stream_prio_level(&plo);
        if (phi != 0) {
            const cudaError_t rc = cudaStreamCreateWithPriority(out, cudaStreamNonBlocking, phi);
            if (rc == cudaSuccess) {
                if (once_flag != nullptr) mtp_agx_log_stream_prio(*once_flag, tag, *out, phi, plo);
                return rc;
            }
            (void) cudaGetLastError();
        }
    }
#else
    (void) once_flag; (void) tag;
#endif
    return cudaStreamCreateWithFlags(out, cudaStreamNonBlocking);
}

// =================================================================================================
// GroupMtpStageState::Impl — Per-Group Residual Staging + Async 4-Pool WideLaunchBundle Workers
// =================================================================================================

struct GroupMtpStageState::Impl {
    static constexpr int kMaxPools = GroupDistMtpPlan::kMaxPools;

    bool is_active = false;
    bool wide_on = false;
    bool bounce_kick_on = false;
    int n_groups = 0;
    int max_group_rows = 0;
    int n_slots = 0;
    int last_dev = 0;
    int last_stage = 0;
    int n_pools = 1;
    int num_stages = 1;
    size_t row_bytes = 0;
    size_t row_floats = 0;
    GroupDistMtpPlan plan{};

    // Per-pool device / P2P / stream state (`0 .. n_pools - 1`)
    std::array<int, kMaxPools> pool_dev{};
    std::array<int, kMaxPools> pool_stage{};
    std::array<int, kMaxPools> pool_leader_slot{};
    std::array<uint8_t, kMaxPools> pool_use_p2p{};
    std::array<GroupResidualTransferKind, kMaxPools> pool_xfer_kind{};
    std::vector<cudaStream_t> d2h_stream;  ///< on `last_dev` (1 per bounce group `gi` -> zero cross-group HOL blocking)
    std::vector<cudaStream_t> h2d_stream;  ///< on `grp_dev[gi]` (1 per bounce group `gi` -> zero cross-group DMA serialization)

    // Per-group residual destination buffers (on `grp_dev[gi]`) and completion events
    // (`ev_copied_dev[gi]` and `ev_wide_dev[gi]` track exact owning devices for Anti-Xid teardown).
    std::vector<int> grp_pool;
    std::vector<int> grp_dev;
    std::vector<int> grp_leader_slot;
    std::vector<int> ev_copied_dev;
    std::vector<int> ev_wide_dev;
    std::vector<float*> grp_R;
    std::vector<int32_t*> grp_qsa_sel;   ///< optional [max_group_slots, 2064] on `grp_dev[gi]` (STRATA_MTP_REUSE_QSA_INDEX=1)
    int grp_qsa_sel_slots = 0;
    std::vector<cudaEvent_t> ev_copied;
    std::vector<cudaEvent_t> ev_wide;
    std::vector<uint8_t> ev_wide_recorded;
    std::vector<uint8_t> grp_wide_async_pending;
    static constexpr size_t kWideOutMaxElems = 8u * 16u;  // up to 8 drafts x 16 slots
    std::vector<int32_t*> grp_wide_out_drafts;            ///< per-group pinned host output drafts
    std::vector<float*>   grp_wide_out_probs;             ///< per-group pinned host output probs
    std::array<cudaEvent_t, kMaxPools> pool_last_wide_ev{};
    std::array<int, kMaxPools> pool_last_wide_dev{};
    // Keyed by exact isolated `MtpDrafter*` leader pointer so distinct per-group leaders on a shared pool
    // (e.g. G1 slot 6 & G3 slot 18 on P1) NEVER cross-serialize or trigger `cudaEventSynchronize`!
    struct LeaderLastEvent {
        cudaEvent_t ev = nullptr;
        int dev = -1;
        cudaStream_t stream = nullptr;
    };
    std::unordered_map<const void*, LeaderLastEvent> leader_last_wide_ev;

    // Per-group calibrated MoE EMA acceptance & grace-pick stall timers
    std::vector<strata::program::piped_spec::AdaptiveDepthEmaState> grp_ema;
    std::vector<std::chrono::steady_clock::time_point> grp_last_verdict;
    std::vector<uint8_t> grp_last_verdict_valid;
    std::vector<std::chrono::steady_clock::time_point> grp_stall_since;
    std::vector<uint8_t> grp_stall_armed;

    // Per-slot 15/16 ratio-of-sums calibration & group knapsack bucket hysteresis (0 B VRAM)
    struct SlotSpecCalib {
        uint64_t req_gen = 0;
        float mtp_num = 0.0f;
        float mtp_den = 0.0f;
        float sam_num = 0.0f;
        float sam_den = 0.0f;
        int   sam_skip_steps = 0;
        bool  sam_retry_armed = false;
    };
    std::vector<SlotSpecCalib> slot_calib;
    std::vector<int> grp_knap_target_s;

    // Cross-device X570-safe async pinned host-bounce resources (per bounce group)
    std::vector<float*> grp_src_R;    ///< on `last_dev`
    std::vector<float*> grp_host_R;   ///< pinned host memory (`cudaHostAllocPortable`)
    std::vector<cudaEvent_t> ev_s3;   ///< on `last_dev`
    std::vector<cudaEvent_t> ev_d2h;  ///< on `last_dev`
    std::vector<uint8_t> h2d_recorded;

    // Synchronous cross-device bounce buffers per pool for `draft_first` / `BADMIT on_multi_chunk`
    float* sync_host_R = nullptr;
    size_t sync_host_cap_rows = 0;
    std::array<float*, kMaxPools> sync_peer_R{};
    std::array<size_t, kMaxPools> sync_peer_cap_rows{};
    std::array<int, kMaxPools> sync_peer_dev{};

    // Persistent non-static per-pool 2-slot event-fenced ring for `BADMIT` async MTP catchup
    // (owned by `serve()`'s `GroupMtpStageState` — NEVER static destructor. Zero per-BADMIT
    // cudaMalloc/cudaFree churn, supports same-dev D2D AND direct BAR1-P2P across all 3+ pools).
    static constexpr int kBadmitRingSlots = 2;
    struct BadmitPoolRing {
        int dev = -1;
        int cur = 0;
        cudaStream_t copy_s = nullptr;
        cudaEvent_t  r_ready = nullptr;
        int          r_ready_dev = -1;
        float*       dev_buf[kBadmitRingSlots] = {nullptr, nullptr};
        size_t       cap_bytes[kBadmitRingSlots] = {0, 0};
        cudaEvent_t  copy_done[kBadmitRingSlots] = {nullptr, nullptr};
        cudaEvent_t  mtp_done[kBadmitRingSlots] = {nullptr, nullptr};
        bool         has_pending[kBadmitRingSlots] = {false, false};
    };
    std::array<BadmitPoolRing, kMaxPools> badmit_rings{};

    // Opt-in GPU-Resident Rolling N-Gram Hash-Trie (`STRATA_GPU_SAM_TRIE=1`, strictly on `last_dev`)
    // Zero-D2H mapped pinned outputs + 32-ring non-blocking H2D staging + per-group sam_done_ev + 512B/slot L1 pre-filter.
    static constexpr uint64_t kGpuSamMinRemainingVramBytes = 750ull << 20;
    static constexpr int kSamAccRings = 32;
    bool gpu_sam_on = false;
    bool gpu_sam_arctic_on = false;
    bool gpu_sam_shared_swarm_on = false;
    bool gpu_sam_direct_handoff_on = false;
    uint32_t gpu_sam_adapter_epoch = 0u;
    std::array<uint32_t, kGpuSamMaxSlots> gpu_sam_slot_tenant{};
    cuda::GpuSamTrieDevicePool gpu_sam_pool{};
    cudaStream_t gpu_sam_stream = nullptr;
    cudaEvent_t sam_sync_ev = nullptr;
    cudaStream_t sam_last_stream = nullptr;
    int32_t* d_sam_prompt = nullptr;
    size_t   d_sam_prompt_cap = 0;
    int32_t* d_sam_acc = nullptr;
    int32_t* h_sam_acc = nullptr;
    std::array<cudaEvent_t, kSamAccRings> sam_h2d_ev{};
    std::array<uint8_t, kSamAccRings> sam_h2d_rec{};
    int sam_acc_ring_idx = 0;
    GpuSamLookupResult* h_sam_out = nullptr;
    GpuSamLookupResult* m_sam_out = nullptr;
    GpuSamGroupFlag* h_sam_grp = nullptr;
    GpuSamGroupFlag* m_sam_grp = nullptr;
    GpuSamLookupBatch* h_sam_cond_lb = nullptr;
    GpuSamLookupBatch* m_sam_cond_lb = nullptr;
    std::vector<cudaEvent_t> sam_done_ev;
    std::vector<uint8_t> sam_cond_recorded;
    std::vector<uint8_t> sam_async_pending;
    std::vector<int> sam_async_n_slots;
    std::vector<int> sam_async_lb_n;
    std::vector<std::array<int, kGpuSamMaxSlots>> sam_async_slot_ids;
    std::vector<std::array<int, kGpuSamMaxSlots>> sam_async_active_map;
    std::array<strata::program::piped_spec::HostSam4GramPrefilter, kGpuSamMaxSlots> sam_prefilter{};
    std::mutex gpu_sam_mu;

    // Two-way zero-host-sync cross-stream fence protecting `gpu_sam_pool` (`view.{meta,ring,table}`)
    // whenever ops alternate between `gpu_sam_stream` and `sm->stream()` (or caller-provided streams).
    // Caller must hold `gpu_sam_mu` with `OnDevice(gpu_sam_pool.device())` active.
    bool fence_sam_stream_in(cudaStream_t target_cs) noexcept {
        if (sam_sync_ev != nullptr && sam_last_stream != nullptr && sam_last_stream != target_cs) {
            if (cudaStreamWaitEvent(target_cs, sam_sync_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        return true;
    }

    bool fence_sam_stream_out(cudaStream_t used_cs) noexcept {
        if (sam_sync_ev != nullptr) {
            if (cudaEventRecord(sam_sync_ev, used_cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            sam_last_stream = used_cs;
        }
        return true;
    }

    // Acquire an idle slot in [0..kSamAccRings-1] for `h_sam_acc` / `d_sam_acc` H2D staging without
    // blocking under `gpu_sam_mu`: probes all 32 ring slots via non-blocking `cudaEventQuery` first,
    // and only if all 32 H2D slots are simultaneously in-flight temporarily unlocks `gpu_sam_mu` to
    // synchronize the oldest H2D event. Caller holds `lk` with `OnDevice(gpu_sam_pool.device())` active.
    int acquire_sam_acc_ring_slot(std::unique_lock<std::mutex>& lk) noexcept {
        for (int attempt = 0; attempt < 4; ++attempt) {
            const int start = sam_acc_ring_idx & (kSamAccRings - 1);
            for (int off = 0; off < kSamAccRings; ++off) {
                const int s = (start + off) & (kSamAccRings - 1);
                if (sam_h2d_rec[static_cast<size_t>(s)] == 0 ||
                    sam_h2d_ev[static_cast<size_t>(s)] == nullptr) {
                    sam_acc_ring_idx = (s + 1) & (kSamAccRings - 1);
                    return s;
                }
                const cudaError_t q = cudaEventQuery(sam_h2d_ev[static_cast<size_t>(s)]);
                if (q == cudaSuccess) {
                    sam_h2d_rec[static_cast<size_t>(s)] = 0;
                    sam_acc_ring_idx = (s + 1) & (kSamAccRings - 1);
                    return s;
                }
                if (q != cudaErrorNotReady) {
                    (void) cudaGetLastError();
                    sam_h2d_rec[static_cast<size_t>(s)] = 0;
                    sam_acc_ring_idx = (s + 1) & (kSamAccRings - 1);
                    return s;
                }
            }
            const int wait_s = start;
            cudaEvent_t ev = sam_h2d_ev[static_cast<size_t>(wait_s)];
            lk.unlock();
            if (ev != nullptr) {
                const cudaError_t se = cudaEventSynchronize(ev);
                if (se != cudaSuccess) (void) cudaGetLastError();
            }
            lk.lock();
            if (ev == nullptr || cudaEventQuery(ev) != cudaErrorNotReady) {
                if (ev != nullptr) (void) cudaGetLastError();
                sam_h2d_rec[static_cast<size_t>(wait_s)] = 0;
                sam_acc_ring_idx = (wait_s + 1) & (kSamAccRings - 1);
                return wait_s;
            }
        }
        const int fb = sam_acc_ring_idx & (kSamAccRings - 1);
        sam_acc_ring_idx = (fb + 1) & (kSamAccRings - 1);
        return fb;
    }

    Impl() {
        pool_dev.fill(-1);
        pool_stage.fill(-1);
        pool_leader_slot.fill(-1);
        pool_use_p2p.fill(0);
        pool_xfer_kind.fill(GroupResidualTransferKind::SameDeviceSingleD2D);
        sync_peer_R.fill(nullptr);
        sync_peer_cap_rows.fill(0);
        sync_peer_dev.fill(-1);
        pool_last_wide_ev.fill(nullptr);
        pool_last_wide_dev.fill(-1);
        leader_last_wide_ev.clear();
        grp_qsa_sel.clear();
        grp_qsa_sel_slots = 0;
        sam_h2d_ev.fill(nullptr);
        sam_h2d_rec.fill(0);
    }

    int find_pool_for_dev(int dev) const noexcept {
        for (int p = 0; p < n_pools; ++p) {
            if (pool_dev[static_cast<size_t>(p)] == dev) return p;
        }
        return -1;
    }

    // Per-slot wide draft result state
    struct SlotWideResult {
        std::atomic<uint8_t> in_flight{0};
        std::atomic<uint8_t> done{0};
        std::atomic<int> last_raw_drafts{0};
        std::atomic<int64_t> last_raw_anchor_pos{-1};
        bool async_direct = false;
        bool cond_handoff = false;
        bool full_chain_cond = false;
        strata::core::MtpDrafter* cond_drafter = nullptr;
        int group_idx = -1;
        int rank_in_chunk = 0;
        int out_stride = 0;
        int n_drafts = 0;
        int target_drafts = 0;
        int32_t drafts[8]{};
        float probs[8]{};
        bool ok = true;
        std::string err;
    };
    std::vector<std::unique_ptr<SlotWideResult>> slot_res;

    // Per-group inflight counter & reusable pre-allocated per-slot stream events (KV-skip & fallback chain)
    std::mutex done_mu;
    std::condition_variable done_cv;
    std::vector<int> grp_inflight;
    std::vector<cudaEvent_t> slot_kv_skip_ev;
    std::vector<int> slot_kv_skip_dev;
    std::vector<std::vector<int>> grp_kv_skip_slots;
    std::vector<cudaEvent_t> slot_chain_ev;
    std::vector<int> slot_chain_dev;
    std::vector<std::vector<int>> grp_chain_slots;
    std::vector<std::vector<int>> grp_chain_poll_slots;

    void drain_wide_event_group(int gi) noexcept {
        if (gi < 0 || gi >= static_cast<int>(ev_wide.size())) return;
        bool need_wide_sync = false;
        bool need_sam_sync = false;
        {
            std::lock_guard<std::mutex> lk(done_mu);
            if (ev_wide_recorded[static_cast<size_t>(gi)] != 0) {
                ev_wide_recorded[static_cast<size_t>(gi)] = 0;
                need_wide_sync = true;
            }
            if (gi < static_cast<int>(grp_wide_async_pending.size())) {
                grp_wide_async_pending[static_cast<size_t>(gi)] = 0;
            }
            if (gi < static_cast<int>(sam_cond_recorded.size()) && sam_cond_recorded[static_cast<size_t>(gi)] != 0) {
                sam_cond_recorded[static_cast<size_t>(gi)] = 0;
                need_sam_sync = true;
            }
        }
        if (need_wide_sync && ev_wide[static_cast<size_t>(gi)] != nullptr) {
            const strata::core::OnDevice on_w(ev_wide_dev[static_cast<size_t>(gi)]);
            (void) cudaEventSynchronize(ev_wide[static_cast<size_t>(gi)]);
        }
        if (need_sam_sync && gi < static_cast<int>(sam_done_ev.size()) && sam_done_ev[static_cast<size_t>(gi)] != nullptr) {
            const strata::core::OnDevice on_s(gpu_sam_pool.device());
            (void) cudaEventSynchronize(sam_done_ev[static_cast<size_t>(gi)]);
        }
    }

    void drain_kv_skip_group(int gi) noexcept {
        if (gi < 0 || gi >= static_cast<int>(grp_kv_skip_slots.size())) return;
        std::vector<int> pending;
        {
            std::lock_guard<std::mutex> lk(done_mu);
            pending.swap(grp_kv_skip_slots[static_cast<size_t>(gi)]);
        }
        for (int sidx : pending) {
            if (sidx < 0 || sidx >= static_cast<int>(slot_kv_skip_ev.size())) continue;
            cudaEvent_t ev = slot_kv_skip_ev[static_cast<size_t>(sidx)];
            if (ev == nullptr) continue;
            const strata::core::OnDevice on_d(slot_kv_skip_dev[static_cast<size_t>(sidx)]);
            (void) cudaEventSynchronize(ev);
        }
    }

    void drain_fallback_chain_group(int gi) noexcept {
        if (gi < 0 || gi >= static_cast<int>(grp_chain_slots.size())) return;
        std::vector<int> pending;
        {
            std::lock_guard<std::mutex> lk(done_mu);
            pending.swap(grp_chain_slots[static_cast<size_t>(gi)]);
        }
        for (int sidx : pending) {
            if (sidx < 0 || sidx >= static_cast<int>(slot_chain_ev.size())) continue;
            cudaEvent_t ev = slot_chain_ev[static_cast<size_t>(sidx)];
            if (ev == nullptr) continue;
            const strata::core::OnDevice on_d(slot_chain_dev[static_cast<size_t>(sidx)]);
            (void) cudaEventSynchronize(ev);
        }
    }

    // Non-blocking GPU-side ordering replacing CPU `wait_group_idle(gi)` before overwriting `grp_R[gi]`
    // or `grp_qsa_sel[gi]`: orders `copy_st` behind all prior MTP readers via `cudaStreamWaitEvent` (0 CPU sync).
    bool stream_wait_group_prev_events(int gi, int copy_dev, cudaStream_t copy_st) noexcept {
        if (gi < 0 || gi >= n_groups || copy_st == nullptr) return true;
        {
            std::unique_lock<std::mutex> lk(done_mu);
            done_cv.wait(lk, [&] { return grp_inflight[static_cast<size_t>(gi)] == 0; });
        }
        cudaEvent_t wait_wide = nullptr;
        cudaEvent_t wait_sam = nullptr;
        std::vector<int> wait_kv;
        std::vector<int> wait_ch;
        {
            std::lock_guard<std::mutex> lk(done_mu);
            if (gi < static_cast<int>(ev_wide_recorded.size()) && ev_wide_recorded[static_cast<size_t>(gi)] != 0) {
                ev_wide_recorded[static_cast<size_t>(gi)] = 0;
                wait_wide = ev_wide[static_cast<size_t>(gi)];
            }
            if (gi < static_cast<int>(grp_wide_async_pending.size())) {
                grp_wide_async_pending[static_cast<size_t>(gi)] = 0;
            }
            if (gi < static_cast<int>(sam_cond_recorded.size()) && sam_cond_recorded[static_cast<size_t>(gi)] != 0) {
                sam_cond_recorded[static_cast<size_t>(gi)] = 0;
                if (gi < static_cast<int>(sam_done_ev.size())) {
                    wait_sam = sam_done_ev[static_cast<size_t>(gi)];
                }
            }
            if (gi < static_cast<int>(grp_kv_skip_slots.size())) {
                wait_kv.swap(grp_kv_skip_slots[static_cast<size_t>(gi)]);
            }
            if (gi < static_cast<int>(grp_chain_slots.size())) {
                wait_ch.swap(grp_chain_slots[static_cast<size_t>(gi)]);
            }
        }
        if (wait_wide == nullptr && wait_sam == nullptr && wait_kv.empty() && wait_ch.empty()) {
            return true;
        }
        const strata::core::OnDevice on_c(copy_dev);
        bool ok = true;
        if (wait_wide != nullptr && cudaStreamWaitEvent(copy_st, wait_wide, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
        if (wait_sam != nullptr && cudaStreamWaitEvent(copy_st, wait_sam, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
        for (int sidx : wait_kv) {
            if (sidx >= 0 && sidx < static_cast<int>(slot_kv_skip_ev.size()) &&
                slot_kv_skip_ev[static_cast<size_t>(sidx)] != nullptr) {
                if (cudaStreamWaitEvent(copy_st, slot_kv_skip_ev[static_cast<size_t>(sidx)], 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                }
            }
        }
        for (int sidx : wait_ch) {
            if (sidx >= 0 && sidx < static_cast<int>(slot_chain_ev.size()) &&
                slot_chain_ev[static_cast<size_t>(sidx)] != nullptr) {
                if (cudaStreamWaitEvent(copy_st, slot_chain_ev[static_cast<size_t>(sidx)], 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                }
            }
        }
        return ok;
    }

    struct QueuedWideJob {
        MtpWideLaunchBundle bundle{};
        strata::core::MtpDrafter* leader = nullptr;
        cudaEvent_t wait_ev = nullptr;
        const float* grp_R = nullptr;
    };

    struct PoolWorker {
        int dev = -1;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<QueuedWideJob> q;
        bool stop = false;
        std::thread th;
    };
    PoolWorker workers[kMaxPools]{};

    void run_worker(int pool_idx) {
        PoolWorker& w = workers[pool_idx];
        for (;;) {
            QueuedWideJob job;
            {
                std::unique_lock<std::mutex> lk(w.mu);
                w.cv.wait(lk, [&] { return w.stop || !w.q.empty(); });
                if (w.stop && w.q.empty()) return;
                job = std::move(w.q.front());
                w.q.pop_front();
            }
            const int gi = job.bundle.group_idx;
            const int ns = job.bundle.n_slots;
            bool ok = true;
            bool recorded_wide_ev = false;
            std::string jerr;
            {
                const strata::core::OnDevice on_dev(w.dev);
                if (job.wait_ev != nullptr &&
                    cudaStreamWaitEvent(job.leader->stream(), job.wait_ev, 0) != cudaSuccess) {
                    ok = false;
                    jerr = std::string("wide mtp stream wait: ") + cudaGetErrorString(cudaGetLastError());
                } else {
                    strata::core::MtpDrafter::BatchSlotDraft items[MtpWideLaunchBundle::kMaxSlots]{};
                    for (int i = 0; i < ns; ++i) {
                        const MtpWideSlotJob& sj = job.bundle.slots[i];
                        SlotWideResult& sr = *slot_res[static_cast<size_t>(sj.slot_idx)];
                        items[i].slot = sj.drafter;
                        items[i].R_rows = job.grp_R + static_cast<size_t>(sj.row_offset) * row_floats;
                        items[i].tokens = sj.tokens;
                        items[i].pos0 = sj.pos0;
                        items[i].keep = sj.keep;
                        items[i].out_drafts = sr.drafts;
                        items[i].out_prob = sr.probs;
                    }
                    ok = job.leader->draft_slots(items, ns, jerr, job.bundle.n_drafts);
                    if (ok && gi >= 0 && gi < static_cast<int>(ev_wide.size()) &&
                        ev_wide[static_cast<size_t>(gi)] != nullptr &&
                        ev_wide_dev[static_cast<size_t>(gi)] == w.dev) {
                        if (cudaEventRecord(ev_wide[static_cast<size_t>(gi)], job.leader->stream()) == cudaSuccess) {
                            recorded_wide_ev = true;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(done_mu);
                if (recorded_wide_ev && gi >= 0 && gi < static_cast<int>(ev_wide_recorded.size())) {
                    ev_wide_recorded[static_cast<size_t>(gi)] = 1;
                }
                for (int i = 0; i < ns; ++i) {
                    const int b = job.bundle.slots[i].slot_idx;
                    SlotWideResult& sr = *slot_res[static_cast<size_t>(b)];
                    sr.ok = ok;
                    sr.err = ok ? std::string() : jerr;
                    sr.n_drafts = job.bundle.n_drafts;
                    sr.done.store(1, std::memory_order_release);
                }
                if (gi >= 0 && gi < static_cast<int>(grp_inflight.size()) && grp_inflight[static_cast<size_t>(gi)] > 0) {
                    --grp_inflight[static_cast<size_t>(gi)];
                }
            }
            done_cv.notify_all();
        }
    }

    void ensure_worker(int pool_idx, int dev) {
        PoolWorker& w = workers[pool_idx];
        if (w.th.joinable()) return;
        w.dev = dev;
        w.stop = false;
        w.th = std::thread([this, pool_idx] { run_worker(pool_idx); });
    }

    void stop_workers() noexcept {
        for (int p = 0; p < kMaxPools; ++p) {
            PoolWorker& w = workers[p];
            if (!w.th.joinable()) continue;
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.stop = true;
            }
            w.cv.notify_all();
            w.th.join();
        }
    }

    void cleanup() noexcept {
        // Anti-Xid teardown (zero device reset):
        //   1. Join all PoolWorker[0..3] threads.
        //   2. Drain all wide, KV-skip, and fallback-chain events on their owning devices.
        //   3. Synchronize every per-group d2h_stream[gi] (on last_dev) and h2d_stream[gi] (on grp_dev[gi]).
        //   4. Synchronize every touched CUDA device BEFORE destroying any event, stream, or buffer.
        stop_workers();
        for (int gi = 0; gi < static_cast<int>(ev_wide.size()); ++gi) {
            drain_wide_event_group(gi);
        }
        for (int gi = 0; gi < static_cast<int>(grp_kv_skip_slots.size()); ++gi) {
            drain_kv_skip_group(gi);
        }
        for (int gi = 0; gi < static_cast<int>(grp_chain_slots.size()); ++gi) {
            drain_fallback_chain_group(gi);
        }
        for (size_t gi = 0; gi < d2h_stream.size(); ++gi) {
            if (d2h_stream[gi] != nullptr) {
                const strata::core::OnDevice on_last(last_dev);
                (void) cudaStreamSynchronize(d2h_stream[gi]);
            }
        }
        for (size_t gi = 0; gi < h2d_stream.size(); ++gi) {
            if (h2d_stream[gi] != nullptr && gi < grp_dev.size() && grp_dev[gi] >= 0) {
                const strata::core::OnDevice on_g(grp_dev[gi]);
                (void) cudaStreamSynchronize(h2d_stream[gi]);
            }
        }
        std::vector<int> touched_devs;
        auto add_dev = [&](int d) {
            if (d < 0) return;
            if (std::find(touched_devs.begin(), touched_devs.end(), d) == touched_devs.end()) {
                touched_devs.push_back(d);
            }
        };
        add_dev(last_dev);
        for (int p = 0; p < kMaxPools; ++p) {
            add_dev(pool_dev[static_cast<size_t>(p)]);
            add_dev(sync_peer_dev[static_cast<size_t>(p)]);
            add_dev(badmit_rings[static_cast<size_t>(p)].dev);
            add_dev(badmit_rings[static_cast<size_t>(p)].r_ready_dev);
        }
        for (int gd : grp_dev) add_dev(gd);
        for (int ed : ev_copied_dev) add_dev(ed);
        for (int wd : ev_wide_dev) add_dev(wd);
        for (int d : touched_devs) {
            const strata::core::OnDevice on_d(d);
            (void) cudaDeviceSynchronize();
        }

        // Destroy per-group buffers and events on their EXACT owning devices.
        for (int gi = 0; gi < static_cast<int>(grp_R.size()); ++gi) {
            if (grp_R[static_cast<size_t>(gi)] != nullptr) {
                const strata::core::OnDevice on_g(grp_dev[static_cast<size_t>(gi)]);
                (void) cudaFree(grp_R[static_cast<size_t>(gi)]);
                grp_R[static_cast<size_t>(gi)] = nullptr;
            }
            if (gi < static_cast<int>(grp_qsa_sel.size()) && grp_qsa_sel[static_cast<size_t>(gi)] != nullptr) {
                const strata::core::OnDevice on_g(grp_dev[static_cast<size_t>(gi)]);
                (void) cudaFree(grp_qsa_sel[static_cast<size_t>(gi)]);
                grp_qsa_sel[static_cast<size_t>(gi)] = nullptr;
            }
            if (gi < static_cast<int>(ev_copied.size()) && ev_copied[static_cast<size_t>(gi)] != nullptr) {
                const int ev_dev = (gi < static_cast<int>(ev_copied_dev.size()))
                                       ? ev_copied_dev[static_cast<size_t>(gi)]
                                       : grp_dev[static_cast<size_t>(gi)];
                const strata::core::OnDevice on_ev(ev_dev);
                (void) cudaEventDestroy(ev_copied[static_cast<size_t>(gi)]);
                ev_copied[static_cast<size_t>(gi)] = nullptr;
            }
            if (gi < static_cast<int>(ev_wide.size()) && ev_wide[static_cast<size_t>(gi)] != nullptr) {
                const int w_dev = (gi < static_cast<int>(ev_wide_dev.size()))
                                      ? ev_wide_dev[static_cast<size_t>(gi)]
                                      : grp_dev[static_cast<size_t>(gi)];
                const strata::core::OnDevice on_w(w_dev);
                (void) cudaEventDestroy(ev_wide[static_cast<size_t>(gi)]);
                ev_wide[static_cast<size_t>(gi)] = nullptr;
            }
        }
        for (size_t s = 0; s < slot_kv_skip_ev.size(); ++s) {
            if (slot_kv_skip_ev[s] != nullptr) {
                const strata::core::OnDevice on_s(slot_kv_skip_dev[s]);
                (void) cudaEventDestroy(slot_kv_skip_ev[s]);
                slot_kv_skip_ev[s] = nullptr;
            }
        }
        for (size_t s = 0; s < slot_chain_ev.size(); ++s) {
            if (slot_chain_ev[s] != nullptr) {
                const strata::core::OnDevice on_s(slot_chain_dev[s]);
                (void) cudaEventDestroy(slot_chain_ev[s]);
                slot_chain_ev[s] = nullptr;
            }
        }
        for (int p = 0; p < kMaxPools; ++p) {
            auto& br = badmit_rings[static_cast<size_t>(p)];
            if (br.r_ready != nullptr && br.r_ready_dev >= 0) {
                const strata::core::OnDevice on_rr(br.r_ready_dev);
                (void) cudaEventDestroy(br.r_ready);
                br.r_ready = nullptr;
                br.r_ready_dev = -1;
            }
            if (br.dev >= 0) {
                const strata::core::OnDevice on_br(br.dev);
                for (int s = 0; s < kBadmitRingSlots; ++s) {
                    if (br.has_pending[s] && br.mtp_done[s] != nullptr) {
                        (void) cudaEventSynchronize(br.mtp_done[s]);
                    }
                    br.has_pending[s] = false;
                }
                if (br.copy_s != nullptr) (void) cudaStreamSynchronize(br.copy_s);
                for (int s = 0; s < kBadmitRingSlots; ++s) {
                    if (br.copy_done[s] != nullptr) { (void) cudaEventDestroy(br.copy_done[s]); br.copy_done[s] = nullptr; }
                    if (br.mtp_done[s] != nullptr)  { (void) cudaEventDestroy(br.mtp_done[s]);  br.mtp_done[s] = nullptr; }
                    if (br.dev_buf[s] != nullptr)   { (void) cudaFree(br.dev_buf[s]);          br.dev_buf[s] = nullptr; }
                    br.cap_bytes[s] = 0;
                }
                if (br.copy_s != nullptr) { (void) cudaStreamDestroy(br.copy_s); br.copy_s = nullptr; }
                br.dev = -1;
                br.cur = 0;
            }
        }
        {
            const strata::core::OnDevice on_last(last_dev);
            for (auto*& p : grp_src_R) { if (p) { (void) cudaFree(p); p = nullptr; } }
            for (auto& e : ev_s3) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
            for (auto& e : ev_d2h) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
            for (auto& s : d2h_stream) {
                if (s != nullptr) {
                    (void) cudaStreamDestroy(s);
                    s = nullptr;
                }
            }
        }
        for (auto*& p : grp_host_R) { if (p) { (void) cudaFreeHost(p); p = nullptr; } }
        for (auto*& p : grp_wide_out_drafts) { if (p) { (void) cudaFreeHost(p); p = nullptr; } }
        for (auto*& p : grp_wide_out_probs) { p = nullptr; }
        pool_last_wide_ev.fill(nullptr);
        pool_last_wide_dev.fill(-1);
        leader_last_wide_ev.clear();
        grp_qsa_sel.clear();
        grp_qsa_sel_slots = 0;
        for (size_t gi = 0; gi < h2d_stream.size(); ++gi) {
            if (h2d_stream[gi] != nullptr && gi < grp_dev.size() && grp_dev[gi] >= 0) {
                const strata::core::OnDevice on_g(grp_dev[gi]);
                (void) cudaStreamDestroy(h2d_stream[gi]);
                h2d_stream[gi] = nullptr;
            }
        }
        for (int p = 0; p < kMaxPools; ++p) {
            if (sync_peer_R[static_cast<size_t>(p)] != nullptr && sync_peer_dev[static_cast<size_t>(p)] >= 0) {
                const strata::core::OnDevice on_sp(sync_peer_dev[static_cast<size_t>(p)]);
                (void) cudaFree(sync_peer_R[static_cast<size_t>(p)]);
                sync_peer_R[static_cast<size_t>(p)] = nullptr;
                sync_peer_cap_rows[static_cast<size_t>(p)] = 0;
            }
        }
        if (sync_host_R != nullptr) { (void) cudaFreeHost(sync_host_R); sync_host_R = nullptr; }
        sync_host_cap_rows = 0;
        // Anti-Xid teardown of optional GPU SAM Trie resources on `last_dev`.
        {
            const strata::core::OnDevice on_last(last_dev);
            if (sam_sync_ev != nullptr) {
                if (sam_last_stream != nullptr) (void) cudaEventSynchronize(sam_sync_ev);
                (void) cudaEventDestroy(sam_sync_ev);
                sam_sync_ev = nullptr;
            }
            sam_last_stream = nullptr;
            if (gpu_sam_stream != nullptr) {
                (void) cudaStreamSynchronize(gpu_sam_stream);
                (void) cudaStreamDestroy(gpu_sam_stream);
                gpu_sam_stream = nullptr;
            }
            for (auto& e : sam_h2d_ev) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
            sam_h2d_rec.fill(0);
            for (auto& e : sam_done_ev) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
            sam_done_ev.clear();
            if (d_sam_prompt != nullptr) { (void) cudaFree(d_sam_prompt); d_sam_prompt = nullptr; }
            d_sam_prompt_cap = 0;
            if (d_sam_acc != nullptr) { (void) cudaFree(d_sam_acc); d_sam_acc = nullptr; }
        }
        if (h_sam_acc != nullptr) { (void) cudaFreeHost(h_sam_acc); h_sam_acc = nullptr; }
        if (h_sam_out != nullptr) { (void) cudaFreeHost(h_sam_out); h_sam_out = nullptr; m_sam_out = nullptr; }
        if (h_sam_grp != nullptr) { (void) cudaFreeHost(h_sam_grp); h_sam_grp = nullptr; m_sam_grp = nullptr; }
        if (h_sam_cond_lb != nullptr) { (void) cudaFreeHost(h_sam_cond_lb); h_sam_cond_lb = nullptr; m_sam_cond_lb = nullptr; }
        gpu_sam_pool.destroy();
        gpu_sam_on = false;
        gpu_sam_arctic_on = false;
        gpu_sam_direct_handoff_on = false;
        is_active = false;
    }

    ~Impl() { cleanup(); }
};

GroupMtpStageState::GroupMtpStageState() = default;
GroupMtpStageState::~GroupMtpStageState() = default;

void GroupMtpStageState::destroy() noexcept {
    if (impl_) impl_->cleanup();
    impl_.reset();
}

bool GroupMtpStageState::active() const noexcept { return impl_ && impl_->is_active; }
bool GroupMtpStageState::wide_enabled() const noexcept { return impl_ && impl_->wide_on; }
size_t GroupMtpStageState::row_stride_floats() const noexcept { return impl_ ? impl_->row_floats : 0; }

bool GroupMtpStageState::init(int n_groups, int max_group_rows, int n_slots, int last_dev,
                              const GroupDistMtpPlan& plan, size_t row_bytes, bool want_wide,
                              std::string& err, int default_mtp_dev,
                              const GreenPartitionPoolAgx* green_pool) {
    destroy();
    if (n_groups <= 0 || max_group_rows <= 0 || n_slots <= 0 || row_bytes == 0) return true;
    // Activate whenever multi-pool group-dist MTP, packed wide launch, merged catch-up+draft, or ragged/adaptive/budgeted piped spec is enabled.
    const bool shared_swarm_on = shared_swarm_sam_enabled_agx();
    const bool need_state = plan.active || want_wide || env().piped_mtp_adaptive || env().piped_suffix ||
                            env().gpu_sam_trie || env().gpu_sam_arctic_shared || shared_swarm_on ||
                            env().mtp_sam_direct_handoff || env().mtp_full_chain_graph ||
                            env().jetspec_budget || env().spec_row_budget > 0 || env().mtp_merged_catchup_draft ||
                            env().entropy_draft_budget;
    if (!need_state) return true;

    const bool peer_no_p2p = (std::getenv("STRATA_PEER_NO_P2P") != nullptr &&
                              std::atoi(std::getenv("STRATA_PEER_NO_P2P")) != 0);
    // Pass 1: pure policy evaluation (which pools are authorized by STRATA_P2P_HOP_MASK).
    const GroupMtpResourceOwnership policy_res = plan_group_mtp_resources(
        plan, last_dev, default_mtp_dev, env().p2p_hop_mask_set, env().p2p_hop_mask, peer_no_p2p, nullptr);

    // Pass 2: hardware BAR1-P2P probing ONLY for policy-authorized cross-device pairs (strict IOMMU fail-closed).
    bool hw_ok[GroupDistMtpPlan::kMaxPools]{};
    for (int p = 0; p < policy_res.n_pools; ++p) {
        if (!policy_res.pool_policy_allows_p2p[p] || policy_res.pool_dev[p] == last_dev) {
            hw_ok[p] = false;
            continue;
        }
        bool newly_probed = false;
        hw_ok[p] = detail::probe_and_enable_pair_cuda(
            global_explicit_hop_p2p_matrix(), last_dev, policy_res.pool_dev[p],
            /*allow_phb_with_iommu_pt=*/true, &newly_probed);
        if (newly_probed) {
            std::fprintf(stderr,
                         "strata-agx p2p (group-mtp pool=%d stage=%d->%d mask=0x%x): GPU%d <-> GPU%d: %s\n",
                         p, policy_res.last_stage, policy_res.pool_stage[p], env().p2p_hop_mask,
                         last_dev, policy_res.pool_dev[p],
                         hw_ok[p] ? "direct BAR1-P2P enabled" : "host-bounce fallback (no peer access)");
        }
    }
    const GroupMtpResourceOwnership res = plan_group_mtp_resources(
        plan, last_dev, default_mtp_dev, env().p2p_hop_mask_set, env().p2p_hop_mask, peer_no_p2p, hw_ok);

    auto st = std::make_unique<Impl>();
    st->n_groups = n_groups;
    st->max_group_rows = max_group_rows;
    st->n_slots = n_slots;
    st->last_dev = last_dev;
    st->last_stage = res.last_stage;
    st->n_pools = res.n_pools;
    st->num_stages = res.num_stages;
    st->row_bytes = row_bytes;
    st->row_floats = row_bytes / sizeof(float);
    st->plan = plan;
    st->wide_on = want_wide || env().mtp_merged_catchup_draft || env().mtp_full_chain_graph;
    st->bounce_kick_on = mtp_bounce_kick_enabled_agx();

    for (int p = 0; p < res.n_pools && p < Impl::kMaxPools; ++p) {
        st->pool_dev[static_cast<size_t>(p)] = res.pool_dev[p];
        st->pool_stage[static_cast<size_t>(p)] = res.pool_stage[p];
        st->pool_leader_slot[static_cast<size_t>(p)] =
            plan.active ? plan.pool_leader_slots[p] : ((p == 0 && n_slots > 0) ? 0 : -1);
        st->pool_use_p2p[static_cast<size_t>(p)] = res.pool_use_p2p[p] ? 1u : 0u;
        st->pool_xfer_kind[static_cast<size_t>(p)] = res.pool_transfer_kind[p];
    }

    st->grp_pool.resize(static_cast<size_t>(n_groups), 0);
    st->grp_dev.resize(static_cast<size_t>(n_groups), res.pool_dev[0]);
    st->grp_leader_slot.resize(static_cast<size_t>(n_groups), -1);
    st->ev_copied_dev.resize(static_cast<size_t>(n_groups), res.pool_dev[0]);
    st->ev_wide_dev.resize(static_cast<size_t>(n_groups), res.pool_dev[0]);
    st->grp_R.resize(static_cast<size_t>(n_groups), nullptr);
    st->grp_qsa_sel.resize(static_cast<size_t>(n_groups), nullptr);
    st->grp_qsa_sel_slots = (std::max)(1, (n_slots + n_groups - 1) / n_groups);
    st->ev_copied.resize(static_cast<size_t>(n_groups), nullptr);
    st->ev_wide.resize(static_cast<size_t>(n_groups), nullptr);
    st->ev_wide_recorded.resize(static_cast<size_t>(n_groups), 0);
    st->grp_wide_async_pending.resize(static_cast<size_t>(n_groups), 0);
    st->grp_wide_out_drafts.resize(static_cast<size_t>(n_groups), nullptr);
    st->grp_wide_out_probs.resize(static_cast<size_t>(n_groups), nullptr);
    st->grp_ema.resize(static_cast<size_t>(n_groups));
    st->grp_last_verdict.resize(static_cast<size_t>(n_groups));
    st->grp_last_verdict_valid.resize(static_cast<size_t>(n_groups), 0);
    st->grp_stall_since.resize(static_cast<size_t>(n_groups));
    st->grp_stall_armed.resize(static_cast<size_t>(n_groups), 0);
    st->slot_calib.assign(static_cast<size_t>(n_slots), Impl::SlotSpecCalib{});
    st->grp_knap_target_s.assign(static_cast<size_t>(n_groups), 0);
    st->grp_inflight.resize(static_cast<size_t>(n_groups), 0);
    st->grp_kv_skip_slots.resize(static_cast<size_t>(n_groups));
    st->grp_chain_slots.resize(static_cast<size_t>(n_groups));
    st->grp_chain_poll_slots.resize(static_cast<size_t>(n_groups));
    st->slot_kv_skip_ev.resize(static_cast<size_t>(n_slots), nullptr);
    st->slot_kv_skip_dev.resize(static_cast<size_t>(n_slots), res.pool_dev[0]);
    st->slot_chain_ev.resize(static_cast<size_t>(n_slots), nullptr);
    st->slot_chain_dev.resize(static_cast<size_t>(n_slots), res.pool_dev[0]);
    st->slot_res.reserve(static_cast<size_t>(n_slots));

    for (int b = 0; b < n_slots; ++b) {
        st->slot_res.push_back(std::make_unique<Impl::SlotWideResult>());
        const int sp = plan.active ? plan.pool_for_slot(b) : 0;
        const int sd = st->pool_dev[static_cast<size_t>(sp)];
        st->slot_kv_skip_dev[static_cast<size_t>(b)] = sd;
        st->slot_chain_dev[static_cast<size_t>(b)] = sd;
        const strata::core::OnDevice on_s(sd);
        if (cudaEventCreateWithFlags(&st->slot_kv_skip_ev[static_cast<size_t>(b)], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&st->slot_chain_ev[static_cast<size_t>(b)], cudaEventDisableTiming) != cudaSuccess) {
            err = std::string("group mtp slot event init: ") + cudaGetErrorString(cudaGetLastError());
            st->cleanup();
            return false;
        }
    }

    // Create independent per-group bounce streams (d2h_stream[gi] on last_dev, h2d_stream[gi] on grp_dev[gi])
    // so sibling groups sharing a pool (e.g. G0 & G1 on Stage 0) NEVER serialize DMAs on one FIFO stream.
    static std::atomic<bool> s_log_d2h_prio{false};
    static std::atomic<bool> s_log_h2d_prio{false};
    st->d2h_stream.resize(static_cast<size_t>(n_groups), nullptr);
    st->h2d_stream.resize(static_cast<size_t>(n_groups), nullptr);
    bool any_bounce = false;
    for (int gi = 0; gi < n_groups; ++gi) {
        const int gp = plan.active ? plan.pool_for_group(gi) : 0;
        if (gp < 0 || gp >= res.n_pools) continue;
        if (res.pool_needs_d2h_stream[gp]) {
            any_bounce = true;
            const strata::core::OnDevice on_last(last_dev);
            if (mtp_agx_create_stream(&st->d2h_stream[static_cast<size_t>(gi)], &s_log_d2h_prio, "d2h_stream") != cudaSuccess) {
                err = "group mtp init: d2h_stream creation failed for group " + std::to_string(gi);
                st->cleanup();
                return false;
            }
        }
        if (res.pool_needs_h2d_stream[gp]) {
            const int gd = res.pool_dev[gp];
            st->grp_dev[static_cast<size_t>(gi)] = gd;
            const strata::core::OnDevice on_g(gd);
            if (mtp_agx_create_stream(&st->h2d_stream[static_cast<size_t>(gi)], &s_log_h2d_prio, "h2d_stream") != cudaSuccess) {
                err = "group mtp init: h2d_stream creation failed for group " + std::to_string(gi);
                st->cleanup();
                return false;
            }
        }
    }

    const size_t grp_bytes = static_cast<size_t>(max_group_rows) * row_bytes;
    for (int gi = 0; gi < n_groups; ++gi) {
        const int gp = plan.active ? plan.pool_for_group(gi) : 0;
        const int gd = st->pool_dev[static_cast<size_t>(gp)];
        const GroupResidualTransferKind xk = st->pool_xfer_kind[static_cast<size_t>(gp)];
        const int ev_dev = group_mtp_ev_copied_device(last_dev, gd, xk);
        st->grp_pool[static_cast<size_t>(gi)] = gp;
        st->grp_dev[static_cast<size_t>(gi)] = gd;
        const int gl_slot = (plan.active && gi < GroupDistMtpPlan::kMaxGroups && plan.group_leader_slots[gi] >= 0)
                                ? plan.group_leader_slots[gi]
                                : st->pool_leader_slot[static_cast<size_t>(gp)];
        st->grp_leader_slot[static_cast<size_t>(gi)] = gl_slot;
        st->ev_copied_dev[static_cast<size_t>(gi)] = ev_dev;
        st->ev_wide_dev[static_cast<size_t>(gi)] = gd;
        {
            const strata::core::OnDevice on_g(gd);
            if (cudaMalloc(reinterpret_cast<void**>(&st->grp_R[static_cast<size_t>(gi)]), grp_bytes) != cudaSuccess ||
                cudaEventCreateWithFlags(&st->ev_wide[static_cast<size_t>(gi)], cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&st->grp_wide_out_drafts[static_cast<size_t>(gi)]),
                              2u * Impl::kWideOutMaxElems * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
                err = std::string("group mtp init: ") + cudaGetErrorString(cudaGetLastError());
                st->cleanup();
                return false;
            }
            // Contiguous `[out_ids(kWideOutMaxElems)][out_probs(kWideOutMaxElems)]` enables 1 packed D2H.
            st->grp_wide_out_probs[static_cast<size_t>(gi)] =
                reinterpret_cast<float*>(st->grp_wide_out_drafts[static_cast<size_t>(gi)] + Impl::kWideOutMaxElems);
            if (env().mtp_reuse_qsa_index) {
                const size_t qsa_bytes = static_cast<size_t>(st->grp_qsa_sel_slots) *
                                         static_cast<size_t>(cuda::kMtpQsaReuseHalfInts) * sizeof(int32_t);
                if (cudaMalloc(reinterpret_cast<void**>(&st->grp_qsa_sel[static_cast<size_t>(gi)]), qsa_bytes) == cudaSuccess) {
                    if (cudaMemset(st->grp_qsa_sel[static_cast<size_t>(gi)], 0xff, qsa_bytes) != cudaSuccess) {
                        (void) cudaGetLastError();
                        (void) cudaFree(st->grp_qsa_sel[static_cast<size_t>(gi)]);
                        st->grp_qsa_sel[static_cast<size_t>(gi)] = nullptr;
                    }
                } else {
                    (void) cudaGetLastError();
                    st->grp_qsa_sel[static_cast<size_t>(gi)] = nullptr;
                }
            }
        }
        {
            const strata::core::OnDevice on_ev(ev_dev);
            if (cudaEventCreateWithFlags(&st->ev_copied[static_cast<size_t>(gi)], cudaEventDisableTiming) != cudaSuccess) {
                err = std::string("group mtp init event: ") + cudaGetErrorString(cudaGetLastError());
                st->cleanup();
                return false;
            }
        }
    }

    if (any_bounce) {
        st->grp_src_R.resize(static_cast<size_t>(n_groups), nullptr);
        st->grp_host_R.resize(static_cast<size_t>(n_groups), nullptr);
        st->ev_s3.resize(static_cast<size_t>(n_groups), nullptr);
        st->ev_d2h.resize(static_cast<size_t>(n_groups), nullptr);
        st->h2d_recorded.resize(static_cast<size_t>(n_groups), 0);
        const strata::core::OnDevice on_last(last_dev);
        for (int gi = 0; gi < n_groups; ++gi) {
            const int gp = st->grp_pool[static_cast<size_t>(gi)];
            if (st->pool_xfer_kind[static_cast<size_t>(gp)] != GroupResidualTransferKind::AsyncPinnedHostBounce) {
                continue;
            }
            if (cudaMalloc(reinterpret_cast<void**>(&st->grp_src_R[static_cast<size_t>(gi)]), grp_bytes) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&st->grp_host_R[static_cast<size_t>(gi)]), grp_bytes,
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&st->ev_s3[static_cast<size_t>(gi)], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&st->ev_d2h[static_cast<size_t>(gi)], cudaEventDisableTiming) != cudaSuccess) {
                err = std::string("group mtp xdev init: ") + cudaGetErrorString(cudaGetLastError());
                st->cleanup();
                return false;
            }
        }
    }

    // Optional GPU-Resident Rolling N-Gram Hash-Trie (`STRATA_GPU_SAM_TRIE=1`, default=0).
    // Strictly placed on `last_dev` with fail-closed >= 750 MiB remaining free VRAM headroom after
    // allocating the 26.003 MiB arena (0.00 MiB allocated on any other GPU or when headroom is short).
    // Under `STRATA_MTP_FAST_STAGE=1`, bare `mtp_full_chain_graph=1` does NOT implicitly enable GPU SAM.
    const bool fast_stage = mtp_fast_stage_enabled_agx();
    const bool explicit_sam_want =
        env().gpu_sam_trie || env().gpu_sam_arctic_shared || shared_swarm_on || env().mtp_sam_direct_handoff;
    if (fast_stage && env().mtp_full_chain_graph && !explicit_sam_want && last_dev >= 0) {
        std::fprintf(stderr,
                     "strata-agx gpu-sam: STRATA_MTP_FULL_CHAIN_GRAPH=1 requested without explicit SAM flags "
                     "(STRATA_GPU_SAM_TRIE/STRATA_GPU_SAM_ARCTIC_SHARED/STRATA_MTP_SAM_DIRECT_HANDOFF); "
                     "fail-closed off under STRATA_MTP_FAST_STAGE=1 (0.00 MiB GPU SAM VRAM)\n");
    }
    if (mtp_gpu_sam_init_requested_agx(fast_stage, env().gpu_sam_trie, env().gpu_sam_arctic_shared,
                                       shared_swarm_on, env().mtp_sam_direct_handoff,
                                       env().mtp_full_chain_graph) && last_dev >= 0) {
        const strata::core::OnDevice on_last(last_dev);
        size_t free_b = 0, total_b = 0;
        const bool want_arctic = env().gpu_sam_arctic_shared || shared_swarm_on;
        const uint64_t need_floor = kGpuSamTotalVramBytes + Impl::kGpuSamMinRemainingVramBytes;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            static_cast<uint64_t>(free_b) >= need_floor) {
            const size_t acc_ring_bytes =
                static_cast<size_t>(Impl::kSamAccRings) * static_cast<size_t>(kGpuSamMaxSlots) *
                static_cast<size_t>(kGpuSamMaxIngestStep) * sizeof(int32_t);
            st->sam_done_ev.resize(static_cast<size_t>(n_groups), nullptr);
            st->sam_cond_recorded.resize(static_cast<size_t>(n_groups), 0);
            st->sam_async_pending.resize(static_cast<size_t>(n_groups), 0);
            st->sam_async_n_slots.resize(static_cast<size_t>(n_groups), 0);
            st->sam_async_lb_n.resize(static_cast<size_t>(n_groups), 0);
            st->sam_async_slot_ids.resize(static_cast<size_t>(n_groups));
            st->sam_async_active_map.resize(static_cast<size_t>(n_groups));
            auto make_sam_stream = [&]() noexcept -> bool {
                static std::atomic<bool> s_log_sam_green_prio{false};
                static std::atomic<bool> s_log_sam_prio{false};
                if (green_pool != nullptr && green_pool->active()) {
                    if (const auto* gp = green_pool->partition_for_device(last_dev)) {
                        int sam_plo = 0;
                        const int sam_prio = mtp_agx_stream_prio_level(&sam_plo);
                        if (gp->create_decode_stream(&st->gpu_sam_stream, sam_prio) && st->gpu_sam_stream != nullptr) {
                            if (sam_prio != 0) {
                                mtp_agx_log_stream_prio(s_log_sam_green_prio, "gpu_sam_stream(green)",
                                                        st->gpu_sam_stream, sam_prio, sam_plo);
                            }
                            return true;
                        }
                        st->gpu_sam_stream = nullptr;
                        (void) cudaGetLastError();
                    }
                }
                return mtp_agx_create_stream(&st->gpu_sam_stream, &s_log_sam_prio, "gpu_sam_stream") == cudaSuccess;
            };
            bool ok_sam =
                make_sam_stream() &&
                cudaEventCreateWithFlags(&st->sam_sync_ev, cudaEventDisableTiming) == cudaSuccess &&
                st->gpu_sam_pool.init(last_dev, static_cast<void*>(st->gpu_sam_stream), want_arctic) &&
                cudaMalloc(reinterpret_cast<void**>(&st->d_sam_acc), acc_ring_bytes) == cudaSuccess &&
                cudaHostAlloc(reinterpret_cast<void**>(&st->h_sam_acc), acc_ring_bytes, cudaHostAllocPortable) == cudaSuccess &&
                cudaHostAlloc(reinterpret_cast<void**>(&st->h_sam_out), kGpuSamOutBytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostAlloc(reinterpret_cast<void**>(&st->h_sam_grp),
                              static_cast<size_t>(n_groups) * kGpuSamGroupFlagBytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&st->m_sam_out), st->h_sam_out, 0) == cudaSuccess &&
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&st->m_sam_grp), st->h_sam_grp, 0) == cudaSuccess;
            if (ok_sam && env().mtp_sam_direct_handoff && cuda::gpu_sam_cond_graph_supported_agx()) {
                ok_sam = cudaHostAlloc(reinterpret_cast<void**>(&st->h_sam_cond_lb),
                                       static_cast<size_t>(n_groups) * sizeof(GpuSamLookupBatch),
                                       cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                         cudaHostGetDevicePointer(reinterpret_cast<void**>(&st->m_sam_cond_lb),
                                                  st->h_sam_cond_lb, 0) == cudaSuccess;
                if (ok_sam) {
                    for (int g_i = 0; g_i < n_groups; ++g_i) {
                        st->h_sam_cond_lb[g_i] = GpuSamLookupBatch{};
                    }
                }
            }
            for (int r = 0; ok_sam && r < Impl::kSamAccRings; ++r) {
                ok_sam = cudaEventCreateWithFlags(&st->sam_h2d_ev[static_cast<size_t>(r)], cudaEventDisableTiming) == cudaSuccess;
            }
            for (int gi = 0; ok_sam && gi < n_groups; ++gi) {
                ok_sam = cudaEventCreateWithFlags(&st->sam_done_ev[static_cast<size_t>(gi)], cudaEventDisableTiming) == cudaSuccess;
            }
            ok_sam = ok_sam && (cudaStreamSynchronize(st->gpu_sam_stream) == cudaSuccess);
            if (ok_sam) {
                std::memset(st->h_sam_out, 0, kGpuSamOutBytes);
                std::memset(st->h_sam_grp, 0, static_cast<size_t>(n_groups) * kGpuSamGroupFlagBytes);
                st->gpu_sam_on = true;
                st->gpu_sam_arctic_on = want_arctic;
                st->gpu_sam_shared_swarm_on = shared_swarm_on;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
                st->gpu_sam_direct_handoff_on = env().mtp_sam_direct_handoff;
#else
                st->gpu_sam_direct_handoff_on = false;
#endif
                std::fprintf(stderr,
                             "strata-agx gpu-sam: STRATA_GPU_SAM_TRIE=1 active on CUDA%d "
                             "(zero-D2H mapped outputs, arctic_shared=%d, shared_swarm_tenant=%d, "
                             "direct_handoff=%d, arena=%.3f MiB, post-alloc free=%.0f MiB >= 750 MiB floor)\n",
                             last_dev,
                             st->gpu_sam_arctic_on ? 1 : 0,
                             st->gpu_sam_shared_swarm_on ? 1 : 0,
                             st->gpu_sam_direct_handoff_on ? 1 : 0,
                             static_cast<double>(kGpuSamTotalVramBytes) / (1024.0 * 1024.0),
                             static_cast<double>(static_cast<uint64_t>(free_b) - kGpuSamTotalVramBytes) / (1024.0 * 1024.0));
            } else {
                (void) cudaGetLastError();
                if (st->sam_sync_ev != nullptr) {
                    (void) cudaEventDestroy(st->sam_sync_ev);
                    st->sam_sync_ev = nullptr;
                }
                st->sam_last_stream = nullptr;
                if (st->gpu_sam_stream != nullptr) {
                    (void) cudaStreamSynchronize(st->gpu_sam_stream);
                    (void) cudaStreamDestroy(st->gpu_sam_stream);
                    st->gpu_sam_stream = nullptr;
                }
                for (auto& e : st->sam_h2d_ev) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
                for (auto& e : st->sam_done_ev) { if (e) { (void) cudaEventDestroy(e); e = nullptr; } }
                st->sam_done_ev.clear();
                if (st->d_sam_acc != nullptr) { (void) cudaFree(st->d_sam_acc); st->d_sam_acc = nullptr; }
                if (st->h_sam_acc != nullptr) { (void) cudaFreeHost(st->h_sam_acc); st->h_sam_acc = nullptr; }
                if (st->h_sam_out != nullptr) { (void) cudaFreeHost(st->h_sam_out); st->h_sam_out = nullptr; st->m_sam_out = nullptr; }
                if (st->h_sam_grp != nullptr) { (void) cudaFreeHost(st->h_sam_grp); st->h_sam_grp = nullptr; st->m_sam_grp = nullptr; }
                if (st->h_sam_cond_lb != nullptr) { (void) cudaFreeHost(st->h_sam_cond_lb); st->h_sam_cond_lb = nullptr; st->m_sam_cond_lb = nullptr; }
                st->gpu_sam_pool.destroy();
                std::fprintf(stderr,
                             "strata-agx gpu-sam: STRATA_GPU_SAM_TRIE=1 init failed on CUDA%d; fail-closed off\n",
                             last_dev);
            }
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr,
                         "strata-agx gpu-sam: STRATA_GPU_SAM_TRIE=1 skipped on CUDA%d "
                         "(free=%.0f MiB < %.0f MiB required for 26.003 MiB + 750 MiB floor)\n",
                         last_dev,
                         static_cast<double>(free_b) / (1024.0 * 1024.0),
                         static_cast<double>(need_floor) / (1024.0 * 1024.0));
        }
    }

    st->is_active = true;
    impl_ = std::move(st);
    return true;
}

void GroupMtpStageState::record_kv_skip_event(int gi, int slot_idx, int dev, void* slot_stream) noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups || slot_stream == nullptr) return;
    if (slot_idx < 0 || slot_idx >= impl_->n_slots ||
        impl_->slot_kv_skip_ev[static_cast<size_t>(slot_idx)] == nullptr ||
        impl_->slot_kv_skip_dev[static_cast<size_t>(slot_idx)] != dev) {
        const strata::core::OnDevice on_d(dev);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(slot_stream));
        return;
    }
    const strata::core::OnDevice on_d(dev);
    cudaEvent_t ev = impl_->slot_kv_skip_ev[static_cast<size_t>(slot_idx)];
    if (cudaEventRecord(ev, static_cast<cudaStream_t>(slot_stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(slot_stream));
        return;
    }
    std::lock_guard<std::mutex> lk(impl_->done_mu);
    impl_->grp_kv_skip_slots[static_cast<size_t>(gi)].push_back(slot_idx);
}

void GroupMtpStageState::record_fallback_chain_event(int gi, int slot_idx, int dev, void* slot_stream) noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups || slot_stream == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(impl_->done_mu);
        if (slot_idx >= 0 && slot_idx < impl_->n_slots) {
            impl_->grp_chain_poll_slots[static_cast<size_t>(gi)].push_back(slot_idx);
        }
    }
    if (slot_idx < 0 || slot_idx >= impl_->n_slots ||
        impl_->slot_chain_ev[static_cast<size_t>(slot_idx)] == nullptr ||
        impl_->slot_chain_dev[static_cast<size_t>(slot_idx)] != dev) {
        const strata::core::OnDevice on_d(dev);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(slot_stream));
        return;
    }
    const strata::core::OnDevice on_d(dev);
    cudaEvent_t ev = impl_->slot_chain_ev[static_cast<size_t>(slot_idx)];
    if (cudaEventRecord(ev, static_cast<cudaStream_t>(slot_stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(slot_stream));
        return;
    }
    std::lock_guard<std::mutex> lk(impl_->done_mu);
    impl_->grp_chain_slots[static_cast<size_t>(gi)].push_back(slot_idx);
}

std::vector<int> GroupMtpStageState::take_fallback_chain_poll_slots(int gi) {
    std::vector<int> out;
    if (!impl_ || gi < 0 || gi >= impl_->n_groups) return out;
    std::lock_guard<std::mutex> lk(impl_->done_mu);
    out.swap(impl_->grp_chain_poll_slots[static_cast<size_t>(gi)]);
    return out;
}

void GroupMtpStageState::wait_group_idle(int gi) noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups) return;
    {
        std::unique_lock<std::mutex> lk(impl_->done_mu);
        impl_->done_cv.wait(lk, [&] { return impl_->grp_inflight[static_cast<size_t>(gi)] == 0; });
    }
    impl_->drain_wide_event_group(gi);
    impl_->drain_kv_skip_group(gi);
    impl_->drain_fallback_chain_group(gi);
}

void GroupMtpStageState::wait_group_worker_idle(int gi) noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups) return;
    std::unique_lock<std::mutex> lk(impl_->done_mu);
    impl_->done_cv.wait(lk, [&] { return impl_->grp_inflight[static_cast<size_t>(gi)] == 0; });
}

const int32_t* GroupMtpStageState::copy_group_qsa_sel_slot(int gi, int slot_in_group,
                                                           const int32_t* src_row_on_last,
                                                           int cap, void* last_stream) noexcept {
    if (!impl_ || !impl_->is_active || !env().mtp_reuse_qsa_index ||
        gi < 0 || gi >= impl_->n_groups || slot_in_group < 0 || slot_in_group >= impl_->grp_qsa_sel_slots ||
        src_row_on_last == nullptr || cap <= 0 || last_stream == nullptr) {
        return nullptr;
    }
    int32_t* base = (static_cast<size_t>(gi) < impl_->grp_qsa_sel.size())
                        ? impl_->grp_qsa_sel[static_cast<size_t>(gi)]
                        : nullptr;
    if (base == nullptr) return nullptr;
    const int gp = impl_->grp_pool[static_cast<size_t>(gi)];
    const int dst_dev = impl_->grp_dev[static_cast<size_t>(gi)];
    const bool use_p2p = (gp >= 0 && gp < Impl::kMaxPools && impl_->pool_use_p2p[static_cast<size_t>(gp)] != 0);
    if (dst_dev != impl_->last_dev && !use_p2p) {
        // Non-P2P host-bounce pool: stay on exact dense fallback (zero extra H2D/D2H traffic).
        return nullptr;
    }
    cudaStream_t s3 = static_cast<cudaStream_t>(last_stream);
    // Order s3 behind any prior readers of grp_qsa_sel[gi] / grp_R[gi] on GPU (idempotent with copy_group_residuals).
    if (!impl_->stream_wait_group_prev_events(gi, impl_->last_dev, s3)) {
        return nullptr;
    }
    const int cp_n = (std::min)(cap, 2051);
    int32_t* dst = base + static_cast<size_t>(slot_in_group) * static_cast<size_t>(cuda::kMtpQsaReuseHalfInts);
    const strata::core::OnDevice on_last(impl_->last_dev);
    const cudaError_t ce = (dst_dev == impl_->last_dev)
                               ? cudaMemcpyAsync(dst, src_row_on_last, static_cast<size_t>(cp_n) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToDevice, s3)
                               : cudaMemcpyPeerAsync(dst, dst_dev, src_row_on_last, impl_->last_dev,
                                                     static_cast<size_t>(cp_n) * sizeof(int32_t), s3);
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return dst;
}

void GroupMtpStageState::wait_pool_idle(int pool_idx) noexcept {
    if (!impl_ || pool_idx < 0 || pool_idx >= impl_->n_pools) return;
    {
        std::unique_lock<std::mutex> lk(impl_->done_mu);
        impl_->done_cv.wait(lk, [&] {
            for (int g = 0; g < impl_->n_groups; ++g) {
                if (impl_->grp_pool[static_cast<size_t>(g)] == pool_idx &&
                    impl_->grp_inflight[static_cast<size_t>(g)] > 0) {
                    return false;
                }
            }
            return true;
        });
    }
    for (int g = 0; g < impl_->n_groups; ++g) {
        if (impl_->grp_pool[static_cast<size_t>(g)] != pool_idx) continue;
        impl_->drain_wide_event_group(g);
        impl_->drain_kv_skip_group(g);
        impl_->drain_fallback_chain_group(g);
    }
}

void GroupMtpStageState::wait_all_idle() noexcept {
    if (!impl_) return;
    {
        std::unique_lock<std::mutex> lk(impl_->done_mu);
        impl_->done_cv.wait(lk, [&] {
            for (int cnt : impl_->grp_inflight) {
                if (cnt > 0) return false;
            }
            return true;
        });
    }
    for (int gi = 0; gi < impl_->n_groups; ++gi) {
        impl_->drain_wide_event_group(gi);
        impl_->drain_kv_skip_group(gi);
        impl_->drain_fallback_chain_group(gi);
    }
}

bool GroupMtpStageState::copy_group_residuals(int gi, int dst_dev, const float* src_on_last, int n_rows,
                                              void* last_stream, std::string& err) {
    if (!impl_ || !impl_->is_active || gi < 0 || gi >= impl_->n_groups || n_rows <= 0) {
        err = "group mtp: invalid group residual copy";
        return false;
    }
    if (n_rows > impl_->max_group_rows) {
        err = "group mtp: n_rows exceeds max_group_rows";
        return false;
    }
    if (dst_dev != impl_->grp_dev[static_cast<size_t>(gi)]) {
        err = "group mtp: dst_dev mismatch for group";
        return false;
    }
    const int gp = impl_->grp_pool[static_cast<size_t>(gi)];
    const bool use_p2p = (gp >= 0 && gp < Impl::kMaxPools && impl_->pool_use_p2p[static_cast<size_t>(gp)] != 0);
    const GroupResidualTransferPlan tp = plan_group_residual_transfer(
        impl_->last_dev, dst_dev, n_rows, impl_->row_bytes, use_p2p);
    auto x570_mtp_lease = x570_maybe_acquire_uplink_lease_agx(
        impl_->last_dev, dst_dev, X570TrafficPriority::HighDecodeMtp, tp.copy_bytes, last_stream);
    cudaStream_t s3 = static_cast<cudaStream_t>(last_stream);

    if (tp.kind == GroupResidualTransferKind::SameDeviceSingleD2D) {
        if (!impl_->stream_wait_group_prev_events(gi, impl_->last_dev, s3)) {
            err = "group mtp same-dev prev wait failed";
            return false;
        }
        const strata::core::OnDevice on_last(impl_->last_dev);
        if (cudaMemcpyAsync(impl_->grp_R[static_cast<size_t>(gi)], src_on_last, tp.copy_bytes,
                            cudaMemcpyDeviceToDevice, s3) != cudaSuccess ||
            cudaEventRecord(impl_->ev_copied[static_cast<size_t>(gi)], s3) != cudaSuccess) {
            err = std::string("group mtp same-dev copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    if (tp.kind == GroupResidualTransferKind::DirectPeerD2D) {
        // Direct BAR1-P2P (authorized per-pair by STRATA_P2P_HOP_MASK): GPU-ordered prev wait + single async peer copy on s3.
        if (!impl_->stream_wait_group_prev_events(gi, impl_->last_dev, s3)) {
            err = "group mtp direct-p2p prev wait failed";
            return false;
        }
        const strata::core::OnDevice on_last(impl_->last_dev);
        if (cudaMemcpyPeerAsync(impl_->grp_R[static_cast<size_t>(gi)], dst_dev,
                                src_on_last, impl_->last_dev, tp.copy_bytes, s3) != cudaSuccess ||
            cudaEventRecord(impl_->ev_copied[static_cast<size_t>(gi)], s3) != cudaSuccess) {
            err = std::string("group mtp direct-p2p copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }

    // Cross-device async pinned host-bounce (3-stage pipelined DMA on per-group independent streams):
    //   1) last_dev s3:              wait(ev_d2h_prev) -> D2D -> grp_src_R[gi] + ev_s3[gi]
    //   2) last_dev d2h_stream[gi]:  wait(ev_copied_prev, ev_s3) -> D2H -> grp_host_R[gi] + ev_d2h[gi]
    //   3) dst_dev  h2d_stream[gi]:  wait(ev_d2h) -> H2D -> grp_R[gi] + ev_copied[gi]
    cudaStream_t grp_d2h = (static_cast<size_t>(gi) < impl_->d2h_stream.size())
                               ? impl_->d2h_stream[static_cast<size_t>(gi)]
                               : nullptr;
    cudaStream_t grp_h2d = (static_cast<size_t>(gi) < impl_->h2d_stream.size())
                               ? impl_->h2d_stream[static_cast<size_t>(gi)]
                               : nullptr;
    if (grp_d2h == nullptr || grp_h2d == nullptr || dst_dev != impl_->grp_dev[static_cast<size_t>(gi)]) {
        err = "group mtp: async host-bounce per-group stream mismatch";
        return false;
    }
    const bool bounce_kick = impl_->bounce_kick_on;
    {
        const strata::core::OnDevice on_last(impl_->last_dev);
        if (impl_->h2d_recorded[static_cast<size_t>(gi)] &&
            cudaStreamWaitEvent(s3, impl_->ev_d2h[static_cast<size_t>(gi)], 0) != cudaSuccess) {
            err = "group mtp: S3 src-buffer reuse wait failed";
            return false;
        }
        if (cudaMemcpyAsync(impl_->grp_src_R[static_cast<size_t>(gi)], src_on_last, tp.copy_bytes,
                            cudaMemcpyDeviceToDevice, s3) != cudaSuccess ||
            cudaEventRecord(impl_->ev_s3[static_cast<size_t>(gi)], s3) != cudaSuccess) {
            err = "group mtp: S3 residual capture failed";
            return false;
        }
        if (bounce_kick) {
            (void) cudaStreamQuery(s3);
        }
        if (impl_->h2d_recorded[static_cast<size_t>(gi)] &&
            cudaStreamWaitEvent(grp_d2h, impl_->ev_copied[static_cast<size_t>(gi)], 0) != cudaSuccess) {
            err = "group mtp: D2H bounce reuse wait failed";
            return false;
        }
        if (cudaStreamWaitEvent(grp_d2h, impl_->ev_s3[static_cast<size_t>(gi)], 0) != cudaSuccess ||
            cudaMemcpyAsync(impl_->grp_host_R[static_cast<size_t>(gi)],
                            impl_->grp_src_R[static_cast<size_t>(gi)], tp.copy_bytes,
                            cudaMemcpyDeviceToHost, grp_d2h) != cudaSuccess ||
            cudaEventRecord(impl_->ev_d2h[static_cast<size_t>(gi)], grp_d2h) != cudaSuccess) {
            err = "group mtp: async pinned host-bounce D2H failed";
            return false;
        }
        if (bounce_kick) {
            (void) cudaStreamQuery(grp_d2h);
        }
    }
    {
        if (!impl_->stream_wait_group_prev_events(gi, dst_dev, grp_h2d)) {
            err = "group mtp: async host-bounce prev wait failed";
            return false;
        }
        const strata::core::OnDevice on_peer(dst_dev);
        if (cudaStreamWaitEvent(grp_h2d, impl_->ev_d2h[static_cast<size_t>(gi)], 0) != cudaSuccess ||
            cudaMemcpyAsync(impl_->grp_R[static_cast<size_t>(gi)],
                            impl_->grp_host_R[static_cast<size_t>(gi)], tp.copy_bytes,
                            cudaMemcpyHostToDevice, grp_h2d) != cudaSuccess ||
            cudaEventRecord(impl_->ev_copied[static_cast<size_t>(gi)], grp_h2d) != cudaSuccess) {
            err = "group mtp: async pinned host-bounce H2D failed";
            return false;
        }
        if (bounce_kick) {
            (void) cudaStreamQuery(grp_h2d);
        }
    }
    impl_->h2d_recorded[static_cast<size_t>(gi)] = 1;
    return true;
}

bool GroupMtpStageState::copy_slot_residual_async(int slot_idx, int dst_dev, float* dst_on_slot_dev,
                                                  const float* src_on_last, int n_rows,
                                                  void* last_stream, void* out_event,
                                                  std::string& err) {
    if (!impl_ || !impl_->is_active || dst_on_slot_dev == nullptr || src_on_last == nullptr ||
        n_rows <= 0 || last_stream == nullptr) {
        err = "group mtp: invalid cross-pool slot residual copy";
        return false;
    }
    const size_t copy_bytes = static_cast<size_t>(n_rows) * impl_->row_bytes;
    cudaStream_t s3 = static_cast<cudaStream_t>(last_stream);
    cudaEvent_t ev = static_cast<cudaEvent_t>(out_event);
    const strata::core::OnDevice on_last(impl_->last_dev);

    if (dst_dev == impl_->last_dev) {
        if (cudaMemcpyAsync(dst_on_slot_dev, src_on_last, copy_bytes, cudaMemcpyDeviceToDevice, s3) != cudaSuccess ||
            (ev != nullptr && cudaEventRecord(ev, s3) != cudaSuccess)) {
            err = std::string("group mtp cross-pool same-dev copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }

    const int sp = impl_->plan.active ? impl_->plan.pool_for_slot(slot_idx) : 0;
    const bool use_p2p = (sp >= 0 && sp < Impl::kMaxPools && impl_->pool_use_p2p[static_cast<size_t>(sp)] != 0);
    if (use_p2p) {
        if (cudaMemcpyPeerAsync(dst_on_slot_dev, dst_dev, src_on_last, impl_->last_dev, copy_bytes, s3) != cudaSuccess ||
            (ev != nullptr && cudaEventRecord(ev, s3) != cudaSuccess)) {
            err = std::string("group mtp cross-pool peer copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }

    // Non-P2P cross-GPU fallback (0 B persistent VRAM): stream-ordered host bounce.
    std::vector<uint8_t> bounce(copy_bytes);
    if (cudaMemcpyAsync(bounce.data(), src_on_last, copy_bytes, cudaMemcpyDeviceToHost, s3) != cudaSuccess ||
        cudaStreamSynchronize(s3) != cudaSuccess) {
        err = std::string("group mtp cross-pool host bounce D2H: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    {
        const strata::core::OnDevice on_dst(dst_dev);
        if (cudaMemcpy(dst_on_slot_dev, bounce.data(), copy_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("group mtp cross-pool host bounce H2D: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (ev != nullptr && cudaEventRecord(ev, s3) != cudaSuccess) {
        err = std::string("group mtp cross-pool bounce event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

const float* GroupMtpStageState::group_R(int gi) const noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups) return nullptr;
    return impl_->grp_R[static_cast<size_t>(gi)];
}

void* GroupMtpStageState::group_event(int gi) const noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups) return nullptr;
    return static_cast<void*>(impl_->ev_copied[static_cast<size_t>(gi)]);
}

void* GroupMtpStageState::group_wide_event(int gi) const noexcept {
    if (!impl_ || gi < 0 || gi >= impl_->n_groups) return nullptr;
    return static_cast<void*>(impl_->ev_wide[static_cast<size_t>(gi)]);
}

const float* GroupMtpStageState::stage_rows_for_device(int dst_dev, int last_dev,
                                                       const float* src_on_last, int n_rows,
                                                       std::string& err) {
    if (dst_dev == last_dev || src_on_last == nullptr || n_rows <= 0) return src_on_last;
    if (!impl_) {
        err = "group mtp: cross-device staging requires initialized GroupMtpStageState";
        return nullptr;
    }
    const int p_idx = impl_->find_pool_for_dev(dst_dev);
    const int slot_p = (p_idx >= 0 && p_idx < Impl::kMaxPools) ? p_idx : 0;
    const bool use_p2p = (p_idx >= 0 && p_idx < Impl::kMaxPools &&
                          impl_->pool_use_p2p[static_cast<size_t>(p_idx)] != 0);

    const size_t need_rows = static_cast<size_t>(n_rows);
    const size_t bytes = need_rows * impl_->row_bytes;
    if (!use_p2p && need_rows > impl_->sync_host_cap_rows) {
        if (impl_->sync_host_R != nullptr) { (void) cudaFreeHost(impl_->sync_host_R); impl_->sync_host_R = nullptr; }
        const size_t alloc_rows = (std::max)(need_rows, static_cast<size_t>(64));
        const size_t alloc_bytes = alloc_rows * impl_->row_bytes;
        if (cudaHostAlloc(reinterpret_cast<void**>(&impl_->sync_host_R), alloc_bytes, cudaHostAllocPortable) != cudaSuccess) {
            err = "group mtp: sync bounce host alloc failed";
            impl_->sync_host_cap_rows = 0;
            return nullptr;
        }
        impl_->sync_host_cap_rows = alloc_rows;
    }

    float*& peer_buf = impl_->sync_peer_R[static_cast<size_t>(slot_p)];
    size_t& peer_cap = impl_->sync_peer_cap_rows[static_cast<size_t>(slot_p)];
    int& peer_dev = impl_->sync_peer_dev[static_cast<size_t>(slot_p)];
    if (need_rows > peer_cap || peer_dev != dst_dev) {
        if (peer_buf != nullptr && peer_dev >= 0) {
            const strata::core::OnDevice on_old(peer_dev);
            (void) cudaDeviceSynchronize();
            (void) cudaFree(peer_buf);
            peer_buf = nullptr;
        }
        const size_t alloc_rows = (std::max)(need_rows, static_cast<size_t>(64));
        const size_t alloc_bytes = alloc_rows * impl_->row_bytes;
        {
            const strata::core::OnDevice on_dst(dst_dev);
            if (cudaMalloc(reinterpret_cast<void**>(&peer_buf), alloc_bytes) != cudaSuccess) {
                err = "group mtp: sync bounce device alloc failed on CUDA" + std::to_string(dst_dev);
                peer_cap = 0;
                return nullptr;
            }
        }
        peer_cap = alloc_rows;
        peer_dev = dst_dev;
    }

    if (use_p2p) {
        {
            const strata::core::OnDevice on_src(last_dev);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = std::string("group mtp sync src device: ") + cudaGetErrorString(cudaGetLastError());
                return nullptr;
            }
        }
        if (cudaMemcpyPeer(peer_buf, dst_dev, src_on_last, last_dev, bytes) != cudaSuccess) {
            err = std::string("group mtp sync direct-p2p: ") + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        return peer_buf;
    }
    {
        const strata::core::OnDevice on_src(last_dev);
        // `ver.final_R_all()` and `last_pf.on_multi_chunk` produce rows on non-blocking CUDA streams;
        // synchronize `last_dev` before stream-0 D2H copy so the bounce never races a pending kernel.
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("group mtp sync src device: ") + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        if (cudaMemcpy(impl_->sync_host_R, src_on_last, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = std::string("group mtp sync D2H: ") + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
    }
    {
        const strata::core::OnDevice on_dst(dst_dev);
        if (cudaMemcpy(peer_buf, impl_->sync_host_R, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("group mtp sync H2D: ") + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
    }
    return peer_buf;
}

bool GroupMtpStageState::badmit_async_pool_ready(int dst_dev, int last_dev) const noexcept {
    if (dst_dev < 0 || last_dev < 0) return false;
    if (dst_dev == last_dev) return true;
    if (!impl_) return false;
    const int p_idx = impl_->find_pool_for_dev(dst_dev);
    if (p_idx < 0 || p_idx >= Impl::kMaxPools) return false;
    return impl_->pool_use_p2p[static_cast<size_t>(p_idx)] != 0u;
}

const float* GroupMtpStageState::badmit_async_stage_rows(int dst_dev, int last_dev,
                                                         const float* src_on_last,
                                                         size_t bytes, void* mtp_stream,
                                                         int& out_pool, int& out_slot,
                                                         int n_slots,
                                                         void* r_ready_stream) noexcept {
    out_pool = -1;
    out_slot = 0;
    if (dst_dev < 0 || last_dev < 0 || src_on_last == nullptr || bytes == 0u) return nullptr;
    if (!impl_) {
        // Solo / non-group-dist path: lazy-create lightweight Impl owned by serve()'s GroupMtpStageState.
        impl_ = std::make_unique<Impl>();
        impl_->last_dev = last_dev;
        impl_->n_pools = 1;
        impl_->pool_dev[0] = last_dev;
        impl_->pool_use_p2p[0] = 1u;
    }
    int p_idx = -1;
    if (dst_dev == last_dev) {
        p_idx = impl_->find_pool_for_dev(dst_dev);
        if (p_idx < 0 || p_idx >= Impl::kMaxPools) p_idx = 0;
    } else {
        p_idx = impl_->find_pool_for_dev(dst_dev);
        if (p_idx < 0 || p_idx >= Impl::kMaxPools) return nullptr;
        if (impl_->pool_use_p2p[static_cast<size_t>(p_idx)] == 0u) return nullptr;
    }

    auto mtp_s = static_cast<cudaStream_t>(mtp_stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (mtp_s != nullptr && cudaStreamIsCapturing(mtp_s, &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
        return nullptr;
    }

    auto& br = impl_->badmit_rings[static_cast<size_t>(p_idx)];
    if (br.dev >= 0 && br.dev != dst_dev) {
        // Rebind ring if device assignment changed cleanly.
        const strata::core::OnDevice on_old(br.dev);
        for (int s = 0; s < Impl::kBadmitRingSlots; ++s) {
            if (br.has_pending[s] && br.mtp_done[s] != nullptr) (void) cudaEventSynchronize(br.mtp_done[s]);
            br.has_pending[s] = false;
            if (br.copy_done[s]) { (void) cudaEventDestroy(br.copy_done[s]); br.copy_done[s] = nullptr; }
            if (br.mtp_done[s])  { (void) cudaEventDestroy(br.mtp_done[s]);  br.mtp_done[s] = nullptr; }
            if (br.dev_buf[s])   { (void) cudaFree(br.dev_buf[s]);          br.dev_buf[s] = nullptr; }
            br.cap_bytes[s] = 0;
        }
        if (br.copy_s) { (void) cudaStreamDestroy(br.copy_s); br.copy_s = nullptr; }
        br.dev = -1;
        br.cur = 0;
    }

    const int eff_slots = std::clamp(n_slots, 1, Impl::kBadmitRingSlots);
    const int s = (eff_slots > 1) ? (br.cur & 1) : 0;
    br.dev = dst_dev;

    // Optional producer stream fence (`r_ready`) when caller passes non-null `r_ready_stream`.
    if (r_ready_stream != nullptr) {
        const strata::core::OnDevice on_src(last_dev);
        if (br.r_ready != nullptr && br.r_ready_dev != last_dev) {
            const strata::core::OnDevice on_old(br.r_ready_dev);
            (void) cudaEventDestroy(br.r_ready);
            br.r_ready = nullptr;
            br.r_ready_dev = -1;
        }
        if (br.r_ready == nullptr) {
            if (cudaEventCreateWithFlags(&br.r_ready, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            br.r_ready_dev = last_dev;
        }
        if (cudaEventRecord(br.r_ready, static_cast<cudaStream_t>(r_ready_stream)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }

    const strata::core::OnDevice on_dst(dst_dev);
    static std::atomic<bool> s_log_brcopy_prio{false};
    if (br.copy_s == nullptr &&
        mtp_agx_create_stream(&br.copy_s, &s_log_brcopy_prio, "br.copy_s") != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (br.copy_done[s] == nullptr &&
        cudaEventCreateWithFlags(&br.copy_done[s], cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (br.mtp_done[s] == nullptr &&
        cudaEventCreateWithFlags(&br.mtp_done[s], cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (r_ready_stream != nullptr && br.r_ready != nullptr) {
        if (cudaStreamWaitEvent(br.copy_s, br.r_ready, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    if (br.has_pending[s]) {
        if (cudaStreamWaitEvent(br.copy_s, br.mtp_done[s], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    if (bytes > br.cap_bytes[s]) {
        if (br.has_pending[s]) {
            (void) cudaEventSynchronize(br.mtp_done[s]);
            br.has_pending[s] = false;
        }
        (void) cudaStreamSynchronize(br.copy_s);
        if (br.dev_buf[s] != nullptr) { (void) cudaFree(br.dev_buf[s]); br.dev_buf[s] = nullptr; }
        br.cap_bytes[s] = 0;
        // Grow on demand with a modest 4 MiB floor (eliminates 256 MiB per-BADMIT alloc spikes).
        const size_t alloc_b = (std::max)(bytes, static_cast<size_t>(4u) << 20);
        if (cudaMalloc(reinterpret_cast<void**>(&br.dev_buf[s]), alloc_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        br.cap_bytes[s] = alloc_b;
    }

    const cudaError_t ce =
        (dst_dev == last_dev)
            ? cudaMemcpyAsync(br.dev_buf[s], src_on_last, bytes, cudaMemcpyDeviceToDevice, br.copy_s)
            : cudaMemcpyPeerAsync(br.dev_buf[s], dst_dev, src_on_last, last_dev, bytes, br.copy_s);
    if (ce != cudaSuccess || cudaEventRecord(br.copy_done[s], br.copy_s) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (eff_slots > 1) {
        if (mtp_s != nullptr && cudaStreamWaitEvent(mtp_s, br.copy_done[s], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        // Wait strictly for the fast D2D/P2P copy off `m.R` so Prefill can reuse `m.R` safely
        // while `sm->prefill` executes asynchronously on `mtp_s` across all 3 pools.
        if (cudaEventSynchronize(br.copy_done[s]) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        br.cur = s ^ 1;
    } else {
        if (cudaStreamSynchronize(br.copy_s) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    out_pool = p_idx;
    out_slot = s;
    return br.dev_buf[s];
}

void GroupMtpStageState::badmit_async_mark_launched(int pool, int slot, void* mtp_stream) noexcept {
    if (!impl_ || pool < 0 || pool >= Impl::kMaxPools ||
        slot < 0 || slot >= Impl::kBadmitRingSlots || mtp_stream == nullptr) {
        return;
    }
    auto& br = impl_->badmit_rings[static_cast<size_t>(pool)];
    if (br.dev < 0 || br.mtp_done[slot] == nullptr) return;
    const strata::core::OnDevice on_dst(br.dev);
    if (cudaEventRecord(br.mtp_done[slot], static_cast<cudaStream_t>(mtp_stream)) == cudaSuccess) {
        br.has_pending[slot] = true;
    } else {
        (void) cudaGetLastError();
    }
}

void GroupMtpStageState::badmit_async_drain_all() noexcept {
    if (!impl_) return;
    for (int p = 0; p < Impl::kMaxPools; ++p) {
        auto& br = impl_->badmit_rings[static_cast<size_t>(p)];
        if (br.dev < 0) continue;
        const strata::core::OnDevice on_dst(br.dev);
        for (int s = 0; s < Impl::kBadmitRingSlots; ++s) {
            if (br.has_pending[s] && br.mtp_done[s] != nullptr) {
                (void) cudaEventSynchronize(br.mtp_done[s]);
            }
            br.has_pending[s] = false;
        }
        if (br.copy_s != nullptr) (void) cudaStreamSynchronize(br.copy_s);
    }
}

bool GroupMtpStageState::submit_wide_group(int gi, int pool_idx, strata::core::MtpDrafter* pool_leader,
                                           const MtpWideSlotJob* jobs, int n_jobs, int n_drafts,
                                           std::string& err) {
    err.clear();
    // Strict C1 regression guard: solo n_jobs < 2 NEVER enters WideLaunchBundle / PoolWorker.
    if (!impl_ || !impl_->is_active || !impl_->wide_on || pool_leader == nullptr ||
        jobs == nullptr || n_jobs < 2 || n_jobs > MtpWideLaunchBundle::kMaxSlots ||
        n_drafts < 1 || n_drafts > 5 ||
        gi < 0 || gi >= impl_->n_groups || pool_idx < 0 || pool_idx >= impl_->n_pools) {
        return false;
    }
    // Fail-closed cross-GPU safety: pool_idx and pool_leader MUST own group gi's GPU.
    if (pool_idx != impl_->grp_pool[static_cast<size_t>(gi)] ||
        pool_leader->device() != impl_->grp_dev[static_cast<size_t>(gi)]) {
        return false;
    }
    // Non-blocking GPU-side ordering for slots inside `jobs[]` AND for this pool's leader slot
    // (if another group on the same pool recently launched an async KV-skip prefill or fallback chain
    // on `pool_leader`'s own stream).
    const int leader_dev = pool_leader->device();
    const int leader_slot = (static_cast<size_t>(gi) < impl_->grp_leader_slot.size() &&
                             impl_->grp_leader_slot[static_cast<size_t>(gi)] >= 0)
                                ? impl_->grp_leader_slot[static_cast<size_t>(gi)]
                                : impl_->pool_leader_slot[static_cast<size_t>(pool_idx)];
    {
        constexpr int kWaitStackCap = MtpWideLaunchBundle::kMaxSlots + 4;
        int wait_kv_slots[kWaitStackCap]{};
        int n_wait_kv = 0;
        int wait_chain_slots[kWaitStackCap]{};
        int n_wait_chain = 0;
        auto push_unique = [](int* arr, int& n, int v) noexcept {
            for (int k = 0; k < n; ++k) {
                if (arr[k] == v) return;
            }
            if (n < kWaitStackCap) arr[n++] = v;
        };
        {
            std::lock_guard<std::mutex> lk(impl_->done_mu);
            auto collect_for_jobs = [&](std::vector<int>& vec, int* out, int& n_out, bool own_group) {
                if (own_group) {
                    vec.erase(std::remove_if(vec.begin(), vec.end(), [&](int sidx) {
                        for (int i = 0; i < n_jobs; ++i) {
                            if (jobs[i].slot_idx == sidx) {
                                push_unique(out, n_out, sidx);
                                return true;
                            }
                        }
                        if (leader_slot >= 0 && sidx == leader_slot) {
                            push_unique(out, n_out, sidx);
                            return false;  // Keep barrier in vec for wait_group_idle(gi) when not inside jobs[]
                        }
                        return false;
                    }), vec.end());
                } else if (leader_slot >= 0) {
                    // Sibling group `g != gi` sharing the SAME leader slot: inspect read-only so `g`'s
                    // barrier protecting `grp_R[g]` is NEVER erased.
                    for (int sidx : vec) {
                        if (sidx == leader_slot) {
                            push_unique(out, n_out, sidx);
                            break;
                        }
                    }
                }
            };
            for (int g = 0; g < impl_->n_groups; ++g) {
                if (g == gi) {
                    collect_for_jobs(impl_->grp_kv_skip_slots[static_cast<size_t>(g)], wait_kv_slots, n_wait_kv, true);
                    collect_for_jobs(impl_->grp_chain_slots[static_cast<size_t>(g)], wait_chain_slots, n_wait_chain, true);
                } else if (leader_slot >= 0 && impl_->grp_pool[static_cast<size_t>(g)] == pool_idx &&
                           static_cast<size_t>(g) < impl_->grp_leader_slot.size() &&
                           impl_->grp_leader_slot[static_cast<size_t>(g)] == leader_slot) {
                    collect_for_jobs(impl_->grp_kv_skip_slots[static_cast<size_t>(g)], wait_kv_slots, n_wait_kv, false);
                    collect_for_jobs(impl_->grp_chain_slots[static_cast<size_t>(g)], wait_chain_slots, n_wait_chain, false);
                }
            }
        }
        if (n_wait_kv > 0 || n_wait_chain > 0) {
            const strata::core::OnDevice on_ld(leader_dev);
            for (int k = 0; k < n_wait_kv; ++k) {
                const int sidx = wait_kv_slots[k];
                if (sidx >= 0 && sidx < static_cast<int>(impl_->slot_kv_skip_ev.size()) &&
                    impl_->slot_kv_skip_ev[static_cast<size_t>(sidx)] != nullptr) {
                    (void) cudaStreamWaitEvent(pool_leader->stream(), impl_->slot_kv_skip_ev[static_cast<size_t>(sidx)], 0);
                }
            }
            for (int k = 0; k < n_wait_chain; ++k) {
                const int sidx = wait_chain_slots[k];
                if (sidx >= 0 && sidx < static_cast<int>(impl_->slot_chain_ev.size()) &&
                    impl_->slot_chain_ev[static_cast<size_t>(sidx)] != nullptr) {
                    (void) cudaStreamWaitEvent(pool_leader->stream(), impl_->slot_chain_ev[static_cast<size_t>(sidx)], 0);
                }
            }
        }
    }
    // Pre-validate against MtpDrafter::can_draft_slots on main thread (non-blocking, zero GPU sync).
    strata::core::MtpDrafter::BatchSlotDraft check_items[MtpWideLaunchBundle::kMaxSlots]{};
    int32_t dummy_out[8]{};
    float dummy_prob[8]{};
    const float* grp_R = impl_->grp_R[static_cast<size_t>(gi)];
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].drafter == nullptr || jobs[i].slot_idx < 0 || jobs[i].slot_idx >= impl_->n_slots ||
            jobs[i].drafter->device() != leader_dev) {
            return false;
        }
        check_items[i].slot = jobs[i].drafter;
        check_items[i].R_rows = grp_R + static_cast<size_t>(jobs[i].row_offset) * impl_->row_floats;
        check_items[i].tokens = jobs[i].tokens;
        check_items[i].pos0 = jobs[i].pos0;
        check_items[i].keep = jobs[i].keep;
        check_items[i].out_drafts = dummy_out;
        check_items[i].out_prob = dummy_prob;
    }
    if (!pool_leader->can_draft_slots(check_items, n_jobs, n_drafts)) {
        return false;  // Clean fallback to `chain_launch`.
    }

    // Fast path: direct non-blocking async graph launch on `pool_leader->stream()` (ZERO thread wakeup,
    // ZERO blocking `cudaStreamSynchronize`, per-pool event guard prevents any input/output buffer race).
    if (impl_->ev_wide[static_cast<size_t>(gi)] != nullptr &&
        impl_->grp_wide_out_drafts[static_cast<size_t>(gi)] != nullptr &&
        impl_->grp_wide_out_probs[static_cast<size_t>(gi)] != nullptr) {
        // Ensure no background PoolWorker job is concurrently using `pool_leader` on this pool.
        if (impl_->workers[pool_idx].th.joinable()) {
            std::unique_lock<std::mutex> lk(impl_->done_mu);
            impl_->done_cv.wait(lk, [&] {
                for (int g = 0; g < impl_->n_groups; ++g) {
                    if (impl_->grp_pool[static_cast<size_t>(g)] == pool_idx &&
                        impl_->grp_inflight[static_cast<size_t>(g)] > 0) {
                        return false;
                    }
                }
                return true;
            });
        }
        // Zero-host-sync per-leader GPU ordering: batch staging lives in `MtpMergedPassState`'s
        // 8-slot pinned ring (`cudaMemcpyAsync` H2D on `pool_leader->stream()`), so same-stream
        // launches are strictly FIFO with ZERO `cudaEventSynchronize(prev_ev)`; cross-stream
        // handoffs order on GPU via non-blocking `cudaStreamWaitEvent` outside `done_mu`.
        Impl::LeaderLastEvent prev{};
        {
            std::lock_guard<std::mutex> lk(impl_->done_mu);
            const auto it_ev = impl_->leader_last_wide_ev.find(pool_leader);
            if (it_ev != impl_->leader_last_wide_ev.end()) {
                prev = it_ev->second;
            }
        }
        cudaStream_t leader_cs = pool_leader->stream();
        if (prev.ev != nullptr && prev.dev >= 0 && prev.stream != leader_cs) {
            const strata::core::OnDevice on_ld(leader_dev);
            if (cudaStreamWaitEvent(leader_cs, prev.ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
        int ranks[MtpWideLaunchBundle::kMaxSlots]{};
        int out_stride = 0;
        const int ar = mtp_launch_wide_slots_async_agx(
            *pool_leader, check_items, n_jobs, n_drafts,
            static_cast<void*>(impl_->ev_copied[static_cast<size_t>(gi)]),
            static_cast<void*>(impl_->ev_wide[static_cast<size_t>(gi)]),
            impl_->grp_wide_out_drafts[static_cast<size_t>(gi)],
            impl_->grp_wide_out_probs[static_cast<size_t>(gi)],
            ranks, out_stride, err,
            /*skip_can_draft_check=*/mtp_fast_stage_enabled_agx());
        if (ar == 1) {
            std::lock_guard<std::mutex> lk(impl_->done_mu);
            impl_->ev_wide_recorded[static_cast<size_t>(gi)] = 1;
            impl_->grp_wide_async_pending[static_cast<size_t>(gi)] = 1;
            impl_->pool_last_wide_ev[static_cast<size_t>(pool_idx)] = impl_->ev_wide[static_cast<size_t>(gi)];
            impl_->pool_last_wide_dev[static_cast<size_t>(pool_idx)] = leader_dev;
            impl_->leader_last_wide_ev[pool_leader] = {impl_->ev_wide[static_cast<size_t>(gi)], leader_dev, leader_cs};
            for (int i = 0; i < n_jobs; ++i) {
                Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(jobs[i].slot_idx)];
                sr.last_raw_drafts.store(0, std::memory_order_relaxed);
                sr.last_raw_anchor_pos.store(-1, std::memory_order_relaxed);
                sr.async_direct = true;
                sr.cond_handoff = false;
                sr.full_chain_cond = false;
                sr.group_idx = gi;
                sr.rank_in_chunk = ranks[i];
                sr.out_stride = out_stride;
                sr.n_drafts = n_drafts;
                sr.target_drafts = (jobs[i].target_drafts > 0) ? jobs[i].target_drafts : n_drafts;
                sr.ok = true;
                sr.err.clear();
                sr.done.store(0, std::memory_order_relaxed);
                sr.in_flight.store(1, std::memory_order_release);
            }
            return true;
        }
        if (ar == 0) return false;  // Fatal error in err
        if (ar == -2) {
            err.clear();
            return false;  // Capture failed closed: immediate clean per-slot chain_launch fallback
        }
        err.clear();
    }

    // Fallback for multi-slice (>32 front rows) bundles: async PoolWorker thread.
    Impl::QueuedWideJob qjob;
    pack_wide_launch_bundle(qjob.bundle, gi, pool_idx, jobs, n_jobs, n_drafts);
    qjob.leader = pool_leader;
    qjob.wait_ev = impl_->ev_copied[static_cast<size_t>(gi)];
    qjob.grp_R = grp_R;

    {
        std::lock_guard<std::mutex> lk(impl_->done_mu);
        ++impl_->grp_inflight[static_cast<size_t>(gi)];
        for (int i = 0; i < n_jobs; ++i) {
            Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(jobs[i].slot_idx)];
            sr.last_raw_drafts.store(0, std::memory_order_relaxed);
            sr.last_raw_anchor_pos.store(-1, std::memory_order_relaxed);
            sr.async_direct = false;
            sr.cond_handoff = false;
            sr.full_chain_cond = false;
            sr.group_idx = gi;
            sr.target_drafts = (jobs[i].target_drafts > 0) ? jobs[i].target_drafts : n_drafts;
            sr.ok = true;
            sr.err.clear();
            sr.done.store(0, std::memory_order_relaxed);
            sr.in_flight.store(1, std::memory_order_release);
        }
    }
    impl_->ensure_worker(pool_idx, leader_dev);
    {
        Impl::PoolWorker& w = impl_->workers[pool_idx];
        std::lock_guard<std::mutex> lk(w.mu);
        w.q.push_back(std::move(qjob));
    }
    impl_->workers[pool_idx].cv.notify_one();
    return true;
}

bool GroupMtpStageState::full_chain_cond_active() const noexcept {
    return env().mtp_full_chain_graph && gpu_sam_active() && wide_enabled() &&
           cuda::mtp_full_chain_cond_graph_supported_agx();
}

bool GroupMtpStageState::submit_full_chain_cond_group(int gi, int pool_idx, strata::core::MtpDrafter* pool_leader,
                                                      const MtpWideSlotJob* jobs, int n_jobs, int n_drafts,
                                                      std::string& err) {
    err.clear();
    if (!full_chain_cond_active() || !impl_ || !impl_->is_active || pool_leader == nullptr ||
        jobs == nullptr || n_jobs < 2 || n_jobs > MtpWideLaunchBundle::kMaxSlots ||
        n_drafts < 1 || n_drafts > 5 ||
        gi < 0 || gi >= impl_->n_groups || pool_idx < 0 || pool_idx >= impl_->n_pools) {
        return false;
    }
    if (pool_idx != impl_->grp_pool[static_cast<size_t>(gi)] ||
        pool_leader->device() != impl_->grp_dev[static_cast<size_t>(gi)]) {
        return false;
    }
    if (gi >= static_cast<int>(impl_->sam_async_pending.size()) ||
        impl_->sam_async_pending[static_cast<size_t>(gi)] != 1 ||
        impl_->sam_async_lb_n[static_cast<size_t>(gi)] != n_jobs ||
        impl_->sam_done_ev[static_cast<size_t>(gi)] == nullptr ||
        impl_->h_sam_grp == nullptr ||
        impl_->ev_wide[static_cast<size_t>(gi)] == nullptr ||
        impl_->grp_wide_out_drafts[static_cast<size_t>(gi)] == nullptr ||
        impl_->grp_wide_out_probs[static_cast<size_t>(gi)] == nullptr) {
        return false;
    }

    const int leader_dev = pool_leader->device();
    const int leader_slot = (static_cast<size_t>(gi) < impl_->grp_leader_slot.size() &&
                             impl_->grp_leader_slot[static_cast<size_t>(gi)] >= 0)
                                ? impl_->grp_leader_slot[static_cast<size_t>(gi)]
                                : impl_->pool_leader_slot[static_cast<size_t>(pool_idx)];
    // Order `pool_leader->stream()` behind any prior per-slot KV-skip / fallback-chain events on these slots
    // and on `leader_slot` across sibling groups sharing this exact leader.
    {
        constexpr int kWaitStackCap = MtpWideLaunchBundle::kMaxSlots + 4;
        int wait_kv_slots[kWaitStackCap]{};
        int n_wait_kv = 0;
        int wait_chain_slots[kWaitStackCap]{};
        int n_wait_chain = 0;
        auto push_unique = [](int* arr, int& n, int v) noexcept {
            for (int k = 0; k < n; ++k) {
                if (arr[k] == v) return;
            }
            if (n < kWaitStackCap) arr[n++] = v;
        };
        {
            std::lock_guard<std::mutex> lk(impl_->done_mu);
            auto collect_for_jobs = [&](std::vector<int>& vec, int* out, int& n_out, bool own_group) {
                if (own_group) {
                    vec.erase(std::remove_if(vec.begin(), vec.end(), [&](int sidx) {
                        for (int i = 0; i < n_jobs; ++i) {
                            if (jobs[i].slot_idx == sidx) {
                                push_unique(out, n_out, sidx);
                                return true;
                            }
                        }
                        if (leader_slot >= 0 && sidx == leader_slot) {
                            push_unique(out, n_out, sidx);
                            return false;  // Keep barrier in vec for wait_group_idle(gi) when not inside jobs[]
                        }
                        return false;
                    }), vec.end());
                } else if (leader_slot >= 0) {
                    // Sibling group `g != gi` sharing the SAME leader slot: inspect strictly read-only so `g`'s
                    // `wait_group_idle(g)` barrier protecting `grp_R[g]` is NEVER erased.
                    for (int sidx : vec) {
                        if (sidx == leader_slot) {
                            push_unique(out, n_out, sidx);
                            break;
                        }
                    }
                }
            };
            for (int g = 0; g < impl_->n_groups; ++g) {
                if (g == gi) {
                    collect_for_jobs(impl_->grp_kv_skip_slots[static_cast<size_t>(g)], wait_kv_slots, n_wait_kv, true);
                    collect_for_jobs(impl_->grp_chain_slots[static_cast<size_t>(g)], wait_chain_slots, n_wait_chain, true);
                } else if (leader_slot >= 0 && impl_->grp_pool[static_cast<size_t>(g)] == pool_idx &&
                           static_cast<size_t>(g) < impl_->grp_leader_slot.size() &&
                           impl_->grp_leader_slot[static_cast<size_t>(g)] == leader_slot) {
                    collect_for_jobs(impl_->grp_kv_skip_slots[static_cast<size_t>(g)], wait_kv_slots, n_wait_kv, false);
                    collect_for_jobs(impl_->grp_chain_slots[static_cast<size_t>(g)], wait_chain_slots, n_wait_chain, false);
                }
            }
        }
        if (n_wait_kv > 0 || n_wait_chain > 0) {
            const strata::core::OnDevice on_ld(leader_dev);
            for (int k = 0; k < n_wait_kv; ++k) {
                const int sidx = wait_kv_slots[k];
                if (sidx >= 0 && sidx < static_cast<int>(impl_->slot_kv_skip_ev.size()) &&
                    impl_->slot_kv_skip_ev[static_cast<size_t>(sidx)] != nullptr) {
                    (void) cudaStreamWaitEvent(pool_leader->stream(), impl_->slot_kv_skip_ev[static_cast<size_t>(sidx)], 0);
                }
            }
            for (int k = 0; k < n_wait_chain; ++k) {
                const int sidx = wait_chain_slots[k];
                if (sidx >= 0 && sidx < static_cast<int>(impl_->slot_chain_ev.size()) &&
                    impl_->slot_chain_ev[static_cast<size_t>(sidx)] != nullptr) {
                    (void) cudaStreamWaitEvent(pool_leader->stream(), impl_->slot_chain_ev[static_cast<size_t>(sidx)], 0);
                }
            }
        }
    }

    strata::core::MtpDrafter::BatchSlotDraft check_items[MtpWideLaunchBundle::kMaxSlots]{};
    int32_t dummy_out[8]{};
    float dummy_prob[8]{};
    const float* grp_R = impl_->grp_R[static_cast<size_t>(gi)];
    for (int i = 0; i < n_jobs; ++i) {
        if (jobs[i].drafter == nullptr || jobs[i].slot_idx < 0 || jobs[i].slot_idx >= impl_->n_slots ||
            jobs[i].slot_idx >= static_cast<int>(kGpuSamMaxSlots) ||
            jobs[i].drafter->device() != leader_dev) {
            return false;
        }
        check_items[i].slot = jobs[i].drafter;
        check_items[i].R_rows = grp_R + static_cast<size_t>(jobs[i].row_offset) * impl_->row_floats;
        check_items[i].tokens = jobs[i].tokens;
        check_items[i].pos0 = jobs[i].pos0;
        check_items[i].keep = jobs[i].keep;
        check_items[i].out_drafts = dummy_out;
        check_items[i].out_prob = dummy_prob;
    }
    if (!pool_leader->can_draft_slots(check_items, n_jobs, n_drafts)) {
        return false;
    }

    // Resolve portable mapped `h_sam_grp + gi` on `leader_dev` (supports Home Pool 0 AND Peer Pools 1/2).
    GpuSamGroupFlag* m_grp_leader = nullptr;
    {
        const strata::core::OnDevice on_ld(leader_dev);
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_grp_leader),
                                     impl_->h_sam_grp + static_cast<size_t>(gi), 0) != cudaSuccess ||
            m_grp_leader == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
    }

    // Ensure no background PoolWorker job is concurrently using `pool_leader` on this pool.
    if (impl_->workers[pool_idx].th.joinable()) {
        std::unique_lock<std::mutex> lk(impl_->done_mu);
        impl_->done_cv.wait(lk, [&] {
            for (int g = 0; g < impl_->n_groups; ++g) {
                if (impl_->grp_pool[static_cast<size_t>(g)] == pool_idx &&
                    impl_->grp_inflight[static_cast<size_t>(g)] > 0) {
                    return false;
                }
            }
            return true;
        });
    }
    // Zero-host-sync per-leader GPU ordering (staging uses 8-slot pinned H2D ring on `leader_cs`).
    Impl::LeaderLastEvent prev{};
    {
        std::lock_guard<std::mutex> lk(impl_->done_mu);
        const auto it_ev = impl_->leader_last_wide_ev.find(pool_leader);
        if (it_ev != impl_->leader_last_wide_ev.end()) {
            prev = it_ev->second;
        }
    }
    cudaStream_t leader_cs = pool_leader->stream();
    if (prev.ev != nullptr && prev.dev >= 0 && prev.stream != leader_cs) {
        const strata::core::OnDevice on_ld(leader_dev);
        if (cudaStreamWaitEvent(leader_cs, prev.ev, 0) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }

    int ranks[MtpWideLaunchBundle::kMaxSlots]{};
    int out_stride = 0;
    const int rc = mtp_try_launch_full_chain_cond_wide_agx(
        *pool_leader, check_items, n_jobs, n_drafts,
        &m_grp_leader->all_matched,
        static_cast<void*>(impl_->ev_copied[static_cast<size_t>(gi)]),
        static_cast<void*>(impl_->sam_done_ev[static_cast<size_t>(gi)]),
        static_cast<void*>(impl_->ev_wide[static_cast<size_t>(gi)]),
        impl_->grp_wide_out_drafts[static_cast<size_t>(gi)],
        impl_->grp_wide_out_probs[static_cast<size_t>(gi)],
        ranks, out_stride, err,
        /*skip_can_draft_check=*/mtp_fast_stage_enabled_agx());
    if (rc != 1) {
        if (rc < 0) err.clear();
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(impl_->done_mu);
        impl_->ev_wide_recorded[static_cast<size_t>(gi)] = 1;
        impl_->grp_wide_async_pending[static_cast<size_t>(gi)] = 1;
        impl_->pool_last_wide_ev[static_cast<size_t>(pool_idx)] = impl_->ev_wide[static_cast<size_t>(gi)];
        impl_->pool_last_wide_dev[static_cast<size_t>(pool_idx)] = leader_dev;
        impl_->leader_last_wide_ev[pool_leader] = {impl_->ev_wide[static_cast<size_t>(gi)], leader_dev, leader_cs};
        if (gi < static_cast<int>(impl_->sam_cond_recorded.size())) {
            impl_->sam_cond_recorded[static_cast<size_t>(gi)] = 1;
        }
        impl_->sam_async_pending[static_cast<size_t>(gi)] = 0;
        for (int i = 0; i < n_jobs; ++i) {
            Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(jobs[i].slot_idx)];
            sr.last_raw_drafts.store(0, std::memory_order_relaxed);
            sr.last_raw_anchor_pos.store(-1, std::memory_order_relaxed);
            sr.async_direct = true;
            sr.cond_handoff = false;
            sr.full_chain_cond = true;
            sr.group_idx = gi;
            sr.rank_in_chunk = ranks[i];
            sr.out_stride = out_stride;
            sr.n_drafts = n_drafts;
            sr.target_drafts = (jobs[i].target_drafts > 0) ? jobs[i].target_drafts : n_drafts;
            sr.ok = true;
            sr.err.clear();
            sr.done.store(0, std::memory_order_relaxed);
            sr.in_flight.store(1, std::memory_order_release);
        }
    }
    return true;
}

bool GroupMtpStageState::slot_has_own_wide_job(int b) const noexcept {
    if (!impl_ || b < 0 || b >= impl_->n_slots) return false;
    return impl_->slot_res[static_cast<size_t>(b)]->in_flight.load(std::memory_order_acquire) != 0;
}

bool GroupMtpStageState::slot_has_wide_job(int b) const noexcept {
    if (slot_has_own_wide_job(b)) return true;
    if (!impl_ || b < 0 || b >= impl_->n_slots) return false;
    std::lock_guard<std::mutex> lk(impl_->done_mu);
    for (int g = 0; g < impl_->n_groups; ++g) {
        const int gl = (static_cast<size_t>(g) < impl_->grp_leader_slot.size())
                           ? impl_->grp_leader_slot[static_cast<size_t>(g)]
                           : -1;
        const int p = impl_->grp_pool[static_cast<size_t>(g)];
        const bool is_ld = (gl == b) || (p >= 0 && p < Impl::kMaxPools && impl_->pool_leader_slot[static_cast<size_t>(p)] == b && gl < 0);
        if (!is_ld) continue;
        if (impl_->grp_inflight[static_cast<size_t>(g)] > 0 ||
            (static_cast<size_t>(g) < impl_->grp_wide_async_pending.size() &&
             impl_->grp_wide_async_pending[static_cast<size_t>(g)] != 0) ||
            (static_cast<size_t>(g) < impl_->ev_wide_recorded.size() &&
             impl_->ev_wide_recorded[static_cast<size_t>(g)] != 0) ||
            (static_cast<size_t>(g) < impl_->sam_cond_recorded.size() &&
             impl_->sam_cond_recorded[static_cast<size_t>(g)] != 0)) {
            return true;
        }
    }
    for (int g = 0; g < impl_->n_groups; ++g) {
        const auto& kvv = impl_->grp_kv_skip_slots[static_cast<size_t>(g)];
        if (std::find(kvv.begin(), kvv.end(), b) != kvv.end()) return true;
        const auto& chv = impl_->grp_chain_slots[static_cast<size_t>(g)];
        if (std::find(chv.begin(), chv.end(), b) != chv.end()) return true;
    }
    return false;
}

int GroupMtpStageState::poll_wide_slot(int b, bool wait, int32_t* out_draft, float* out_prob,
                                       int& out_n_drafts, int max_drafts, float min_p, std::string& err) {
    if (!impl_ || b < 0 || b >= impl_->n_slots) return 1;
    Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(b)];
    if (sr.in_flight.load(std::memory_order_acquire) == 0) return 1;
    if (sr.async_direct) {
        const int gi = sr.group_idx;
        if (sr.done.load(std::memory_order_acquire) == 0) {
            if (gi < 0 || gi >= impl_->n_groups || impl_->ev_wide[static_cast<size_t>(gi)] == nullptr) {
                sr.in_flight.store(0, std::memory_order_release);
                err = "wide mtp async: missing event";
                return -1;
            }
            const strata::core::OnDevice on_w(impl_->ev_wide_dev[static_cast<size_t>(gi)]);
            cudaError_t ce = wait ? cudaEventSynchronize(impl_->ev_wide[static_cast<size_t>(gi)])
                                  : cudaEventQuery(impl_->ev_wide[static_cast<size_t>(gi)]);
            if (ce == cudaErrorNotReady) return 0;
            if (ce != cudaSuccess) {
                sr.ok = false;
                sr.err = std::string("wide mtp async poll: ") + cudaGetErrorString(ce);
                (void) cudaGetLastError();
            } else if (sr.full_chain_cond && impl_->h_sam_grp != nullptr && impl_->h_sam_out != nullptr &&
                       b < static_cast<int>(kGpuSamMaxSlots)) {
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint32_t all_ok = *static_cast<const volatile uint32_t*>(
                    &impl_->h_sam_grp[static_cast<size_t>(gi)].all_matched);
                if (all_ok != 0u) {
                    const GpuSamLookupResult& sres = impl_->h_sam_out[static_cast<size_t>(b)];
                    const int nd = (std::max)(1, (std::min)(sres.n_drafts, 8));
                    for (int ds = 0; ds < nd; ++ds) {
                        sr.drafts[ds] = sres.draft_toks[ds];
                        sr.probs[ds] = 1.0f;
                    }
                    sr.n_drafts = nd;
                    sr.target_drafts = nd;
                } else {
                    const int32_t* gd = impl_->grp_wide_out_drafts[static_cast<size_t>(gi)];
                    const float* gp = impl_->grp_wide_out_probs[static_cast<size_t>(gi)];
                    const int nd = (std::min)(sr.n_drafts, 8);
                    for (int ds = 0; ds < nd; ++ds) {
                        const size_t idx = static_cast<size_t>(ds) * static_cast<size_t>(sr.out_stride) +
                                           static_cast<size_t>(sr.rank_in_chunk);
                        sr.drafts[ds] = gd[idx];
                        sr.probs[ds] = gp[idx];
                    }
                }
            } else {
                const int32_t* gd = impl_->grp_wide_out_drafts[static_cast<size_t>(gi)];
                const float* gp = impl_->grp_wide_out_probs[static_cast<size_t>(gi)];
                const int nd = (std::min)(sr.n_drafts, 8);
                for (int ds = 0; ds < nd; ++ds) {
                    const size_t idx = static_cast<size_t>(ds) * static_cast<size_t>(sr.out_stride) +
                                       static_cast<size_t>(sr.rank_in_chunk);
                    sr.drafts[ds] = gd[idx];
                    sr.probs[ds] = gp[idx];
                }
            }
            {
                std::lock_guard<std::mutex> lk(impl_->done_mu);
                impl_->ev_wide_recorded[static_cast<size_t>(gi)] = 0;
                impl_->grp_wide_async_pending[static_cast<size_t>(gi)] = 0;
                if (sr.full_chain_cond && gi < static_cast<int>(impl_->sam_cond_recorded.size())) {
                    impl_->sam_cond_recorded[static_cast<size_t>(gi)] = 0;
                }
            }
            sr.full_chain_cond = false;
            sr.done.store(1, std::memory_order_release);
        }
    } else if (sr.done.load(std::memory_order_acquire) == 0) {
        if (!wait) return 0;
        std::unique_lock<std::mutex> lk(impl_->done_mu);
        impl_->done_cv.wait(lk, [&] { return sr.done.load(std::memory_order_acquire) != 0; });
    }
    sr.in_flight.store(0, std::memory_order_release);
    if (!sr.ok) {
        sr.last_raw_drafts.store(0, std::memory_order_release);
        sr.last_raw_anchor_pos.store(-1, std::memory_order_release);
        err = sr.err.empty() ? "wide mtp draft failed" : sr.err;
        return -1;
    }
    const int slot_cap = (sr.target_drafts > 0) ? (std::min)(sr.n_drafts, sr.target_drafts) : sr.n_drafts;
    const int avail = (std::max)(1, (std::min)(slot_cap, (std::min)(8, (std::max)(1, max_drafts))));
    for (int k = 0; k < avail; ++k) {
        out_draft[k] = sr.drafts[k];
        if (out_prob != nullptr) out_prob[k] = sr.probs[k];
    }
    const float cum_tau = strata::spec::mtp_conf_tau_env();
    float cum_p = 1.0f;
    int n_keep = 1;
    while (n_keep < avail &&
           strata::spec::mtp_continue_draft(sr.probs[n_keep - 1], min_p, cum_tau, cum_p)) {
        ++n_keep;
    }
    sr.last_raw_drafts.store(avail, std::memory_order_release);
    out_n_drafts = n_keep;
    return 1;
}

void GroupMtpStageState::stamp_slot_raw_anchor(int b, int64_t anchor_pos) noexcept {
    if (!impl_ || b < 0 || b >= impl_->n_slots) return;
    impl_->slot_res[static_cast<size_t>(b)]->last_raw_anchor_pos.store(anchor_pos, std::memory_order_release);
}

void GroupMtpStageState::clear_slot_raw_drafts(int b) noexcept {
    if (!impl_ || b < 0 || b >= impl_->n_slots) return;
    Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(b)];
    sr.last_raw_drafts.store(0, std::memory_order_release);
    sr.last_raw_anchor_pos.store(-1, std::memory_order_release);
}

int GroupMtpStageState::slot_last_raw_drafts(int b, int64_t anchor_pos) const noexcept {
    if (!impl_ || b < 0 || b >= impl_->n_slots || anchor_pos < 0) return 0;
    const Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(b)];
    if (sr.last_raw_anchor_pos.load(std::memory_order_acquire) != anchor_pos) return 0;
    return sr.last_raw_drafts.load(std::memory_order_acquire);
}

bool GroupMtpStageState::gpu_sam_active() const noexcept {
    return impl_ && impl_->gpu_sam_on && impl_->gpu_sam_pool.initialized();
}

bool GroupMtpStageState::gpu_sam_arctic_shared_active() const noexcept {
    return gpu_sam_active() && impl_->gpu_sam_arctic_on;
}

bool GroupMtpStageState::gpu_sam_shared_swarm_active() const noexcept {
    return gpu_sam_active() && impl_->gpu_sam_shared_swarm_on;
}

bool GroupMtpStageState::gpu_sam_direct_handoff_active() const noexcept {
    return gpu_sam_active() && impl_->gpu_sam_direct_handoff_on;
}

int GroupMtpStageState::gpu_sam_device() const noexcept {
    return gpu_sam_active() ? impl_->gpu_sam_pool.device() : -1;
}

void GroupMtpStageState::gpu_sam_set_adapter_epoch(uint32_t epoch) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    impl_->gpu_sam_adapter_epoch = epoch;
}

uint32_t GroupMtpStageState::gpu_sam_adapter_epoch() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    return impl_->gpu_sam_adapter_epoch;
}

void GroupMtpStageState::gpu_sam_set_slot_tenant_key(int slot_id, uint32_t tenant_key) noexcept {
    if (!impl_ || slot_id < 0 || slot_id >= static_cast<int>(kGpuSamMaxSlots)) return;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    impl_->gpu_sam_slot_tenant[static_cast<size_t>(slot_id)] = tenant_key;
}

void GroupMtpStageState::gpu_sam_set_slot_tenant_id(int slot_id, const char* tenant_id, size_t len) noexcept {
    if (!impl_ || slot_id < 0 || slot_id >= static_cast<int>(kGpuSamMaxSlots)) return;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    const uint32_t ep = (impl_->gpu_sam_adapter_epoch == 0u) ? 1u : impl_->gpu_sam_adapter_epoch;
    impl_->gpu_sam_slot_tenant[static_cast<size_t>(slot_id)] =
        gpu_sam_derive_tenant_key(tenant_id, len, ep);
}

uint32_t GroupMtpStageState::gpu_sam_slot_tenant_key(int slot_id) const noexcept {
    if (!impl_ || slot_id < 0 || slot_id >= static_cast<int>(kGpuSamMaxSlots)) return kGpuSamNoTenantKey;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    return impl_->gpu_sam_slot_tenant[static_cast<size_t>(slot_id)];
}

bool GroupMtpStageState::gpu_sam_reset_shared(uint32_t adapter_epoch, void* stream) noexcept {
    if (!gpu_sam_arctic_shared_active()) return false;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    impl_->gpu_sam_adapter_epoch = adapter_epoch;
    const strata::core::OnDevice on_dev(impl_->gpu_sam_pool.device());
    cudaStream_t cs = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : impl_->gpu_sam_stream;
    if (!impl_->fence_sam_stream_in(cs)) return false;
    const bool ok = cuda::gpu_sam_reset_shared_agx(impl_->gpu_sam_pool.view(), adapter_epoch, static_cast<void*>(cs));
    if (ok) (void) impl_->fence_sam_stream_out(cs);
    return ok;
}

bool GroupMtpStageState::gpu_sam_reset_slot(int slot_id, void* stream) noexcept {
    if (!gpu_sam_active() || slot_id < 0 || slot_id >= static_cast<int>(kGpuSamMaxSlots)) return false;
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    impl_->sam_prefilter[static_cast<size_t>(slot_id)].reset();
    // Security invariant: clear per-slot tenant key on reset/recycle so the next tenant never inherits it.
    impl_->gpu_sam_slot_tenant[static_cast<size_t>(slot_id)] = kGpuSamNoTenantKey;
    const strata::core::OnDevice on_dev(impl_->gpu_sam_pool.device());
    cudaStream_t cs = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : impl_->gpu_sam_stream;
    if (!impl_->fence_sam_stream_in(cs)) return false;
    GpuSamResetBatch rb{};
    rb.n_slots = 1;
    rb.slot_ids[0] = static_cast<uint8_t>(slot_id);
    const bool ok = cuda::gpu_sam_reset_slots_agx(impl_->gpu_sam_pool.view(), rb, static_cast<void*>(cs));
    if (ok) (void) impl_->fence_sam_stream_out(cs);
    return ok;
}

bool GroupMtpStageState::gpu_sam_ingest_prompt(int slot_id, const int32_t* toks, size_t n_toks,
                                               void* stream) noexcept {
    if (!gpu_sam_active() || slot_id < 0 || slot_id >= static_cast<int>(kGpuSamMaxSlots) ||
        toks == nullptr || n_toks == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->gpu_sam_mu);
    const strata::core::OnDevice on_dev(impl_->gpu_sam_pool.device());
    cudaStream_t cs = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : impl_->gpu_sam_stream;
    // Trailing ring window <= 262,144 tokens (max 1.0 MiB staging buffer).
    const size_t skip = (n_toks > static_cast<size_t>(kGpuSamRingCap))
                            ? (n_toks - static_cast<size_t>(kGpuSamRingCap))
                            : 0u;
    const size_t eff_n = n_toks - skip;
    const int32_t* eff_toks = toks + skip;
    impl_->sam_prefilter[static_cast<size_t>(slot_id)].ingest_tokens(eff_toks, eff_n);
    if (eff_n > impl_->d_sam_prompt_cap) {
        size_t free_b = 0, total_b = 0;
        const size_t grow_n = (std::min<size_t>)(
            static_cast<size_t>(kGpuSamRingCap),
            (std::max<size_t>)(eff_n, (std::max<size_t>)(static_cast<size_t>(4096u), impl_->d_sam_prompt_cap * 2u)));
        const size_t grow_bytes = grow_n * sizeof(int32_t);
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
            static_cast<uint64_t>(free_b) < static_cast<uint64_t>(grow_bytes) + Impl::kGpuSamMinRemainingVramBytes) {
            (void) cudaGetLastError();
            return false;
        }
        if (impl_->d_sam_prompt != nullptr) {
            (void) cudaStreamSynchronize(cs);
            (void) cudaFree(impl_->d_sam_prompt);
            impl_->d_sam_prompt = nullptr;
            impl_->d_sam_prompt_cap = 0;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&impl_->d_sam_prompt), grow_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        impl_->d_sam_prompt_cap = grow_n;
    }
    if (!impl_->fence_sam_stream_in(cs) ||
        cudaMemcpyAsync(impl_->d_sam_prompt, eff_toks, eff_n * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const uint32_t slot_tenant = impl_->gpu_sam_slot_tenant[static_cast<size_t>(slot_id)];
    const bool strict_tenant = impl_->gpu_sam_shared_swarm_on;
    const uint32_t prompt_ep = (slot_tenant != kGpuSamNoTenantKey)
                                   ? slot_tenant
                                   : (strict_tenant ? kGpuSamNoTenantKey : impl_->gpu_sam_adapter_epoch);
    const bool ok = cuda::gpu_sam_ingest_prompt_agx(
        impl_->gpu_sam_pool.view(), static_cast<uint32_t>(slot_id),
        impl_->d_sam_prompt, static_cast<uint32_t>(eff_n), static_cast<void*>(cs),
        impl_->gpu_sam_arctic_on, prompt_ep, strict_tenant);
    if (ok) (void) impl_->fence_sam_stream_out(cs);
    if (!ok || cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    impl_->sam_last_stream = nullptr;
    return true;
}

bool GroupMtpStageState::gpu_sam_ingest_prompt_i64(int slot_id, const int64_t* toks, size_t n_toks,
                                                   void* stream) noexcept {
    if (!gpu_sam_active() || toks == nullptr || n_toks == 0u) return false;
    const size_t skip = (n_toks > static_cast<size_t>(kGpuSamRingCap))
                            ? (n_toks - static_cast<size_t>(kGpuSamRingCap))
                            : 0u;
    const size_t eff_n = n_toks - skip;
    std::vector<int32_t> tmp(eff_n);
    for (size_t i = 0; i < eff_n; ++i) {
        tmp[i] = static_cast<int32_t>(toks[skip + i]);
    }
    return gpu_sam_ingest_prompt(slot_id, tmp.data(), eff_n, stream);
}

bool GroupMtpStageState::gpu_sam_launch_group_async(int gi,
                                                    const int* slot_ids,
                                                    const int32_t* const* accepted_toks,
                                                    const int* n_accepted,
                                                    const int* k_draft,
                                                    int n_slots,
                                                    int min_lcs_confident,
                                                    int min_drafts_confident,
                                                    void* stream) noexcept {
    if (!gpu_sam_active() || slot_ids == nullptr || n_slots <= 0 ||
        n_slots > static_cast<int>(kGpuSamMaxSlots) ||
        gi < 0 || gi >= static_cast<int>(impl_->sam_done_ev.size())) {
        return false;
    }
    std::unique_lock<std::mutex> lk(impl_->gpu_sam_mu);
    const strata::core::OnDevice on_dev(impl_->gpu_sam_pool.device());
    cudaStream_t cs = (stream != nullptr) ? static_cast<cudaStream_t>(stream) : impl_->gpu_sam_stream;

    // Guard on `sam_async_pending[gi] == 0` via non-blocking `cudaEventQuery` drain/skip so
    // non-blocking `gpu_sam_try_harvest_group(gi, /*wait=*/false)` `NotReady` never races on
    // `m_sam_out` / `m_sam_grp[gi]` / `sam_done_ev[gi]`.
    {
        uint8_t& pending_st = impl_->sam_async_pending[static_cast<size_t>(gi)];
        int ev_ready = 1;
        if (pending_st == 1u) {
            cudaEvent_t prev_ev = impl_->sam_done_ev[static_cast<size_t>(gi)];
            if (prev_ev != nullptr) {
                const cudaError_t q = cudaEventQuery(prev_ev);
                if (q == cudaErrorNotReady) {
                    ev_ready = 0;
                } else if (q != cudaSuccess) {
                    (void) cudaGetLastError();
                    ev_ready = -1;
                }
            }
        }
        if (!mtp_sam_try_acquire_group_slot_agx(pending_st, ev_ready)) {
            return false;
        }
    }

    bool any_ingest = false;
    for (int i = 0; i < n_slots; ++i) {
        const int sid = slot_ids[i];
        const int na = (n_accepted != nullptr) ? n_accepted[i] : 0;
        const int32_t* src = (accepted_toks != nullptr) ? accepted_toks[i] : nullptr;
        if (sid >= 0 && sid < static_cast<int>(kGpuSamMaxSlots) && src != nullptr && na > 0) {
            any_ingest = true;
            break;
        }
    }

    int ring_slot = -1;
    if (any_ingest) {
        // Non-blocking 32-ring ready-slot probe; temporarily drops `gpu_sam_mu` only if all 32 slots busy.
        ring_slot = impl_->acquire_sam_acc_ring_slot(lk);
    }
    if (!impl_->fence_sam_stream_in(cs)) return false;

    GpuSamIngestBatch ib{};
    ib.arctic_shared = impl_->gpu_sam_arctic_on ? 1u : 0u;
    ib.strict_tenant_isolation = impl_->gpu_sam_shared_swarm_on ? 1u : 0u;
    ib.adapter_epoch = impl_->gpu_sam_adapter_epoch;
    if (any_ingest && ring_slot >= 0) {
        const size_t ring_base_elems =
            static_cast<size_t>(ring_slot) * static_cast<size_t>(kGpuSamMaxSlots) *
            static_cast<size_t>(kGpuSamMaxIngestStep);
        for (int i = 0; i < n_slots; ++i) {
            const int sid = slot_ids[i];
            const int na = (n_accepted != nullptr) ? n_accepted[i] : 0;
            const int32_t* src = (accepted_toks != nullptr) ? accepted_toks[i] : nullptr;
            if (sid < 0 || sid >= static_cast<int>(kGpuSamMaxSlots) || src == nullptr || na <= 0) continue;
            const int clamped = (std::min)(na, kGpuSamMaxIngestStep);
            impl_->sam_prefilter[static_cast<size_t>(sid)].ingest_tokens(src, static_cast<size_t>(clamped));
            const int bi = ib.n_slots++;
            int32_t* h_dst = impl_->h_sam_acc + ring_base_elems + static_cast<size_t>(bi) * kGpuSamMaxIngestStep;
            int32_t* d_dst = impl_->d_sam_acc + ring_base_elems + static_cast<size_t>(bi) * kGpuSamMaxIngestStep;
            std::memcpy(h_dst, src, static_cast<size_t>(clamped) * sizeof(int32_t));
            ib.slot_ids[bi] = static_cast<uint8_t>(sid);
            ib.tenant_keys[bi] = impl_->gpu_sam_slot_tenant[static_cast<size_t>(sid)];
            ib.verdict_toks[bi] = d_dst;
            ib.n_acc_dev[bi] = nullptr;
            ib.fixed_n_acc[bi] = clamped;
            ib.max_n_acc[bi] = clamped;
        }
        if (ib.n_slots > 0) {
            const size_t copy_bytes =
                static_cast<size_t>(ib.n_slots) * static_cast<size_t>(kGpuSamMaxIngestStep) * sizeof(int32_t);
            if (cudaMemcpyAsync(impl_->d_sam_acc + ring_base_elems, impl_->h_sam_acc + ring_base_elems,
                                copy_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaEventRecord(impl_->sam_h2d_ev[static_cast<size_t>(ring_slot)], cs) != cudaSuccess ||
                !cuda::gpu_sam_ingest_accepted_agx(impl_->gpu_sam_pool.view(), ib, static_cast<void*>(cs)) ||
                !impl_->fence_sam_stream_out(cs)) {
                (void) cudaGetLastError();
                return false;
            }
            impl_->sam_h2d_rec[static_cast<size_t>(ring_slot)] = 1;
        }
    }

    // Zero-sync L1 3-gram pre-filter across ALL 1..16 slots (skip per slot when shared corpus is
    // active for that slot so cross-agent shared matches are never bypassed by a local bloom filter).
    GpuSamLookupBatch lb{};
    lb.min_match = 3;
    lb.min_lcs_confident = min_lcs_confident;
    lb.min_drafts_confident = min_drafts_confident;
    lb.only_write_on_confident = 1u;
    lb.arctic_shared = impl_->gpu_sam_arctic_on ? 1u : 0u;
    lb.strict_tenant_isolation = impl_->gpu_sam_shared_swarm_on ? 1u : 0u;
    lb.adapter_epoch = impl_->gpu_sam_adapter_epoch;
    auto& s_ids = impl_->sam_async_slot_ids[static_cast<size_t>(gi)];
    auto& a_map = impl_->sam_async_active_map[static_cast<size_t>(gi)];
    for (int i = 0; i < n_slots; ++i) {
        const int sid = slot_ids[i];
        const int kd = (k_draft != nullptr) ? k_draft[i] : 0;
        if (sid < 0 || sid >= static_cast<int>(kGpuSamMaxSlots) || kd <= 0) continue;
        const uint32_t tk = impl_->gpu_sam_slot_tenant[static_cast<size_t>(sid)];
        const bool slot_uses_shared =
            impl_->gpu_sam_arctic_on &&
            (!impl_->gpu_sam_shared_swarm_on || tk != kGpuSamNoTenantKey);
        if (!slot_uses_shared && !impl_->sam_prefilter[static_cast<size_t>(sid)].maybe_has_prior_match()) {
            continue;
        }
        const int bi = lb.n_slots++;
        lb.slot_ids[bi] = static_cast<uint8_t>(sid);
        lb.tenant_keys[bi] = tk;
        lb.k_draft[bi] = (std::min)(kd, kGpuSamMaxDrafts);
        s_ids[static_cast<size_t>(bi)] = sid;
        a_map[static_cast<size_t>(bi)] = i;
    }
    impl_->sam_async_n_slots[static_cast<size_t>(gi)] = n_slots;
    impl_->sam_async_lb_n[static_cast<size_t>(gi)] = lb.n_slots;
    // Fast zero-sync miss: if 0 slots pass prefilter, OR if any 1 of n_slots misses while per-slot skip is
    // disabled (so `all_matched` is provably 0 on CPU), skip the GPU SAM lookup & blocking `sam_done_ev` sync.
    if (lb.n_slots <= 0 || (lb.n_slots < n_slots && !env().gpu_sam_per_slot_skip)) {
        impl_->sam_async_pending[static_cast<size_t>(gi)] = 2;
        return true;
    }

    // Direct zero-D2H write to mapped pinned host memory (`m_sam_out` / per-group `m_sam_grp + gi`) + non-blocking event.
    GpuSamTrieDevView mview = impl_->gpu_sam_pool.view();
    mview.out = impl_->m_sam_out;
    mview.group_flag = impl_->m_sam_grp + static_cast<size_t>(gi);
    if (!cuda::gpu_sam_lookup_drafts_agx(mview, lb, static_cast<void*>(cs)) ||
        cudaEventRecord(impl_->sam_done_ev[static_cast<size_t>(gi)], cs) != cudaSuccess ||
        !impl_->fence_sam_stream_out(cs)) {
        (void) cudaGetLastError();
        return false;
    }
    impl_->sam_async_pending[static_cast<size_t>(gi)] = 1;
    return true;
}

int GroupMtpStageState::gpu_sam_try_harvest_group(int gi, bool wait,
                                                  GpuSamLookupResult* out_results,
                                                  bool& out_all_matched) noexcept {
    out_all_matched = false;
    if (!gpu_sam_active() || gi < 0 || gi >= static_cast<int>(impl_->sam_async_pending.size())) {
        return -1;
    }
    std::unique_lock<std::mutex> lk(impl_->gpu_sam_mu);
    const uint8_t state = impl_->sam_async_pending[static_cast<size_t>(gi)];
    if (state == 0) return -1;
    const int n_slots = impl_->sam_async_n_slots[static_cast<size_t>(gi)];
    const int lb_n = impl_->sam_async_lb_n[static_cast<size_t>(gi)];
    if (state == 2) {
        // Fast-path C1 pre-filter miss or 0-slot lookup: ZERO GPU sync.
        impl_->sam_async_pending[static_cast<size_t>(gi)] = 0;
        if (out_results != nullptr) {
            for (int i = 0; i < n_slots; ++i) {
                out_results[i] = GpuSamLookupResult{};
                for (int d = 0; d < kGpuSamMaxDrafts; ++d) out_results[i].draft_toks[d] = -1;
                out_results[i].match_pos = kGpuSamInvalidPos;
            }
        }
        return 1;
    }
    const strata::core::OnDevice on_dev(impl_->gpu_sam_pool.device());
    cudaEvent_t ev = impl_->sam_done_ev[static_cast<size_t>(gi)];
    cudaError_t ce = cudaEventQuery(ev);
    if (ce == cudaErrorNotReady) {
        if (!wait) return 0;
        // Drop `gpu_sam_mu` across blocking event sync so concurrent prompt readers never stall.
        lk.unlock();
        ce = cudaEventSynchronize(ev);
        lk.lock();
    }
    impl_->sam_async_pending[static_cast<size_t>(gi)] = 0;
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    if (out_results != nullptr) {
        for (int i = 0; i < n_slots; ++i) {
            out_results[i] = GpuSamLookupResult{};
            for (int d = 0; d < kGpuSamMaxDrafts; ++d) out_results[i].draft_toks[d] = -1;
            out_results[i].match_pos = kGpuSamInvalidPos;
        }
        const auto& s_ids = impl_->sam_async_slot_ids[static_cast<size_t>(gi)];
        const auto& a_map = impl_->sam_async_active_map[static_cast<size_t>(gi)];
        for (int bi = 0; bi < lb_n; ++bi) {
            const int orig_i = a_map[static_cast<size_t>(bi)];
            const int sid = s_ids[static_cast<size_t>(bi)];
            out_results[orig_i] = impl_->h_sam_out[sid];
        }
    }
    out_all_matched = (lb_n == n_slots && impl_->h_sam_grp[static_cast<size_t>(gi)].all_matched != 0u);
    return 1;
}

bool GroupMtpStageState::gpu_sam_ingest_and_lookup_group(const int* slot_ids,
                                                         const int32_t* const* accepted_toks,
                                                         const int* n_accepted,
                                                         const int* k_draft,
                                                         int n_slots,
                                                         GpuSamLookupResult* out_results,
                                                         bool& out_all_matched,
                                                         int min_lcs_confident,
                                                         int min_drafts_confident,
                                                         void* stream) noexcept {
    if (!gpu_sam_launch_group_async(0, slot_ids, accepted_toks, n_accepted, k_draft, n_slots,
                                    min_lcs_confident, min_drafts_confident, stream)) {
        out_all_matched = false;
        return false;
    }
    return gpu_sam_try_harvest_group(0, /*wait=*/true, out_results, out_all_matched) == 1;
}

bool GroupMtpStageState::gpu_sam_try_launch_cond_handoff(int gi,
                                                         strata::core::MtpDrafter* sm,
                                                         int slot_id,
                                                         const float* src_rows,
                                                         const int32_t* accepted_toks,
                                                         int64_t pos0,
                                                         int keep,
                                                         int k_draft_sam,
                                                         int n_out_mtp,
                                                         int min_lcs_confident,
                                                         int min_drafts_confident,
                                                         std::string& err) noexcept {
    err.clear();
    if (!gpu_sam_direct_handoff_active() || sm == nullptr || src_rows == nullptr ||
        accepted_toks == nullptr || keep <= 0 ||
        slot_id < 0 || slot_id >= static_cast<int>(kGpuSamMaxSlots) ||
        slot_id >= impl_->n_slots ||
        gi < 0 || gi >= static_cast<int>(impl_->sam_done_ev.size()) ||
        impl_->h_sam_cond_lb == nullptr || impl_->m_sam_cond_lb == nullptr ||
        sm->device() != impl_->gpu_sam_pool.device()) {
        return false;
    }
    const strata::core::OnDevice on_dev(sm->device());
    cudaStream_t sm_cs = sm->stream();

    // Defer acquiring `gpu_sam_mu` + SAM ingest + mapped-batch staging into `on_ready_ingest` so:
    //   1) Cold CUDA Graph capture / `shared_kv_prepare_write` NEVER hold `gpu_sam_mu`.
    //   2) Ineligible or capture-fail fallbacks (`rc == -1`) NEVER ingest tokens twice.
    //   3) `sam_done_ev` check queries non-blockingly unlocked; `sam_h2d_ev` uses the 32-ring
    //      ready-slot probe with zero blocking sync on hot path and zero lock nesting with `done_mu`.
    struct CondIngestCtx {
        Impl* impl = nullptr;
        std::unique_lock<std::mutex> sam_lk;
        int gi = 0;
        int slot_id = 0;
        const int32_t* accepted_toks = nullptr;
        int keep = 0;
        int k_draft_sam = 0;
        int min_lcs_confident = 0;
        int min_drafts_confident = 0;
    };
    CondIngestCtx ictx{impl_.get(), std::unique_lock<std::mutex>(impl_->gpu_sam_mu, std::defer_lock),
                       gi, slot_id, accepted_toks, keep, k_draft_sam,
                       min_lcs_confident, min_drafts_confident};
    auto on_ready_ingest = [](void* vctx, void* stream_ptr, std::string& cb_err) -> bool {
        auto* c = static_cast<CondIngestCtx*>(vctx);
        Impl* im = c->impl;
        cudaStream_t cs = static_cast<cudaStream_t>(stream_ptr);
        const size_t gidx = static_cast<size_t>(c->gi);
        // Query-first check on prior cond-graph completion strictly OUTSIDE `gpu_sam_mu` & `done_mu`.
        cudaEvent_t prev_cond_ev = nullptr;
        {
            std::lock_guard<std::mutex> dlk(im->done_mu);
            if (gidx < im->sam_cond_recorded.size() && im->sam_cond_recorded[gidx] != 0 &&
                gidx < im->sam_done_ev.size()) {
                prev_cond_ev = im->sam_done_ev[gidx];
            }
        }
        if (prev_cond_ev != nullptr) {
            const cudaError_t q = cudaEventQuery(prev_cond_ev);
            if (q == cudaErrorNotReady) {
                (void) cudaEventSynchronize(prev_cond_ev);
            } else if (q != cudaSuccess) {
                (void) cudaGetLastError();
            }
            std::lock_guard<std::mutex> dlk(im->done_mu);
            if (gidx < im->sam_cond_recorded.size()) im->sam_cond_recorded[gidx] = 0;
        }
        c->sam_lk.lock();
        if (gidx < im->sam_async_pending.size() && im->sam_async_pending[gidx] != 0u) {
            if (im->sam_async_pending[gidx] == 1u && gidx < im->sam_done_ev.size() &&
                im->sam_done_ev[gidx] != nullptr) {
                cudaEvent_t pending_ev = im->sam_done_ev[gidx];
                const cudaError_t pq = cudaEventQuery(pending_ev);
                if (pq == cudaErrorNotReady) {
                    c->sam_lk.unlock();
                    (void) cudaEventSynchronize(pending_ev);
                    c->sam_lk.lock();
                } else if (pq != cudaSuccess) {
                    (void) cudaGetLastError();
                }
            }
            im->sam_async_pending[gidx] = 0u;
        }
        const int ring_slot = im->acquire_sam_acc_ring_slot(c->sam_lk);
        // Cross-stream fence (0 host sync): wait for any prior `gpu_sam_stream` or peer-stream SAM op.
        if (!im->fence_sam_stream_in(cs)) {
            cb_err = "cond-sam: cross-stream fence in failed";
            return false;
        }
        const size_t ring_base_elems =
            static_cast<size_t>(ring_slot) * static_cast<size_t>(kGpuSamMaxSlots) *
            static_cast<size_t>(kGpuSamMaxIngestStep);
        const int clamped = (std::min)(c->keep, kGpuSamMaxIngestStep);
        im->sam_prefilter[static_cast<size_t>(c->slot_id)].ingest_tokens(
            c->accepted_toks, static_cast<size_t>(clamped));
        int32_t* h_dst = im->h_sam_acc + ring_base_elems;
        int32_t* d_dst = im->d_sam_acc + ring_base_elems;
        std::memcpy(h_dst, c->accepted_toks, static_cast<size_t>(clamped) * sizeof(int32_t));
        const uint32_t tk = im->gpu_sam_slot_tenant[static_cast<size_t>(c->slot_id)];
        GpuSamIngestBatch ib{};
        ib.n_slots = 1;
        ib.arctic_shared = im->gpu_sam_arctic_on ? 1u : 0u;
        ib.strict_tenant_isolation = im->gpu_sam_shared_swarm_on ? 1u : 0u;
        ib.adapter_epoch = im->gpu_sam_adapter_epoch;
        ib.slot_ids[0] = static_cast<uint8_t>(c->slot_id);
        ib.tenant_keys[0] = tk;
        ib.verdict_toks[0] = d_dst;
        ib.fixed_n_acc[0] = clamped;
        ib.max_n_acc[0] = clamped;
        if (cudaMemcpyAsync(d_dst, h_dst, static_cast<size_t>(clamped) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaEventRecord(im->sam_h2d_ev[static_cast<size_t>(ring_slot)], cs) != cudaSuccess ||
            !cuda::gpu_sam_ingest_accepted_agx(im->gpu_sam_pool.view(), ib, static_cast<void*>(cs)) ||
            !im->fence_sam_stream_out(cs)) {
            cb_err = std::string("cond-sam ingest: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        im->sam_h2d_rec[static_cast<size_t>(ring_slot)] = 1;

        // Stage mapped GpuSamLookupBatch (read coherently via ld.global.cv inside conditional graph).
        GpuSamLookupBatch& lb = im->h_sam_cond_lb[gidx];
        lb = GpuSamLookupBatch{};
        lb.n_slots = 1;
        lb.slot_ids[0] = static_cast<uint8_t>(c->slot_id);
        lb.tenant_keys[0] = tk;
        lb.k_draft[0] = (std::max)(0, (std::min)(c->k_draft_sam, kGpuSamMaxDrafts));
        lb.min_match = 3;
        lb.min_lcs_confident = c->min_lcs_confident;
        lb.min_drafts_confident = c->min_drafts_confident;
        lb.only_write_on_confident = 1u;
        lb.arctic_shared = im->gpu_sam_arctic_on ? 1u : 0u;
        lb.strict_tenant_isolation = im->gpu_sam_shared_swarm_on ? 1u : 0u;
        lb.adapter_epoch = im->gpu_sam_adapter_epoch;
        im->h_sam_grp[gidx] = GpuSamGroupFlag{};
        std::atomic_thread_fence(std::memory_order_release);
        return true;
    };

    // Launch ONE CU_GRAPH_COND_TYPE_IF graph: committed KV catch-up + SAM lookup -> IF(!all_matched) { blk.40 }.
    GpuSamTrieDevView mv = impl_->gpu_sam_pool.view();
    mv.out = impl_->m_sam_out;
    mv.group_flag = impl_->m_sam_grp + static_cast<size_t>(gi);
    const int rc = mtp_try_launch_cond_sam_handoff_agx(
        *sm, mv, impl_->m_sam_cond_lb + static_cast<size_t>(gi),
        src_rows, accepted_toks, pos0, keep, n_out_mtp,
        static_cast<void*>(impl_->ev_copied[static_cast<size_t>(gi)]),
        static_cast<void*>(impl_->sam_done_ev[static_cast<size_t>(gi)]),
        +on_ready_ingest, &ictx, err);
    if (rc != 1) {
        if (rc < 0) err.clear();
        return false;
    }
    // Cross-stream exit fence (0 host sync): subsequent `gpu_sam_stream` ops wait on `sm_cs` completion.
    if (ictx.sam_lk.owns_lock()) {
        (void) impl_->fence_sam_stream_out(sm_cs);
        ictx.sam_lk.unlock();
    }
    {
        std::lock_guard<std::mutex> lk(impl_->done_mu);
        impl_->sam_cond_recorded[static_cast<size_t>(gi)] = 1;
        impl_->leader_last_wide_ev[sm] = {impl_->sam_done_ev[static_cast<size_t>(gi)], sm->device(), sm_cs};
        const int p_idx = impl_->grp_pool[static_cast<size_t>(gi)];
        if (p_idx >= 0 && p_idx < Impl::kMaxPools && impl_->pool_leader_slot[static_cast<size_t>(p_idx)] == slot_id) {
            impl_->pool_last_wide_ev[static_cast<size_t>(p_idx)] = impl_->sam_done_ev[static_cast<size_t>(gi)];
            impl_->pool_last_wide_dev[static_cast<size_t>(p_idx)] = sm->device();
        }
    }
    Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(slot_id)];
    sr.last_raw_drafts.store(0, std::memory_order_relaxed);
    sr.last_raw_anchor_pos.store(-1, std::memory_order_relaxed);
    sr.async_direct = false;
    sr.cond_handoff = true;
    sr.full_chain_cond = false;
    sr.cond_drafter = sm;
    sr.group_idx = gi;
    sr.n_drafts = n_out_mtp;
    sr.target_drafts = n_out_mtp;
    sr.ok = true;
    sr.err.clear();
    sr.done.store(0, std::memory_order_relaxed);
    sr.in_flight.store(1, std::memory_order_release);
    return true;
}

int GroupMtpStageState::poll_cond_sam_slot(int b, bool wait, bool& out_sam_hit,
                                           GpuSamLookupResult& out_sam_res,
                                           int32_t* out_draft, float* out_prob, int& out_n_drafts,
                                           int max_drafts, float min_p, std::string& err) noexcept {
    out_sam_hit = false;
    if (!impl_ || b < 0 || b >= impl_->n_slots) return 2;
    Impl::SlotWideResult& sr = *impl_->slot_res[static_cast<size_t>(b)];
    if (sr.in_flight.load(std::memory_order_acquire) == 0) return 2;

    // Multi-pool captured full-chain CU_GRAPH_COND_TYPE_IF (`STRATA_MTP_FULL_CHAIN_GRAPH=1`):
    if (sr.full_chain_cond) {
        const int gi = sr.group_idx;
        if (gi < 0 || gi >= impl_->n_groups || impl_->ev_wide[static_cast<size_t>(gi)] == nullptr) {
            sr.full_chain_cond = false;
            sr.in_flight.store(0, std::memory_order_release);
            err = "full-chain cond poll: missing ev_wide";
            return -1;
        }
        const strata::core::OnDevice on_w(impl_->ev_wide_dev[static_cast<size_t>(gi)]);
        const cudaError_t ce = wait ? cudaEventSynchronize(impl_->ev_wide[static_cast<size_t>(gi)])
                                    : cudaEventQuery(impl_->ev_wide[static_cast<size_t>(gi)]);
        if (ce == cudaErrorNotReady) return 0;
        sr.full_chain_cond = false;
        sr.done.store(1, std::memory_order_release);
        sr.in_flight.store(0, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(impl_->done_mu);
            impl_->ev_wide_recorded[static_cast<size_t>(gi)] = 0;
            impl_->grp_wide_async_pending[static_cast<size_t>(gi)] = 0;
            if (gi < static_cast<int>(impl_->sam_cond_recorded.size())) {
                impl_->sam_cond_recorded[static_cast<size_t>(gi)] = 0;
            }
        }
        if (ce != cudaSuccess) {
            err = std::string("full-chain cond poll: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return -1;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        out_sam_res = GpuSamLookupResult{};
        const bool have_sam_slot = (impl_->h_sam_out != nullptr && b < static_cast<int>(kGpuSamMaxSlots));
        if (have_sam_slot) {
            out_sam_res = impl_->h_sam_out[static_cast<size_t>(b)];
        }
        const uint32_t all_ok = (impl_->h_sam_grp != nullptr)
            ? *static_cast<const volatile uint32_t*>(&impl_->h_sam_grp[static_cast<size_t>(gi)].all_matched)
            : 0u;
        if (all_ok != 0u && have_sam_slot) {
            sr.last_raw_drafts.store(0, std::memory_order_release);
            sr.last_raw_anchor_pos.store(-1, std::memory_order_release);
            out_sam_hit = true;
            out_n_drafts = 0;
            return 1;
        }
        out_sam_hit = false;
        const int32_t* gd = impl_->grp_wide_out_drafts[static_cast<size_t>(gi)];
        const float* gp = impl_->grp_wide_out_probs[static_cast<size_t>(gi)];
        const int slot_cap = (sr.target_drafts > 0) ? (std::min)(sr.n_drafts, sr.target_drafts) : sr.n_drafts;
        const int avail = (std::max)(1, (std::min)(slot_cap, (std::min)(8, (std::max)(1, max_drafts))));
        float raw_p[8]{};
        for (int k = 0; k < avail; ++k) {
            const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(sr.out_stride) +
                               static_cast<size_t>(sr.rank_in_chunk);
            out_draft[k] = gd[idx];
            raw_p[k] = gp[idx];
            if (out_prob != nullptr) out_prob[k] = raw_p[k];
        }
        const float cum_tau = strata::spec::mtp_conf_tau_env();
        float cum_p = 1.0f;
        int n_keep = 1;
        while (n_keep < avail &&
               strata::spec::mtp_continue_draft(raw_p[n_keep - 1], min_p, cum_tau, cum_p)) {
            ++n_keep;
        }
        sr.last_raw_drafts.store(avail, std::memory_order_release);
        out_n_drafts = n_keep;
        return 1;
    }

    if (!sr.cond_handoff) return 2;
    const int gi = sr.group_idx;
    if (gi < 0 || gi >= static_cast<int>(impl_->sam_done_ev.size()) || impl_->sam_done_ev[static_cast<size_t>(gi)] == nullptr) {
        sr.cond_handoff = false;
        sr.in_flight.store(0, std::memory_order_release);
        err = "cond-sam poll: missing sam_done_ev";
        return -1;
    }
    const strata::core::OnDevice on_dev(impl_->gpu_sam_pool.device());
    cudaEvent_t ev = impl_->sam_done_ev[static_cast<size_t>(gi)];
    const cudaError_t ce = wait ? cudaEventSynchronize(ev) : cudaEventQuery(ev);
    if (ce == cudaErrorNotReady) return 0;
    sr.cond_handoff = false;
    sr.in_flight.store(0, std::memory_order_release);
    if (gi < static_cast<int>(impl_->sam_cond_recorded.size())) {
        std::lock_guard<std::mutex> dlk(impl_->done_mu);
        impl_->sam_cond_recorded[static_cast<size_t>(gi)] = 0;
    }
    if (ce != cudaSuccess) {
        err = std::string("cond-sam poll: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return -1;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t all_ok = *static_cast<const volatile uint32_t*>(&impl_->h_sam_grp[static_cast<size_t>(gi)].all_matched);
    if (all_ok != 0u) {
        sr.last_raw_drafts.store(0, std::memory_order_release);
        sr.last_raw_anchor_pos.store(-1, std::memory_order_release);
        out_sam_hit = true;
        out_sam_res = impl_->h_sam_out[static_cast<size_t>(b)];
        out_n_drafts = 0;
        return 1;
    }
    out_sam_hit = false;
    strata::core::MtpDrafter* sm = sr.cond_drafter;
    if (sm == nullptr) { err = "cond-sam poll: null drafter"; return -1; }
    const int32_t* tok = sm->chain_tok();
    const float* prob = sm->chain_prob();
    const int avail = (std::max)(1, (std::min)(sr.n_drafts, (std::min)(8, (std::max)(1, max_drafts))));
    for (int k = 0; k < avail; ++k) {
        out_draft[k] = tok[k];
        if (out_prob != nullptr) out_prob[k] = prob[k];
    }
    const float cum_tau = strata::spec::mtp_conf_tau_env();
    float cum_p = 1.0f;
    int n_keep = 1;
    while (n_keep < avail &&
           strata::spec::mtp_continue_draft(prob[n_keep - 1], min_p, cum_tau, cum_p)) {
        ++n_keep;
    }
    sr.last_raw_drafts.store(avail, std::memory_order_release);
    out_n_drafts = n_keep;
    return 1;
}

void GroupMtpStageState::observe_verdict_ema(int gi, int total_drafted, int total_accepted,
                                             double step_ms, int total_produced_toks) noexcept {
    observe_verdict_ema_mle(gi, total_drafted, total_accepted, 0, 0, step_ms, total_produced_toks);
}

void GroupMtpStageState::observe_verdict_ema_mle(int gi, int total_mle_trials, int total_accepted,
                                                 int p2_trials, int p2_accepted,
                                                 double step_ms, int total_produced_toks) noexcept {
    if (!impl_ || gi < 0 || gi >= static_cast<int>(impl_->grp_ema.size())) return;
    double eff_ms = step_ms;
    if (eff_ms <= 0.0 && gi < static_cast<int>(impl_->grp_last_verdict.size())) {
        const auto now = std::chrono::steady_clock::now();
        if (impl_->grp_last_verdict_valid[static_cast<size_t>(gi)] != 0) {
            eff_ms = std::chrono::duration<double, std::milli>(
                now - impl_->grp_last_verdict[static_cast<size_t>(gi)]).count();
        }
        impl_->grp_last_verdict[static_cast<size_t>(gi)] = now;
        impl_->grp_last_verdict_valid[static_cast<size_t>(gi)] = 1;
    }
    impl_->grp_ema[static_cast<size_t>(gi)].observe_verdict_mle(
        total_mle_trials, total_accepted, p2_trials, p2_accepted, eff_ms, total_produced_toks);
}

strata::program::piped_spec::AdaptiveDepthEmaState* GroupMtpStageState::ema_state_for_group(int gi) noexcept {
    if (!impl_ || gi < 0 || gi >= static_cast<int>(impl_->grp_ema.size())) return nullptr;
    return &impl_->grp_ema[static_cast<size_t>(gi)];
}

bool GroupMtpStageState::check_grace_stall_elapsed(int gi, double threshold_ms) noexcept {
    if (!impl_ || gi < 0 || gi >= static_cast<int>(impl_->grp_stall_armed.size()) || threshold_ms <= 0.0) {
        return false;
    }
    const auto now = std::chrono::steady_clock::now();
    if (impl_->grp_stall_armed[static_cast<size_t>(gi)] == 0) {
        impl_->grp_stall_since[static_cast<size_t>(gi)] = now;
        impl_->grp_stall_armed[static_cast<size_t>(gi)] = 1;
        return false;
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        now - impl_->grp_stall_since[static_cast<size_t>(gi)]).count();
    return elapsed_ms >= threshold_ms;
}

void GroupMtpStageState::clear_grace_stall(int gi) noexcept {
    if (!impl_ || gi < 0 || gi >= static_cast<int>(impl_->grp_stall_armed.size())) return;
    impl_->grp_stall_armed[static_cast<size_t>(gi)] = 0;
}

void GroupMtpStageState::observe_slot_spec_verdict(int b, uint64_t req_gen, bool is_sam,
                                                   int trials, int accepted) noexcept {
    if (!impl_ || b < 0 || b >= static_cast<int>(impl_->slot_calib.size()) || trials <= 0) return;
    auto& st = impl_->slot_calib[static_cast<size_t>(b)];
    if (req_gen != 0 && st.req_gen != req_gen) {
        st = Impl::SlotSpecCalib{};
        st.req_gen = req_gen;
    }
    constexpr float kDecay = 15.0f / 16.0f;
    const float tr = static_cast<float>(trials);
    const float ac = static_cast<float>((std::max)(0, (std::min)(accepted, trials)));
    if (is_sam) {
        st.sam_num = st.sam_num * kDecay + ac;
        st.sam_den = st.sam_den * kDecay + tr;
        st.sam_retry_armed = false;
        st.sam_skip_steps = 0;
    } else {
        st.mtp_num = st.mtp_num * kDecay + ac;
        st.mtp_den = st.mtp_den * kDecay + tr;
    }
}

float GroupMtpStageState::slot_alpha_mtp(int b, uint64_t req_gen, bool& out_calibrated) const noexcept {
    constexpr float kPriorNum = 0.68f * 2.0f;
    constexpr float kPriorDen = 2.0f;
    out_calibrated = false;
    if (!impl_ || b < 0 || b >= static_cast<int>(impl_->slot_calib.size())) return 0.68f;
    const auto& st = impl_->slot_calib[static_cast<size_t>(b)];
    if (req_gen != 0 && st.req_gen != req_gen) return 0.68f;
    out_calibrated = (st.mtp_den >= 2.0f);
    return (kPriorNum + st.mtp_num) / (kPriorDen + st.mtp_den);
}

float GroupMtpStageState::slot_alpha_sam(int b, uint64_t req_gen) const noexcept {
    constexpr float kPriorNum = 0.94f * 4.0f;
    constexpr float kPriorDen = 4.0f;
    if (!impl_ || b < 0 || b >= static_cast<int>(impl_->slot_calib.size())) return 0.94f;
    const auto& st = impl_->slot_calib[static_cast<size_t>(b)];
    if (req_gen != 0 && st.req_gen != req_gen) return 0.94f;
    return (kPriorNum + st.sam_num) / (kPriorDen + st.sam_den);
}

bool GroupMtpStageState::slot_sam_gated(int b, uint64_t req_gen, bool advance_retry) noexcept {
    constexpr float kSamGateThresh = 0.45f;
    constexpr int kSamRetryInterval = 16;
    if (!impl_ || b < 0 || b >= static_cast<int>(impl_->slot_calib.size())) return false;
    auto& st = impl_->slot_calib[static_cast<size_t>(b)];
    if (req_gen != 0 && st.req_gen != req_gen) return false;
    constexpr float kPriorNum = 0.94f * 4.0f;
    constexpr float kPriorDen = 4.0f;
    const float alpha_sam = (kPriorNum + st.sam_num) / (kPriorDen + st.sam_den);
    if (alpha_sam >= kSamGateThresh) return false;
    if (st.sam_retry_armed) return false;
    if (advance_retry) {
        ++st.sam_skip_steps;
        if (st.sam_skip_steps >= kSamRetryInterval) {
            st.sam_skip_steps = 0;
            st.sam_retry_armed = true;
            return false;
        }
    }
    return true;
}

int GroupMtpStageState::group_knapsack_target_s(int gi) const noexcept {
    if (!impl_ || gi < 0 || gi >= static_cast<int>(impl_->grp_knap_target_s.size())) return 0;
    return impl_->grp_knap_target_s[static_cast<size_t>(gi)];
}

void GroupMtpStageState::record_group_knapsack_target_s(int gi, int target_s) noexcept {
    if (!impl_ || gi < 0 || gi >= static_cast<int>(impl_->grp_knap_target_s.size())) return;
    impl_->grp_knap_target_s[static_cast<size_t>(gi)] = target_s;
}

// =================================================================================================
// Sparse QSA Indexer Selection Reuse Across MTP Draft Chains (`STRATA_MTP_REUSE_QSA_INDEX=1`)
// =================================================================================================

bool mtp_reuse_qsa_index_enabled_agx() noexcept {
    return env().mtp_reuse_qsa_index;
}

void mtp_stage_qsa_reuse_agx(int32_t* d_qsa_sel, int32_t* h_qsa_floor, const int32_t* qsa_sel_row,
                             int qsa_sel_cap, int32_t floor_val, void* stream) noexcept {
    if (!env().mtp_reuse_qsa_index || d_qsa_sel == nullptr || h_qsa_floor == nullptr) return;
    *h_qsa_floor = floor_val;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaError_t ce = cudaSuccess;
    if (qsa_sel_row != nullptr && qsa_sel_cap > 0) {
        const int cp_n = std::min(qsa_sel_cap, 2051);
        ce = cudaMemcpyAsync(d_qsa_sel, qsa_sel_row, static_cast<size_t>(cp_n) * sizeof(int32_t),
                             cudaMemcpyDeviceToDevice, cs);
        if (ce == cudaSuccess && cp_n < cuda::kMtpQsaReuseHalfInts) {
            ce = cudaMemsetAsync(d_qsa_sel + cp_n, 0xff,
                                 static_cast<size_t>(cuda::kMtpQsaReuseHalfInts - cp_n) * sizeof(int32_t), cs);
        }
        // Reset mutable cache count sentinel at [4127] without touching immutable input half [0..2063].
        if (ce == cudaSuccess) {
            ce = cudaMemsetAsync(d_qsa_sel + cuda::kMtpQsaReuseCountIdx, 0xff, sizeof(int32_t), cs);
        }
    } else {
        // Fill both halves with -1 (`kMtpQsaReuseDenseSentinel`) so step 0 preserves exact recent dense window.
        ce = cudaMemsetAsync(d_qsa_sel, 0xff,
                             static_cast<size_t>(cuda::kMtpQsaReuseTotalInts) * sizeof(int32_t), cs);
    }
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
    }
}

bool mtp_try_qsa_sparse_reuse_agx(int32_t* d_qsa_sel, int32_t* m_qsa_floor, int32_t* step,
                                  int T, bool is_draft_step, int32_t* ident, int64_t cap,
                                  int eff_win, void* stream) noexcept {
    if (!env().mtp_reuse_qsa_index || d_qsa_sel == nullptr || m_qsa_floor == nullptr ||
        step == nullptr || ident == nullptr || T <= 0 || cap <= 0) {
        return false;
    }
    if (is_draft_step && T == 1) {
        return cuda::try_mtp_qsa_sparse_reuse_append_agx(
            step, d_qsa_sel, eff_win, ident, static_cast<long long>(cap), m_qsa_floor, stream);
    }
    return cuda::try_mtp_qsa_sparse_reuse_init_agx(
        step, T, d_qsa_sel, /*max_sparse=*/512, /*local_win=*/512, eff_win,
        ident, static_cast<long long>(cap), m_qsa_floor, stream);
}

}  // namespace strata::agx
