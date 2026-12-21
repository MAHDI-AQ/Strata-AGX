// include/strata/core/mtp_group_dist.hpp - Group-coherent 2-pool distributed MTP planning,
// async pinned host-bounce transfer planning, and packed wide-chain H2D bundle helpers.
#pragma once

#ifdef STRATA_Q4_OPT

#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::core {

/// Minimum estimated post-model-load free VRAM headroom required on the peer GPU
/// (e.g. CUDA0) before activating the second shared MTP drafter pool.
inline constexpr uint64_t kGroupDistMtpMinHeadroomMib = 1200ull;
inline constexpr uint64_t kGroupDistMtpMinHeadroomBytes = kGroupDistMtpMinHeadroomMib << 20;

/// Saturating post-model-load free VRAM estimator for a candidate peer MTP GPU.
inline uint64_t estimate_peer_post_load_free_bytes(uint64_t free_now_bytes,
                                                   uint64_t unalloc_experts_bytes,
                                                   uint64_t unalloc_ple_vram_bytes,
                                                   uint64_t unalloc_stage_overhead_bytes) noexcept {
    uint64_t rem = free_now_bytes;
    auto sub_sat = [&](uint64_t v) noexcept { rem = (rem > v) ? (rem - v) : 0ull; };
    sub_sat(unalloc_experts_bytes);
    sub_sat(unalloc_ple_vram_bytes);
    sub_sat(unalloc_stage_overhead_bytes);
    return rem;
}

struct GroupDistMtpInputs {
    bool flag_enabled = false;               ///< STRATA_GROUP_DISTRIBUTED_MTP=1
    bool explicit_distributed_mode = false;  ///< --batch-mtp-mode distributed (legacy per-slot round-robin)
    int num_stages = 1;                      ///< pipeline stage count (1 + stages.size())
    int batch_size = 0;                      ///< total batch slots
    int batch_groups = 1;                    ///< pipeline groups (--batch-groups)
    int home_stage = 0;                      ///< primary MTP stage (normally last stage)
    int peer_stage = 0;                      ///< secondary MTP stage (normally stage 0)
    int home_dev = 0;                        ///< CUDA device id for home_stage
    int peer_dev = 0;                        ///< CUDA device id for peer_stage
    bool draft_vocab_ok = false;             ///< draft_vocab.bin present & not STRATA_MTP_FULL_HEAD=1
    bool peer_has_qsa = false;               ///< peer stage owns >= 1 QSA layer state for qsa_primary()
    uint64_t peer_free_est_bytes = 0;        ///< estimated post-model-load free VRAM on peer_dev
    uint64_t min_headroom_bytes = kGroupDistMtpMinHeadroomBytes;
};

/// Group-coherent 2-pool MTP placement plan:
///   - Even groups (g % 2 == 0) stay on `home_dev` (e.g. CUDA3 / last_dev)
///   - Odd groups  (g % 2 == 1) run on `peer_dev` (e.g. CUDA0 / first_dev)
/// Every slot in group `g` is pinned to the SAME GPU so `wide_chain` (5..8 slots)
/// and `quad_chain` (4 slots) remain 100% intact with zero fragmentation.
struct GroupDistMtpPlan {
    bool active = false;
    int home_stage = 0;
    int peer_stage = 0;
    int home_dev = 0;
    int peer_dev = 0;
    int n_groups = 1;
    int group_size = 1;
    uint64_t peer_free_est_bytes = 0;
    const char* fallback_reason = nullptr;

    int group_of_slot(int slot_idx) const noexcept {
        if (slot_idx < 0 || group_size <= 0) return 0;
        return slot_idx / group_size;
    }

    int stage_for_group(int g) const noexcept {
        if (!active) return home_stage;
        return (g & 1) ? peer_stage : home_stage;
    }

    int device_for_group(int g) const noexcept {
        if (!active) return home_dev;
        return (g & 1) ? peer_dev : home_dev;
    }

    int stage_for_slot(int slot_idx) const noexcept {
        return stage_for_group(group_of_slot(slot_idx));
    }

    int device_for_slot(int slot_idx) const noexcept {
        return device_for_group(group_of_slot(slot_idx));
    }

    bool group_uses_peer(int g) const noexcept {
        return active && ((g & 1) != 0);
    }

    bool group_needs_host_bounce(int g, int last_dev) const noexcept {
        return device_for_group(g) != last_dev;
    }
};

inline GroupDistMtpPlan plan_group_distributed_mtp(const GroupDistMtpInputs& in) noexcept {
    GroupDistMtpPlan p{};
    p.home_stage = in.home_stage;
    p.peer_stage = in.peer_stage;
    p.home_dev = in.home_dev;
    p.peer_dev = in.peer_dev;
    p.peer_free_est_bytes = in.peer_free_est_bytes;
    if (in.batch_groups > 0 && in.batch_size >= in.batch_groups && (in.batch_size % in.batch_groups) == 0) {
        p.n_groups = in.batch_groups;
        p.group_size = in.batch_size / in.batch_groups;
    } else {
        p.n_groups = 1;
        p.group_size = std::max(1, in.batch_size);
    }
    if (!in.flag_enabled) {
        p.fallback_reason = "STRATA_GROUP_DISTRIBUTED_MTP disabled";
        return p;
    }
    if (in.explicit_distributed_mode) {
        p.fallback_reason = "explicit distributed MTP mode active";
        return p;
    }
    if (in.num_stages < 2 || in.home_dev == in.peer_dev || in.home_stage == in.peer_stage) {
        p.fallback_reason = "fewer than 2 distinct pipeline devices";
        return p;
    }
    if (in.batch_groups < 2 || in.batch_size < in.batch_groups || (in.batch_size % in.batch_groups) != 0) {
        p.fallback_reason = "requires >= 2 evenly divided batch groups";
        return p;
    }
    if (!in.draft_vocab_ok) {
        p.fallback_reason = "peer MTP pool requires draft_vocab.bin (STRATA_MTP_FULL_HEAD=0)";
        return p;
    }
    if (!in.peer_has_qsa) {
        p.fallback_reason = "peer stage has no QSA layer state";
        return p;
    }
    if (in.peer_free_est_bytes < in.min_headroom_bytes) {
        p.fallback_reason = "peer device post-load free VRAM below 1200 MiB headroom";
        return p;
    }
    p.active = true;
    p.fallback_reason = nullptr;
    return p;
}

/// Transfer strategy for copying one group's final residuals from `last_dev` (Stage 3)
/// to that group's MTP drafter device. Cross-device hops ALWAYS use async pinned host-bounce
/// (never assuming cudaDeviceCanAccessPeer == 1 on X570 / consumer topologies).
enum class GroupResidualTransferKind : uint8_t {
    SameDeviceSingleD2D = 0,
    AsyncPinnedHostBounce = 1,
};

struct GroupResidualTransferPlan {
    GroupResidualTransferKind kind = GroupResidualTransferKind::SameDeviceSingleD2D;
    int src_dev = 0;
    int dst_dev = 0;
    int n_rows = 0;
    size_t copy_bytes = 0;
    bool assumes_peer_access = false;     ///< always false (X570-safe)
    int s3_stream_copies = 1;             ///< always 1 contiguous D2D on S3 vk.stream()
    int s3_stream_events = 1;             ///< always 1 cudaEventRecord on S3 vk.stream()
    int d2h_copies = 0;                   ///< 1 for AsyncPinnedHostBounce, 0 for same-device
    int h2d_copies = 0;                   ///< 1 for AsyncPinnedHostBounce, 0 for same-device
};

inline GroupResidualTransferPlan plan_group_residual_transfer(int last_dev, int mtp_dev,
                                                              int n_rows, size_t row_bytes) noexcept {
    GroupResidualTransferPlan tp{};
    tp.src_dev = last_dev;
    tp.dst_dev = mtp_dev;
    tp.n_rows = std::max(0, n_rows);
    tp.copy_bytes = (size_t) tp.n_rows * row_bytes;
    tp.assumes_peer_access = false;
    tp.s3_stream_copies = 1;
    tp.s3_stream_events = 1;
    if (mtp_dev != last_dev) {
        tp.kind = GroupResidualTransferKind::AsyncPinnedHostBounce;
        tp.d2h_copies = 1;
        tp.h2d_copies = 1;
    } else {
        tp.kind = GroupResidualTransferKind::SameDeviceSingleD2D;
        tp.d2h_copies = 0;
        tp.h2d_copies = 0;
    }
    return tp;
}

/// Contiguous pinned/device control bundle for `MtpDrafter::chain_wide_launch`, collapsing
/// 5 separate H2D cudaMemcpyAsync calls into a single H2D DMA upload and carrying `wf_src_row`
/// for 1-launch `gather_rows` from per-group `group_mtp_R[gi]`.
struct alignas(16) MtpWideLaunchBundle {
    static constexpr int kMaxSlots = 8;
    static constexpr int kMaxFrontT = 16;
    strata::kernels::BatchStepMeta front_meta{};
    strata::kernels::BatchStepMeta step_meta{};
    strata::kernels::SlotQsaPtrs qsa_table[kMaxSlots]{};
    strata::kernels::CoupledQuadDesc coupled_desc{};
    strata::kernels::MtpWideSelectCtrl sel_ctrl{};
    int32_t wf_src_row[kMaxFrontT]{};
};

struct MtpWidePackSlotView {
    strata::kernels::QsaAttnPools attn_pools{};
    strata::kernels::KvStreamMap map{};
    strata::kernels::KvHostPools host{};
    int64_t max_cells = 0;
    int32_t kv_mode = 0;
    int32_t* m_out = nullptr;
    float* m_prob = nullptr;
    const strata::kernels::SamplerParams* m_cparams = nullptr;
    const int32_t* m_chist = nullptr;
    strata::kernels::SamplerParams* dp = nullptr;
    int32_t* ring = nullptr;
    void* scratch = nullptr;
    float* out_max_prob = nullptr;
    int32_t* qrows = nullptr;
};

/// Returns true iff the `n_slots` slices `[src_row_off[s], src_row_off[s] + lT[s])`
/// form a single contiguous span `[out_base_row, out_base_row + out_total_rows)` in `group_R`.
inline bool wide_rows_contiguous(const int* src_row_off, const int* lT, int n_slots,
                                 int& out_base_row, int& out_total_rows) noexcept {
    out_base_row = 0;
    out_total_rows = 0;
    if (!src_row_off || !lT || n_slots <= 0) return false;
    out_base_row = src_row_off[0];
    int expected = out_base_row;
    for (int s = 0; s < n_slots; ++s) {
        if (lT[s] < 0) return false;
        if (src_row_off[s] != expected) return false;
        expected += lT[s];
    }
    out_total_rows = expected - out_base_row;
    return out_total_rows > 0;
}

/// Populates `MtpWideLaunchBundle` bit-identically to the unpacked 5-buffer staging path,
/// plus `wf_src_row[0..T_front_cap)` for single-kernel gather from `group_mtp_R[gi]`.
inline void pack_wide_launch_bundle(MtpWideLaunchBundle& out,
                                    int n_slots, int T_total, int T_front_cap,
                                    const int* off, const int* lT,
                                    const MtpWidePackSlotView* slots,
                                    bool coupled_active,
                                    const int* src_row_off = nullptr) noexcept {
    std::memset(static_cast<void*>(&out), 0, sizeof(out));
    const int ns = std::max(0, std::min(n_slots, MtpWideLaunchBundle::kMaxSlots));
    const int cap = std::max(0, std::min(T_front_cap, MtpWideLaunchBundle::kMaxFrontT));
    const int tot = std::max(0, std::min(T_total, cap));

    out.front_meta.active_S = tot;
    out.front_meta.cap_S = cap;
    for (int s = 0; s < ns; ++s) {
        const int base = off ? off[s] : 0;
        const int cnt = lT ? lT[s] : 0;
        for (int t = 0; t < cnt && (base + t) < cap; ++t) {
            out.front_meta.row_slot[base + t] = s;
            out.wf_src_row[base + t] = src_row_off ? (src_row_off[s] + t) : (base + t);
        }
    }
    for (int t = tot; t < cap; ++t) {
        out.front_meta.row_slot[t] = 0;
        out.wf_src_row[t] = 0;
    }

    out.step_meta.active_S = ns;
    out.step_meta.cap_S = ns;
    for (int s = 0; s < ns; ++s) out.step_meta.row_slot[s] = s;

    if (slots != nullptr) {
        for (int s = 0; s < ns; ++s) {
            const MtpWidePackSlotView& sv = slots[s];
            out.qsa_table[s].attn_pools = sv.attn_pools;
            out.qsa_table[s].map = sv.map;
            out.qsa_table[s].host = sv.host;
            out.qsa_table[s].max_cells = sv.max_cells;
            out.qsa_table[s].kv_mode = sv.kv_mode;
            out.sel_ctrl.m_out[s] = sv.m_out;
            out.sel_ctrl.m_prob[s] = sv.m_prob;
            if (coupled_active) {
                out.coupled_desc.m_cparams[s] = sv.m_cparams;
                out.coupled_desc.m_chist[s] = sv.m_chist;
                out.coupled_desc.dp[s] = sv.dp;
                out.coupled_desc.ring[s] = sv.ring;
                out.coupled_desc.scratch[s] = sv.scratch;
                out.coupled_desc.out_max_prob[s] = sv.out_max_prob;
                out.coupled_desc.qrows[s] = sv.qrows;
            }
        }
    }
}

}  // namespace strata::core

#endif  // STRATA_Q4_OPT
