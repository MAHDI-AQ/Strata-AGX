// src/agx/program/generate_mtp_dist_agx.cpp - Strata-AGX Lane C Group-Distributed 2-Pool MTP sidecar (B-10).
//
// Plans group-coherent 2-pool MTP placement:
//   - Even batch groups (g % 2 == 0) stay on home_dev (last_dev / CUDA3)
//   - Odd  batch groups (g % 2 == 1) run on peer_dev (first_dev / CUDA0)
// Enforces >= 1,200 MiB peer post-load VRAM headroom and falls back gracefully to home_dev-only.
#include "strata/agx/dispatch_conv_mtp.hpp"

namespace strata::agx::lane_c {

MtpDistPlacement generate_plan_group_distributed_mtp(const MtpDistGroupConfig& cfg) noexcept {
    static constexpr uint64_t kMinPeerHeadroomBytes = 1200ULL << 20;

    MtpDistPlacement out{};
    out.home_dev = cfg.home_dev;
    out.peer_dev = cfg.peer_dev;
    out.group_size = (cfg.batch_groups > 0 && cfg.batch_size > 0)
        ? ((cfg.batch_size + cfg.batch_groups - 1) / cfg.batch_groups)
        : 1;

    if (!flags().group_distributed_mtp) {
        out.fallback_reason = "STRATA_GROUP_DISTRIBUTED_MTP disabled";
        return out;
    }
    if (cfg.num_stages < 2 || cfg.home_dev == cfg.peer_dev) {
        out.fallback_reason = "requires >= 2 distinct GPU stages";
        return out;
    }
    if (cfg.batch_groups < 2 || cfg.batch_size < 2) {
        out.fallback_reason = "requires >= 2 batch groups";
        return out;
    }
    if (!cfg.draft_vocab_ok) {
        out.fallback_reason = "requires draft_vocab (full head disabled)";
        return out;
    }
    if (!cfg.peer_has_qsa) {
        out.fallback_reason = "peer stage owns no QSA layer state";
        return out;
    }
    if (cfg.peer_free_est_bytes < kMinPeerHeadroomBytes) {
        out.fallback_reason = "peer post-load VRAM headroom below 1200 MiB";
        return out;
    }

    out.active = true;
    out.fallback_reason = nullptr;
    return out;
}

}  // namespace strata::agx::lane_c
