#pragma once
// include/strata/agx/mtp_group_dist.hpp - Group-coherent multi-pool (2/3/4-Pool) distributed MTP
// planning, per-pair STRATA_P2P_HOP_MASK routing, async pinned host-bounce transfer planning,
// packed WideLaunchBundle, and piped_spec_cascade glue.
//
// Accounts for distributed per-GPU BF16 PLE VRAM (`1.0-1.5 GiB/GPU`), `ple_raw_dev`, and exact
// per-pool `blk.40` + `draft_vocab` + `slot_mtp` allocations with a strict >= 600 MiB post-alloc
// free VRAM floor so multi-pool MTP gracefully degrades (4 -> 3 -> 2 -> 1) without starving any GPU.
// Adapted for Strata-AGX sidecar extensions.

#include "strata/agx/badmit_piggyback_warm.hpp"
#include "strata/agx/burst_edit_agx.hpp"
#include "strata/agx/canonical_graph_collapse.hpp"
#include "strata/agx/entropy_draft_budget.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/iso_token_tree.hpp"
#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/agx/piped_spec_cascade.hpp"
#include "strata/agx/ple_vram_cache.hpp"
#include "strata/core/device.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/kernels/verify_kernels.hpp"

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_MTP_GROUP_DIST_HAS_CUDA 1
#else
#define STRATA_AGX_MTP_GROUP_DIST_HAS_CUDA 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr int kGroupDistMtpMaxPools = 4;
inline constexpr uint64_t kGroupDistMtpMinHeadroomMib = 1200ull;
inline constexpr uint64_t kGroupDistMtpMinHeadroomBytes = kGroupDistMtpMinHeadroomMib << 20;
/// Strict per-GPU post-allocation free VRAM floor after `blk.40` + `draft_vocab` + `slot_mtp`
/// + unallocated PLE/expert/stage reserves (fail-closed 4 -> 3 -> 2 -> 1 degradation).
inline constexpr uint64_t kGroupDistMtpPostAllocFloorMib = 600ull;
inline constexpr uint64_t kGroupDistMtpPostAllocFloorBytes = kGroupDistMtpPostAllocFloorMib << 20;

/// Parse an opt-in boolean env flag (`default=0` when unset/empty; accepts `1|true|on|>0`).
inline bool parse_mtp_optin_bool_agx(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    if ((v[0] == '0' && v[1] == '\0') ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return false;
    }
    if ((v[0] == '1' && v[1] == '\0') ||
        std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) {
        return true;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v && *end == '\0' && parsed > 0);
}

/// Opt-in PP2 all-Stage-0 single-pool multi-group MTP placement (`STRATA_PP2_MTP_ALL_STAGE0=1`,
/// default=0): routes all batch groups onto Stage 0 sharing read-only `blk.40 + dhead_` while
/// assigning distinct per-group leaders and per-group bounce streams so groups never serialize.
inline bool pp2_mtp_all_stage0_enabled_agx() noexcept {
    return parse_mtp_optin_bool_agx(std::getenv("STRATA_PP2_MTP_ALL_STAGE0"));
}

/// Opt-in non-blocking `cudaStreamQuery` flush kick after recording async host-bounce events
/// (`STRATA_MTP_BOUNCE_KICK=1`, default=0). Strictly isolated from `STRATA_PP2_MTP_ALL_STAGE0`.
inline bool mtp_bounce_kick_enabled_agx() noexcept {
    return parse_mtp_optin_bool_agx(std::getenv("STRATA_MTP_BOUNCE_KICK"));
}

/// Parse an env string for `STRATA_GROUP_DIST_MTP` or `STRATA_GROUP_DIST_MTP_POOLS`.
/// Returns: -1 if unset/empty; 0 if explicitly disabled; 2..kGroupDistMtpMaxPools if enabled.
inline int parse_group_dist_mtp_value_agx(const char* v, bool boolean_means_two) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    if ((v[0] == '0' && v[1] == '\0') ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return 0;
    }
    if (std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) {
        return boolean_means_two ? 2 : 0;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return 0;
    if (parsed <= 0) return 0;
    if (parsed == 1) return boolean_means_two ? 2 : 0;
    return static_cast<int>((std::min<long>)(parsed, static_cast<long>(kGroupDistMtpMaxPools)));
}

/// Resolve the opt-in pool target (0 = disabled/1-pool, 2..4 = multi-pool target) from
/// `STRATA_GROUP_DIST_MTP` / `STRATA_GROUP_DISTRIBUTED_MTP` and `STRATA_GROUP_DIST_MTP_POOLS`.
/// Strictly opt-in (`default=0` when unset). Explicit `STRATA_GROUP_DIST_MTP=0` always wins.
inline int group_dist_mtp_requested_pools_agx() noexcept {
    const int main_v = parse_group_dist_mtp_value_agx(std::getenv("STRATA_GROUP_DIST_MTP"), true);
    if (main_v == 0) return 0;
    const int alias_v = (main_v < 0)
                            ? parse_group_dist_mtp_value_agx(std::getenv("STRATA_GROUP_DISTRIBUTED_MTP"), true)
                            : main_v;
    if (alias_v == 0) return 0;
    const int pools_v = parse_group_dist_mtp_value_agx(std::getenv("STRATA_GROUP_DIST_MTP_POOLS"), false);
    if (pools_v == 0) return 0;
    if (pools_v >= 2) return pools_v;
    if (alias_v >= 2) return alias_v;
    return env().group_dist_mtp ? 2 : 0;
}

inline uint64_t estimate_peer_post_load_free_bytes(uint64_t free_now_bytes,
                                                   uint64_t unalloc_experts_bytes,
                                                   uint64_t unalloc_ple_vram_bytes,
                                                   uint64_t unalloc_ple_raw_dev_bytes,
                                                   uint64_t unalloc_stage_overhead_bytes) noexcept {
    uint64_t rem = free_now_bytes;
    auto sub_sat = [&](uint64_t v) noexcept { rem = (rem > v) ? (rem - v) : 0ull; };
    sub_sat(unalloc_experts_bytes);
    sub_sat(unalloc_ple_vram_bytes);
    sub_sat(unalloc_ple_raw_dev_bytes);
    sub_sat(unalloc_stage_overhead_bytes);
    return rem;
}

/// Saturating post-allocation free VRAM estimate on a candidate peer GPU AFTER reserving both
/// later-stage allocations (experts, PLE VRAM, `ple_raw_dev`, stage overhead) AND the peer pool's
/// own MTP footprint (`blk.40` weights/workspace + local `draft_vocab` head/logits + `slot_mtp` KV).
inline uint64_t estimate_pool_post_mtp_free_bytes(uint64_t free_now_bytes,
                                                  uint64_t unalloc_experts_bytes,
                                                  uint64_t unalloc_ple_vram_bytes,
                                                  uint64_t unalloc_ple_raw_dev_bytes,
                                                  uint64_t unalloc_stage_overhead_bytes,
                                                  uint64_t mtp_blk40_bytes,
                                                  uint64_t mtp_draft_vocab_bytes,
                                                  uint64_t mtp_slots_bytes) noexcept {
    uint64_t rem = estimate_peer_post_load_free_bytes(
        free_now_bytes, unalloc_experts_bytes, unalloc_ple_vram_bytes,
        unalloc_ple_raw_dev_bytes, unalloc_stage_overhead_bytes);
    auto sub_sat = [&](uint64_t v) noexcept { rem = (rem > v) ? (rem - v) : 0ull; };
    sub_sat(mtp_blk40_bytes);
    sub_sat(mtp_draft_vocab_bytes);
    sub_sat(mtp_slots_bytes);
    return rem;
}

/// Legacy 2-pool input descriptor (preserved for full backward compatibility).
struct GroupDistMtpInputs {
    bool flag_enabled = false;               ///< STRATA_GROUP_DIST_MTP=1
    bool explicit_distributed_mode = false;  ///< legacy explicit distributed mode
    int num_stages = 1;
    int batch_size = 0;
    int batch_groups = 1;
    int home_stage = 0;
    int peer_stage = 0;
    int home_dev = 0;
    int peer_dev = 0;
    bool draft_vocab_ok = false;
    bool peer_has_qsa = false;
    uint64_t peer_free_est_bytes = 0;
    uint64_t min_headroom_bytes = kGroupDistMtpMinHeadroomBytes;
};

/// One candidate peer GPU stage evaluated by `plan_group_distributed_mtp_multi`.
struct GroupDistMtpPeerCandidate {
    int stage = -1;
    int dev = -1;
    bool has_qsa = false;
    uint64_t free_now_bytes = 0;
    uint64_t unalloc_experts_bytes = 0;
    uint64_t unalloc_ple_vram_bytes = 0;
    uint64_t unalloc_ple_raw_dev_bytes = 0;
    uint64_t unalloc_stage_overhead_bytes = 0;
    uint64_t mtp_blk40_bytes = 0;            ///< peer leader blk.40 weights + wide workspace + leader slot
    uint64_t mtp_draft_vocab_bytes = 0;      ///< peer leader local draft_vocab head + logits
    uint64_t mtp_extra_slot_bytes = 0;       ///< per additional slot on this pool beyond pool leader
    uint64_t mtp_slots_override_bytes = 0;   ///< optional flat override for total extra slot_mtp bytes
};

/// Multi-pool (up to 4-Pool) planner inputs with strict per-GPU >= 600 MiB post-alloc floor.
struct GroupDistMtpMultiInputs {
    int requested_pools = 0;                 ///< 0 = disabled, 2..4 = requested pools
    bool all_stage0_single_pool = false;     ///< STRATA_PP2_MTP_ALL_STAGE0=1 (route all PP2 groups onto Stage 0)
    bool explicit_distributed_mode = false;
    int num_stages = 1;
    int batch_size = 0;
    int batch_groups = 1;
    int home_stage = 0;
    int home_dev = 0;
    bool draft_vocab_ok = false;
    uint64_t min_post_alloc_free_bytes = kGroupDistMtpPostAllocFloorBytes;
    uint32_t protected_dev_mask = 0u;        ///< Bitmask of CUDA devices excluded from peer MTP pools (e.g. 1u << 1)
    int n_peers = 0;
    GroupDistMtpPeerCandidate peers[kGroupDistMtpMaxPools]{};
};

/// Group-coherent multi-pool (1..4 Pool) MTP placement plan:
///   - 2-Pool (`n_pools == 2`): `G0, G2 -> pool 0 (home_dev)`, `G1, G3 -> pool 1 (peer_dev)`
///   - 3-Pool (`n_pools == 3`): `g % 3 -> pool_devs[g % 3]`
///   - 4-Pool (`n_pools == 4`): `G0 -> CUDA3`, `G1 -> CUDA0`, `G2 -> CUDA1`, `G3 -> CUDA2`
/// Every slot in group `g` is pinned to the SAME GPU so packed wide drafting stays intact.
struct GroupDistMtpPlan {
    static constexpr int kMaxPools = kGroupDistMtpMaxPools;

    bool active = false;
    bool degraded = false;
    int n_pools = 1;
    int requested_pools = 0;
    int num_stages = 1;
    int home_stage = 0;
    int peer_stage = 0;
    int home_dev = 0;
    int peer_dev = 0;
    int n_groups = 1;
    int group_size = 1;
    uint64_t peer_free_est_bytes = 0;
    uint32_t rejected_peer_mask = 0;         ///< bit `i` set if candidate `peers[i]` failed headroom/QSA guard
    static constexpr int kMaxGroups = 8;
    int pool_stages[kMaxPools]{};
    int pool_devs[kMaxPools]{};
    int pool_leader_slots[kMaxPools]{-1, -1, -1, -1};
    int group_leader_slots[kMaxGroups]{-1, -1, -1, -1, -1, -1, -1, -1};
    uint64_t pool_free_est_bytes[kMaxPools]{};
    strata::core::MtpDrafter* pool_leaders[kMaxPools]{};
    strata::core::MtpDrafter* group_leaders[kMaxGroups]{};
    const strata::core::WeightTable* pool_wt[kMaxPools]{};
    const char* fallback_reason = nullptr;

    static int map_group_to_pool(int g, int np, int ng) noexcept {
        if (np <= 1) return 0;
        const int g_safe = (g >= 0) ? g : 0;
        // 3-pool / 4-group PP4 ring (G0->G1->G2->G3->G0): map G3->P1 instead of P0 (home/Stage-3)
        // so P0 carries 1 group (zero wrap collision) and P1's G1 & G3 are 2 full ticks apart.
        if (np == 3 && ng == 4 && g_safe == 3) return 1;
        return g_safe % np;
    }
    static int count_groups_for_pool(int pool_idx, int np, int ng) noexcept {
        if (pool_idx < 0 || ng <= 0) return 0;
        const int eff_np = (np > 1) ? np : 1;
        if (pool_idx >= eff_np) return 0;
        int cnt = 0;
        for (int g = 0; g < ng; ++g) {
            if (map_group_to_pool(g, eff_np, ng) == pool_idx) ++cnt;
        }
        return cnt;
    }

    int group_of_slot(int slot_idx) const noexcept {
        if (slot_idx < 0 || group_size <= 0) return 0;
        return slot_idx / group_size;
    }
    int pool_for_group(int g) const noexcept {
        if (!active || n_pools <= 1) return 0;
        return map_group_to_pool(g, n_pools, n_groups);
    }
    int stage_for_group(int g) const noexcept {
        if (!active || n_pools <= 0) return home_stage;
        return pool_stages[pool_for_group(g)];
    }
    int device_for_group(int g) const noexcept {
        if (!active || n_pools <= 0) return home_dev;
        return pool_devs[pool_for_group(g)];
    }
    int pool_for_slot(int slot_idx) const noexcept { return pool_for_group(group_of_slot(slot_idx)); }
    int stage_for_slot(int slot_idx) const noexcept { return stage_for_group(group_of_slot(slot_idx)); }
    int device_for_slot(int slot_idx) const noexcept { return device_for_group(group_of_slot(slot_idx)); }
    bool group_uses_peer(int g) const noexcept { return active && device_for_group(g) != home_dev; }
    bool group_needs_host_bounce(int g, int last_dev) const noexcept { return device_for_group(g) != last_dev; }

    int groups_for_pool(int pool_idx) const noexcept {
        const int np = (active && n_pools > 1) ? n_pools : 1;
        return count_groups_for_pool(pool_idx, np, n_groups);
    }
    int slots_for_pool(int pool_idx) const noexcept { return groups_for_pool(pool_idx) * group_size; }

    int pool_index_for_stage(int stage_idx) const noexcept {
        if (!active || n_pools <= 0) return (stage_idx == home_stage) ? 0 : -1;
        for (int p = 0; p < n_pools; ++p) {
            if (pool_stages[p] == stage_idx) return p;
        }
        return -1;
    }
    int pool_index_for_device(int dev) const noexcept {
        if (!active || n_pools <= 0) return (dev == home_dev) ? 0 : -1;
        for (int p = 0; p < n_pools; ++p) {
            if (pool_devs[p] == dev) return p;
        }
        return -1;
    }
    strata::core::MtpDrafter* leader_for_pool(int pool_idx,
                                              strata::core::MtpDrafter* home_fallback,
                                              strata::core::MtpDrafter* peer1_fallback) const noexcept {
        if (pool_idx >= 0 && pool_idx < kMaxPools && pool_leaders[pool_idx] != nullptr) {
            return pool_leaders[pool_idx];
        }
        if (pool_idx == 1 && peer1_fallback != nullptr) return peer1_fallback;
        return home_fallback;
    }

    int remote_device(int last_dev) const noexcept {
        if (!active) return -1;
        const int np = (n_pools > 0 && n_pools <= kMaxPools) ? n_pools : 1;
        for (int p = 0; p < np; ++p) {
            if (pool_devs[p] != last_dev) return pool_devs[p];
        }
        return -1;
    }
    int remote_device_count(int last_dev) const noexcept {
        if (!active) return 0;
        int cnt = 0;
        const int np = (n_pools > 0 && n_pools <= kMaxPools) ? n_pools : 1;
        for (int p = 0; p < np; ++p) {
            if (pool_devs[p] != last_dev) ++cnt;
        }
        return cnt;
    }
};

/// Multi-pool (up to 4-Pool) planner with fixed-point per-GPU >= 600 MiB VRAM degradation (`4 -> 3 -> 2 -> 1`).
/// When a peer GPU is dropped for insufficient headroom, remaining peers inherit more groups/slots;
/// the fixed-point loop re-evaluates their post-alloc free VRAM at their updated slot count so no
/// remaining GPU can ever be pushed below `min_post_alloc_free_bytes`.
inline GroupDistMtpPlan plan_group_distributed_mtp_multi(const GroupDistMtpMultiInputs& in) noexcept {
    GroupDistMtpPlan p{};
    p.n_pools = 1;
    p.requested_pools = in.requested_pools;
    p.num_stages = (std::max)(1, in.num_stages);
    p.home_stage = in.home_stage;
    p.peer_stage = in.home_stage;
    p.home_dev = in.home_dev;
    p.peer_dev = in.home_dev;
    p.pool_stages[0] = in.home_stage;
    p.pool_devs[0] = in.home_dev;
    if (in.batch_groups > 0 && in.batch_size >= in.batch_groups && (in.batch_size % in.batch_groups) == 0) {
        p.n_groups = in.batch_groups;
        p.group_size = in.batch_size / in.batch_groups;
    } else {
        p.n_groups = 1;
        p.group_size = (std::max)(1, in.batch_size);
    }

    if (in.all_stage0_single_pool) {
        if (in.explicit_distributed_mode) { p.fallback_reason = "explicit distributed mode active"; return p; }
        if (in.num_stages != 2) {
            p.fallback_reason = "STRATA_PP2_MTP_ALL_STAGE0 requires 2-stage pipeline";
            return p;
        }
        if (p.n_groups < 2 || in.batch_size < in.batch_groups || (in.batch_size % in.batch_groups) != 0) {
            p.fallback_reason = "requires >= 2 evenly divided batch groups";
            return p;
        }
        if (!in.draft_vocab_ok) { p.fallback_reason = "draft_vocab.bin unavailable"; return p; }
        if (in.home_stage == 0) {
            if (in.home_dev >= 0 && in.home_dev < 32 &&
                (in.protected_dev_mask & (uint32_t(1u) << static_cast<uint32_t>(in.home_dev))) != 0u) {
                p.fallback_reason = "Stage 0 device excluded by protected_dev_mask";
                return p;
            }
            p.active = true;
            p.degraded = false;
            p.n_pools = 1;
            p.requested_pools = 1;
            p.pool_stages[0] = in.home_stage;
            p.pool_devs[0] = in.home_dev;
            p.peer_stage = in.home_stage;
            p.peer_dev = in.home_dev;
            p.fallback_reason = nullptr;
            return p;
        }
        const int n_cand = (std::min)(in.n_peers, GroupDistMtpPlan::kMaxPools);
        int stage0_ci = -1;
        for (int i = 0; i < n_cand; ++i) {
            const auto& c = in.peers[i];
            if (c.stage == 0 && c.dev >= 0 && c.dev != in.home_dev) {
                stage0_ci = i;
                break;
            }
        }
        if (stage0_ci < 0) {
            p.fallback_reason = "Stage 0 peer device unavailable";
            return p;
        }
        const auto& c = in.peers[stage0_ci];
        if (c.dev < 32 && (in.protected_dev_mask & (uint32_t(1u) << static_cast<uint32_t>(c.dev))) != 0u) {
            p.rejected_peer_mask |= (uint32_t(1u) << static_cast<uint32_t>(stage0_ci));
            p.fallback_reason = "Stage 0 device excluded by protected_dev_mask";
            return p;
        }
        if (!c.has_qsa) {
            p.rejected_peer_mask |= (uint32_t(1u) << static_cast<uint32_t>(stage0_ci));
            p.fallback_reason = "Stage 0 peer has no QSA layer";
            return p;
        }
        const int slots_on_p = p.n_groups * p.group_size;
        const uint64_t extra_slots_bytes =
            (c.mtp_slots_override_bytes > 0)
                ? c.mtp_slots_override_bytes
                : (slots_on_p > 1 ? static_cast<uint64_t>(slots_on_p - 1) * c.mtp_extra_slot_bytes : 0ull);
        const uint64_t post_free = estimate_pool_post_mtp_free_bytes(
            c.free_now_bytes,
            c.unalloc_experts_bytes,
            c.unalloc_ple_vram_bytes,
            c.unalloc_ple_raw_dev_bytes,
            c.unalloc_stage_overhead_bytes,
            c.mtp_blk40_bytes,
            c.mtp_draft_vocab_bytes,
            extra_slots_bytes);
        if (post_free < in.min_post_alloc_free_bytes) {
            p.rejected_peer_mask |= (uint32_t(1u) << static_cast<uint32_t>(stage0_ci));
            p.degraded = true;
            p.fallback_reason = "Stage 0 free VRAM below post-alloc headroom floor";
            return p;
        }
        p.active = true;
        p.degraded = false;
        p.n_pools = 1;
        p.requested_pools = 1;
        p.pool_stages[0] = c.stage;
        p.pool_devs[0] = c.dev;
        p.pool_free_est_bytes[0] = post_free;
        p.peer_stage = c.stage;
        p.peer_dev = c.dev;
        p.peer_free_est_bytes = post_free;
        p.fallback_reason = nullptr;
        return p;
    }

    if (in.requested_pools < 2) { p.fallback_reason = "STRATA_GROUP_DIST_MTP disabled"; return p; }
    if (in.explicit_distributed_mode) { p.fallback_reason = "explicit distributed mode active"; return p; }
    if (in.num_stages < 2 || in.n_peers <= 0) {
        p.fallback_reason = "fewer than 2 distinct pipeline devices";
        return p;
    }
    if (p.n_groups < 2 || in.batch_size < in.batch_groups || (in.batch_size % in.batch_groups) != 0) {
        p.fallback_reason = "requires >= 2 evenly divided batch groups";
        return p;
    }
    if (!in.draft_vocab_ok) { p.fallback_reason = "draft_vocab.bin unavailable"; return p; }

    const int n_cand = (std::min)(in.n_peers, GroupDistMtpPlan::kMaxPools);
    const int target_pools = (std::min)(
        GroupDistMtpPlan::kMaxPools,
        (std::min)(in.requested_pools, (std::min)(in.num_stages, p.n_groups)));
    if (target_pools < 2) {
        p.fallback_reason = "fewer than 2 usable pools";
        return p;
    }

    // Track statically eligible distinct peer candidates (distinct stage & device from home and each other).
    bool eligible[GroupDistMtpPlan::kMaxPools]{};
    int valid_distinct = 0;
    for (int i = 0; i < n_cand; ++i) {
        const auto& c = in.peers[i];
        if (c.stage < 0 || c.dev < 0 || c.dev == in.home_dev || c.stage == in.home_stage) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (!eligible[j]) continue;
            if (in.peers[j].dev == c.dev || in.peers[j].stage == c.stage) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (c.dev < 32 && (in.protected_dev_mask & (uint32_t(1u) << static_cast<uint32_t>(c.dev))) != 0u) {
            p.rejected_peer_mask |= (uint32_t(1u) << static_cast<uint32_t>(i));
            continue;
        }
        if (!c.has_qsa) {
            p.rejected_peer_mask |= (uint32_t(1u) << static_cast<uint32_t>(i));
            continue;
        }
        eligible[i] = true;
        ++valid_distinct;
    }
    if (valid_distinct == 0) {
        p.fallback_reason = "no eligible peer stage with QSA layer";
        return p;
    }

    // Fixed-point admission loop (converges in <= kMaxPools passes).
    int picked[GroupDistMtpPlan::kMaxPools]{};
    uint64_t picked_free[GroupDistMtpPlan::kMaxPools]{};
    int n_picked = 0;
    for (int iter = 0; iter <= GroupDistMtpPlan::kMaxPools; ++iter) {
        n_picked = 0;
        for (int i = 0; i < n_cand && (1 + n_picked) < target_pools; ++i) {
            if (eligible[i]) {
                picked[n_picked++] = i;
            }
        }
        if (n_picked == 0) break;

        const int cur_pools = 1 + n_picked;
        bool any_rejected = false;
        for (int k = 0; k < n_picked; ++k) {
            const int ci = picked[k];
            const int pool_idx = 1 + k;
            const auto& c = in.peers[ci];
            const int groups_on_p = GroupDistMtpPlan::count_groups_for_pool(pool_idx, cur_pools, p.n_groups);
            const int slots_on_p = groups_on_p * p.group_size;
            const uint64_t extra_slots_bytes =
                (c.mtp_slots_override_bytes > 0)
                    ? c.mtp_slots_override_bytes
                    : (slots_on_p > 1 ? static_cast<uint64_t>(slots_on_p - 1) * c.mtp_extra_slot_bytes : 0ull);
            const uint64_t post_free = estimate_pool_post_mtp_free_bytes(
                c.free_now_bytes,
                c.unalloc_experts_bytes,
                c.unalloc_ple_vram_bytes,
                c.unalloc_ple_raw_dev_bytes,
                c.unalloc_stage_overhead_bytes,
                c.mtp_blk40_bytes,
                c.mtp_draft_vocab_bytes,
                extra_slots_bytes);
            picked_free[k] = post_free;
            if (groups_on_p <= 0 || post_free < in.min_post_alloc_free_bytes) {
                eligible[ci] = false;
                p.rejected_peer_mask |= (uint32_t(1u) << static_cast<uint32_t>(ci));
                any_rejected = true;
            }
        }
        if (!any_rejected) break;
    }

    if (n_picked <= 0) {
        p.degraded = true;
        p.fallback_reason = "peer free VRAM below post-alloc headroom floor";
        return p;
    }

    p.active = true;
    p.n_pools = 1 + n_picked;
    p.degraded = (p.n_pools < target_pools);
    p.fallback_reason = nullptr;
    for (int k = 0; k < n_picked; ++k) {
        const auto& c = in.peers[picked[k]];
        p.pool_stages[1 + k] = c.stage;
        p.pool_devs[1 + k] = c.dev;
        p.pool_free_est_bytes[1 + k] = picked_free[k];
    }
    p.peer_stage = p.pool_stages[1];
    p.peer_dev = p.pool_devs[1];
    p.peer_free_est_bytes = p.pool_free_est_bytes[1];
    return p;
}

/// Legacy 2-pool planner entry point (preserves exact behavior for existing callers & unit tests).
inline GroupDistMtpPlan plan_group_distributed_mtp(const GroupDistMtpInputs& in) noexcept {
    GroupDistMtpPlan p{};
    p.n_pools = 1;
    p.requested_pools = in.flag_enabled ? 2 : 0;
    p.num_stages = (std::max)(1, in.num_stages);
    p.home_stage = in.home_stage;
    p.peer_stage = in.peer_stage;
    p.home_dev = in.home_dev;
    p.peer_dev = in.peer_dev;
    p.pool_stages[0] = in.home_stage;
    p.pool_devs[0] = in.home_dev;
    p.peer_free_est_bytes = in.peer_free_est_bytes;
    if (in.batch_groups > 0 && in.batch_size >= in.batch_groups && (in.batch_size % in.batch_groups) == 0) {
        p.n_groups = in.batch_groups;
        p.group_size = in.batch_size / in.batch_groups;
    } else {
        p.n_groups = 1;
        p.group_size = (std::max)(1, in.batch_size);
    }
    if (!in.flag_enabled) { p.fallback_reason = "STRATA_GROUP_DIST_MTP disabled"; return p; }
    if (in.explicit_distributed_mode) { p.fallback_reason = "explicit distributed mode active"; return p; }
    if (in.num_stages < 2 || in.home_dev == in.peer_dev || in.home_stage == in.peer_stage) {
        p.fallback_reason = "fewer than 2 distinct pipeline devices";
        return p;
    }
    if (p.n_groups < 2 || in.batch_size < in.batch_groups || (in.batch_size % in.batch_groups) != 0) {
        p.fallback_reason = "requires >= 2 evenly divided batch groups";
        return p;
    }
    if (!in.draft_vocab_ok) { p.fallback_reason = "draft_vocab.bin unavailable"; return p; }
    if (!in.peer_has_qsa) { p.fallback_reason = "peer stage has no QSA layer"; return p; }
    if (in.peer_free_est_bytes < in.min_headroom_bytes) {
        p.fallback_reason = "peer free VRAM below headroom floor";
        return p;
    }
    p.active = true;
    p.n_pools = 2;
    p.pool_stages[1] = in.peer_stage;
    p.pool_devs[1] = in.peer_dev;
    p.pool_free_est_bytes[1] = in.peer_free_est_bytes;
    p.fallback_reason = nullptr;
    return p;
}

/// Transfer strategy for copying one group's final residuals from `last_dev` (Stage N-1)
/// to that group's MTP drafter device. Cross-device hops default to async pinned host-bounce
/// (safe on non-P2P / X570 topologies) and use `DirectPeerD2D` ONLY when the pair's required
/// bits in `STRATA_P2P_HOP_MASK` opt in AND bidirectional BAR1-P2P passes safety probing.
enum class GroupResidualTransferKind : uint8_t {
    SameDeviceSingleD2D = 0,
    AsyncPinnedHostBounce = 1,
    DirectPeerD2D = 2,
};

struct GroupResidualTransferPlan {
    GroupResidualTransferKind kind = GroupResidualTransferKind::SameDeviceSingleD2D;
    int src_dev = 0;
    int dst_dev = 0;
    int n_rows = 0;
    size_t copy_bytes = 0;
    bool assumes_peer_access = false;
    int s3_stream_copies = 1;
    int s3_stream_events = 1;
    int d2h_copies = 0;
    int h2d_copies = 0;
};

/// Required `STRATA_P2P_HOP_MASK` bitmask for a direct BAR1-P2P residual transfer between
/// `last_stage` (Stage N-1) and `dst_stage` across an `num_stages` pipeline:
///   - Same stage (`dst_stage == last_stage`): 0 (no P2P needed; SameDeviceSingleD2D).
///   - Wrap hop (`stage 0 <-> stage N-1` for `num_stages >= 3`): bit 3 (`0x8`, `kP2pHopGroupMtp`).
///   - Adjacent or interior path `[lo, hi)` (e.g., `3 -> 2` needs bit 2 `0x4`; `3 -> 1` needs bits 1&2 `0x6`):
///     every intermediate hop bit in `[lo, hi)` must be set (so CPU-only mask `0x3` never enables
///     chipset-isolated `CUDA3 <-> CUDA2` or `CUDA3 <-> CUDA1` -> zero Xid 31).
inline uint32_t group_mtp_required_p2p_mask(int num_stages, int last_stage, int dst_stage) noexcept {
    if (num_stages < 2 || last_stage < 0 || dst_stage < 0 ||
        last_stage >= num_stages || dst_stage >= num_stages ||
        last_stage == dst_stage) {
        return 0u;
    }
    const int lo = (std::min)(last_stage, dst_stage);
    const int hi = (std::max)(last_stage, dst_stage);
    if (num_stages >= 3 && lo == 0 && hi == num_stages - 1) {
        return uint32_t(1u) << 3u;
    }
    uint32_t req = 0u;
    for (int h = lo; h < hi && h < 31; ++h) {
        req |= (uint32_t(1u) << static_cast<uint32_t>(h));
    }
    return req;
}

/// Pure host-testable per-pair `STRATA_P2P_HOP_MASK` policy check for GroupMtp transfers.
/// Unset mask (`mask_set == false`), `mask == 0`, or `peer_no_p2p == true` ALWAYS returns false
/// (fail-closed AsyncPinnedHostBounce).
inline bool group_mtp_p2p_pair_allowed_by_mask(int num_stages, int last_stage, int dst_stage,
                                               bool mask_set, uint32_t mask,
                                               bool peer_no_p2p = false) noexcept {
    if (peer_no_p2p || !mask_set || mask == 0u) return false;
    if (num_stages < 2 || last_stage < 0 || dst_stage < 0 ||
        last_stage >= num_stages || dst_stage >= num_stages ||
        last_stage == dst_stage) {
        return false;
    }
    const int lo = (std::min)(last_stage, dst_stage);
    const int hi = (std::max)(last_stage, dst_stage);
    if (num_stages == 2 && lo == 0 && hi == 1) {
        return (mask & ((uint32_t(1u) << 0u) | (uint32_t(1u) << 3u))) != 0u;
    }
    const uint32_t req = group_mtp_required_p2p_mask(num_stages, last_stage, dst_stage);
    return req != 0u && ((mask & req) == req);
}

inline GroupResidualTransferPlan plan_group_residual_transfer(int last_dev, int mtp_dev,
                                                              int n_rows, size_t row_bytes,
                                                              bool allow_direct_p2p = false) noexcept {
    GroupResidualTransferPlan tp{};
    tp.src_dev = last_dev;
    tp.dst_dev = mtp_dev;
    tp.n_rows = (std::max)(0, n_rows);
    tp.copy_bytes = static_cast<size_t>(tp.n_rows) * row_bytes;
    tp.assumes_peer_access = false;
    tp.s3_stream_copies = 1;
    tp.s3_stream_events = 1;
    if (mtp_dev != last_dev) {
        if (allow_direct_p2p) {
            tp.kind = GroupResidualTransferKind::DirectPeerD2D;
            tp.assumes_peer_access = true;
            tp.d2h_copies = 0;
            tp.h2d_copies = 0;
        } else {
            tp.kind = GroupResidualTransferKind::AsyncPinnedHostBounce;
            tp.d2h_copies = 1;
            tp.h2d_copies = 1;
        }
    } else {
        tp.kind = GroupResidualTransferKind::SameDeviceSingleD2D;
        tp.d2h_copies = 0;
        tp.h2d_copies = 0;
    }
    return tp;
}

/// Exact CUDA device that owns `ev_copied[g]` (so create/record/destroy ALWAYS match devices,
/// preventing cross-GPU event-handle mismatches and Xid teardown hazards):
///   - `SameDeviceSingleD2D` & `DirectPeerD2D`: recorded on `s3` (`last_dev`).
///   - `AsyncPinnedHostBounce`: recorded on `h2d_stream[p]` (`grp_dev`).
inline int group_mtp_ev_copied_device(int last_dev, int grp_dev,
                                      GroupResidualTransferKind kind) noexcept {
    return (kind == GroupResidualTransferKind::AsyncPinnedHostBounce) ? grp_dev : last_dev;
}

/// Pure host-testable CUDA resource ownership map consumed verbatim by `GroupMtpStageState::init`.
struct GroupMtpResourceOwnership {
    static constexpr int kMaxPools = GroupDistMtpPlan::kMaxPools;
    static constexpr int kMaxGroups = GroupDistMtpPlan::kMaxGroups;
    int n_pools = 1;
    int n_groups = 1;
    int num_stages = 1;
    int last_dev = 0;
    int last_stage = 0;
    int pool_dev[kMaxPools]{};
    int pool_stage[kMaxPools]{};
    bool pool_policy_allows_p2p[kMaxPools]{};
    bool pool_use_p2p[kMaxPools]{};
    bool pool_needs_d2h_stream[kMaxPools]{};  ///< created on `last_dev` (allocated per bounce group)
    bool pool_needs_h2d_stream[kMaxPools]{};  ///< created on `pool_dev[p]` (allocated per bounce group)
    GroupResidualTransferKind pool_transfer_kind[kMaxPools]{};
    bool group_needs_d2h_stream[kMaxGroups]{};  ///< independent per-group `d2h_stream[gi]` on `last_dev`
    bool group_needs_h2d_stream[kMaxGroups]{};  ///< independent per-group `h2d_stream[gi]` on `grp_dev[gi]`
    int group_bounce_stream_slot[kMaxGroups]{-1, -1, -1, -1, -1, -1, -1, -1};  ///< distinct per-group stream index (`gi`) or `-1`
};

inline GroupMtpResourceOwnership plan_group_mtp_resources(
    const GroupDistMtpPlan& plan, int last_dev, int default_mtp_dev,
    bool mask_set, uint32_t mask, bool peer_no_p2p,
    const bool* p2p_hw_ok_per_pool = nullptr) noexcept {
    GroupMtpResourceOwnership res{};
    res.last_dev = last_dev;
    res.num_stages = (std::max)(1, plan.num_stages);
    res.last_stage = res.num_stages - 1;
    res.n_groups = (std::max)(1, (std::min)(plan.n_groups, GroupMtpResourceOwnership::kMaxGroups));
    const int base_dev = (default_mtp_dev >= 0) ? default_mtp_dev : last_dev;

    if (plan.active && plan.n_pools >= 1) {
        res.n_pools = (std::min)(plan.n_pools, GroupMtpResourceOwnership::kMaxPools);
        for (int p = 0; p < res.n_pools; ++p) {
            res.pool_dev[p] = plan.pool_devs[p];
            res.pool_stage[p] = plan.pool_stages[p];
            if (plan.pool_devs[p] == last_dev) {
                res.last_stage = plan.pool_stages[p];
            }
        }
    } else {
        res.n_pools = 1;
        res.pool_dev[0] = base_dev;
        if (base_dev == last_dev) {
            res.pool_stage[0] = res.last_stage;
        } else {
            res.pool_stage[0] = 0;  // Single-pool `--mtp-first` on stage 0
            if (res.num_stages < 2) {
                res.num_stages = 2;
                res.last_stage = 1;
            }
        }
    }

    for (int p = 0; p < res.n_pools; ++p) {
        if (res.pool_dev[p] == last_dev) {
            res.pool_policy_allows_p2p[p] = false;
            res.pool_use_p2p[p] = false;
            res.pool_transfer_kind[p] = GroupResidualTransferKind::SameDeviceSingleD2D;
            res.pool_needs_d2h_stream[p] = false;
            res.pool_needs_h2d_stream[p] = false;
        } else {
            const bool policy_ok = group_mtp_p2p_pair_allowed_by_mask(
                res.num_stages, res.last_stage, res.pool_stage[p], mask_set, mask, peer_no_p2p);
            const bool hw_ok = (p2p_hw_ok_per_pool == nullptr) ? true : p2p_hw_ok_per_pool[p];
            res.pool_policy_allows_p2p[p] = policy_ok;
            res.pool_use_p2p[p] = policy_ok && hw_ok;
            res.pool_transfer_kind[p] = res.pool_use_p2p[p]
                                            ? GroupResidualTransferKind::DirectPeerD2D
                                            : GroupResidualTransferKind::AsyncPinnedHostBounce;
            res.pool_needs_d2h_stream[p] = !res.pool_use_p2p[p];
            res.pool_needs_h2d_stream[p] = !res.pool_use_p2p[p];
        }
    }
    for (int gi = 0; gi < res.n_groups; ++gi) {
        const int gp = (plan.active && plan.n_pools >= 1) ? plan.pool_for_group(gi) : 0;
        const bool need_d2h = (gp >= 0 && gp < res.n_pools) ? res.pool_needs_d2h_stream[gp] : false;
        const bool need_h2d = (gp >= 0 && gp < res.n_pools) ? res.pool_needs_h2d_stream[gp] : false;
        res.group_needs_d2h_stream[gi] = need_d2h;
        res.group_needs_h2d_stream[gi] = need_h2d;
        res.group_bounce_stream_slot[gi] = (need_d2h || need_h2d) ? gi : -1;
    }
    return res;
}

/// Fail-closed cross-GPU draft head materialization guard:
/// When a peer pool leader (`is_pool_leader == true`) binds on `dev_b != head_dev`, `bind()` MUST
/// materialize a local `dhead_` subset on `dev_b` (strictly increasing `vram_bytes()`). Otherwise
/// `record_rest` would dereference remote `head_->weights()` across a non-P2P link (Xid 31).
inline bool mtp_validate_peer_bind_head_vram_agx(int dev_b, int head_dev, bool is_pool_leader,
                                                 uint64_t vram_before_bind, uint64_t vram_after_bind,
                                                 std::string& err) {
    if (is_pool_leader && head_dev >= 0 && head_dev != dev_b && vram_after_bind <= vram_before_bind) {
        err = "multi-pool MTP peer drafter on CUDA" + std::to_string(dev_b) +
              " did not materialize a local draft head subset (main head on CUDA" +
              std::to_string(head_dev) + "); check --mtp-draft-vocab and STRATA_MTP_FULL_HEAD";
        return false;
    }
    return true;
}

/// Per-slot descriptor inside a packed `MtpWideLaunchBundle` group draft job.
struct MtpWideSlotJob {
    int slot_idx = -1;
    int row_offset = 0;               ///< starting row offset inside `grp_R[gi]`
    int n_rows = 1;                   ///< verified window rows for this slot
    int keep = 1;                     ///< accepted rows (1..4 for draft_slots)
    int target_drafts = 0;            ///< optional per-slot entropy-gated draft cap (0 = bundle.n_drafts)
    int64_t pos0 = 0;                 ///< cell index of row 0
    int32_t tokens[32]{};             ///< verified next tokens `[0..keep-1]`
    strata::core::MtpDrafter* drafter = nullptr;
};

/// Contiguous control bundle packing all slots of a pipelined group into ONE wide MTP launch
/// (replacing K sequential per-slot D2D copies + K sequential `chain_launch` calls with 1
/// contiguous group residual copy + 1 batched `draft_slots` pass per pool).
struct alignas(16) MtpWideLaunchBundle {
    static constexpr int kMaxSlots = 16;
    static constexpr int kMaxFrontT = 32;

    int group_idx = 0;
    int pool_idx = 0;                  ///< 0..n_pools-1 (e.g. 0=CUDA3, 1=CUDA0, 2=CUDA1, 3=CUDA2)
    int n_slots = 0;
    int total_rows = 0;
    int n_drafts = 1;
    int32_t row_slot[kMaxFrontT]{};
    int32_t wf_src_row[kMaxFrontT]{};
    MtpWideSlotJob slots[kMaxSlots]{};
};

/// Returns true iff `n_slots` slices `[src_row_off[s], src_row_off[s] + lT[s])` form one contiguous
/// span `[out_base_row, out_base_row + out_total_rows)` inside `group_R`.
inline bool wide_rows_contiguous(const int* src_row_off, const int* lT, int n_slots,
                                 int& out_base_row, int& out_total_rows) noexcept {
    out_base_row = 0;
    out_total_rows = 0;
    if (src_row_off == nullptr || lT == nullptr || n_slots <= 0) return false;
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

/// Pack a group's active draft slots into one `MtpWideLaunchBundle`.
inline void pack_wide_launch_bundle(MtpWideLaunchBundle& out, int group_idx, int pool_idx,
                                    const MtpWideSlotJob* jobs, int n_jobs, int n_drafts) noexcept {
    std::memset(static_cast<void*>(&out), 0, sizeof(out));
    out.group_idx = group_idx;
    out.pool_idx = pool_idx;
    const int ns = (std::max)(0, (std::min)(n_jobs, MtpWideLaunchBundle::kMaxSlots));
    out.n_slots = ns;
    out.n_drafts = (std::max)(1, (std::min)(n_drafts, 5));
    int cursor = 0;
    for (int s = 0; s < ns; ++s) {
        out.slots[s] = jobs[s];
        const int cnt = (std::max)(0, jobs[s].n_rows);
        for (int t = 0; t < cnt && cursor < MtpWideLaunchBundle::kMaxFrontT; ++t, ++cursor) {
            out.row_slot[cursor] = s;
            out.wf_src_row[cursor] = jobs[s].row_offset + t;
        }
    }
    out.total_rows = cursor;
}

/// Per-serve-loop runtime state for Multi-Pool (up to 4-Pool) Group-Distributed MTP + Packed WideLaunchBundle.
/// Implemented in `src/agx/core/mtp_agx.cpp` (CUDA-free header; RAII Anti-Xid teardown).
class GroupMtpStageState {
public:
    GroupMtpStageState();
    ~GroupMtpStageState();
    GroupMtpStageState(const GroupMtpStageState&) = delete;
    GroupMtpStageState& operator=(const GroupMtpStageState&) = delete;

    /// Resolve the first cross-device MTP target (`remote_dev != last_dev`, or `-1` if all groups live on `last_dev`).
    /// Handles standard (`home_dev == last_dev`), `--mtp-first` (`home_dev != last_dev`), and 2/3/4-pool plans.
    static int resolve_remote_dev(const GroupDistMtpPlan& plan, int last_dev, int default_mtp_dev = -1) noexcept {
        if (plan.active) {
            return plan.remote_device(last_dev);
        }
        const int base_dev = (default_mtp_dev >= 0) ? default_mtp_dev : last_dev;
        return (base_dev != last_dev) ? base_dev : -1;
    }

    bool init(int n_groups, int max_group_rows, int n_slots, int last_dev,
              const GroupDistMtpPlan& plan, size_t row_bytes, bool want_wide, std::string& err,
              int default_mtp_dev = -1, const GreenPartitionPoolAgx* green_pool = nullptr);
    void destroy() noexcept;
    bool active() const noexcept;
    bool wide_enabled() const noexcept;

    /// Wait until any in-flight wide draft job, async KV-only catch-up, OR fallback `chain_launch`
    /// reading `grp_R[gi]` has completed on GPU.
    void wait_group_idle(int gi) noexcept;
    /// Wait ONLY until any background PoolWorker CPU thread for `gi` has recorded its completion event
    /// (0 ns on async-direct path; ZERO `cudaEventSynchronize` — GPU ordering handled via `cudaStreamWaitEvent`).
    void wait_group_worker_idle(int gi) noexcept;
    /// Copy one slot's verifier QSA selected cell IDs `[0..min(cap,2051))` onto `grp_dev[gi]` via `last_stream`
    /// (same-dev D2D or BAR1-P2P; returns nullptr on host-bounce / disabled -> dense fallback).
    const int32_t* copy_group_qsa_sel_slot(int gi, int slot_in_group, const int32_t* src_row_on_last,
                                           int cap, void* last_stream) noexcept;
    /// Wait until all in-flight wide draft jobs, async KV-only catch-ups, and fallback chains
    /// across all groups assigned to `pool_idx` have completed on GPU (serializes cross-group reuse
    /// of a pool's isolated slot leader `slot_mtp[pool_leader_slot]` against per-slot prefill/chain).
    void wait_pool_idle(int pool_idx) noexcept;
    /// Wait until all in-flight wide draft jobs, async KV-only catch-ups, and fallback chains have completed.
    void wait_all_idle() noexcept;
    /// Record an async KV-only `prefill(sync=false)` event on `slot_stream` for group `gi`, slot `slot_idx`
    /// (using a pre-allocated reusable per-slot cudaEvent_t — zero hot-path event create/destroy overhead)
    /// so `wait_group_idle(gi)` / `wait_all_idle()` synchronize it before `grp_R[gi]` reuse, wide launch, or settle.
    void record_kv_skip_event(int gi, int slot_idx, int dev, void* slot_stream) noexcept;
    /// Record a fallback Step-3 `chain_launch` completion event on `slot_stream` reading `grp_R[gi]`
    /// so `wait_group_idle(gi)` synchronizes it (even if `slot_idx` ended and is absent from next round's `blks`).
    void record_fallback_chain_event(int gi, int slot_idx, int dev, void* slot_stream) noexcept;
    /// Drain slot indices that launched a fallback `chain_launch` against `grp_R[gi]` so callers can poll them.
    std::vector<int> take_fallback_chain_poll_slots(int gi);

    /// Copy `n_rows` contiguous final residuals from `src_on_last` (on `last_dev`) into `grp_R[gi]`
    /// (on `dst_dev`) via SameDeviceSingleD2D, DirectPeerD2D (per-pair STRATA_P2P_HOP_MASK), or
    /// per-pool AsyncPinnedHostBounce (`d2h_stream[p]` -> pinned -> `h2d_stream[p]`).
    bool copy_group_residuals(int gi, int dst_dev, const float* src_on_last, int n_rows,
                              void* last_stream, std::string& err);
    /// Cross-pool per-slot residual copy for dynamic PGroup pulls (`STRATA_DYNAMIC_PGROUP=1`):
    /// copies `n_rows` from `src_on_last` (on `last_dev`) directly into `dst_on_slot_dev` (on `dst_dev`)
    /// via same-device D2D, BAR1-P2P `cudaMemcpyPeerAsync`, or 0-VRAM host bounce, recording `out_event`.
    bool copy_slot_residual_async(int slot_idx, int dst_dev, float* dst_on_slot_dev,
                                  const float* src_on_last, int n_rows,
                                  void* last_stream, void* out_event, std::string& err);
    const float* group_R(int gi) const noexcept;
    void* group_event(int gi) const noexcept;
    void* group_wide_event(int gi) const noexcept;
    size_t row_stride_floats() const noexcept;

    /// Synchronous cross-device residual bounce for `draft_first` and `BADMIT` `on_multi_chunk`.
    /// Returns `src_on_last` directly with zero copy when `dst_dev == last_dev`.
    const float* stage_rows_for_device(int dst_dev, int last_dev, const float* src_on_last,
                                       int n_rows, std::string& err);

    /// True if `dst_dev` can run persistent async BAR1-P2P (or same-device D2D) `BADMIT` MTP
    /// catchup staging through `GroupMtpStageState` (non-static 3-pool ring, zero per-BADMIT alloc).
    bool badmit_async_pool_ready(int dst_dev, int last_dev) const noexcept;

    /// Stage `bytes` of `src_on_last` (from `last_dev`, optionally ordered after `r_ready_stream`)
    /// into a persistent 2-slot event-fenced ring on `dst_dev` (same-dev D2D or BAR1-P2P), ordering
    /// `mtp_stream` after `copy_done` and waiting strictly for `copy_done` so `Prefill`'s `m.R`
    /// can be reused immediately while `sm->prefill(..., sync=false)` runs asynchronously across
    /// all 3+ pools. Returns `nullptr` if async staging is unavailable (caller falls back to sync).
    const float* badmit_async_stage_rows(int dst_dev, int last_dev, const float* src_on_last,
                                         size_t bytes, void* mtp_stream, int& out_pool,
                                         int& out_slot, int n_slots = 2,
                                         void* r_ready_stream = nullptr) noexcept;

    /// Record `mtp_done[pool][slot]` on `mtp_stream` immediately after `sm->prefill(..., sync=false)`.
    void badmit_async_mark_launched(int pool, int slot, void* mtp_stream) noexcept;

    /// Drain any pending `badmit_async` ring events across all pools (call before teardown or OOM).
    void badmit_async_drain_all() noexcept;

    /// Submit one packed `MtpWideLaunchBundle` to the owning pool's async background worker thread (`0..n_pools-1`).
    /// Returns true if accepted asynchronously; returns false (without setting error) if preconditions
    /// (e.g. `can_draft_slots`) are not met so caller falls back cleanly to `chain_launch`.
    bool submit_wide_group(int gi, int pool_idx, strata::core::MtpDrafter* pool_leader,
                           const MtpWideSlotJob* jobs, int n_jobs, int n_drafts, std::string& err);

    /// Opt-in multi-pool captured CU_GRAPH_COND_TYPE_IF SAM->WideLaunchBundle (`STRATA_MTP_FULL_CHAIN_GRAPH=1`):
    /// Works on Home Pool 0 AND Peer Pools 1/2 with ZERO host sync on `sam_done_ev[gi]`.
    bool full_chain_cond_active() const noexcept;
    bool submit_full_chain_cond_group(int gi, int pool_idx, strata::core::MtpDrafter* pool_leader,
                                      const MtpWideSlotJob* jobs, int n_jobs, int n_drafts,
                                      std::string& err);

    bool slot_has_own_wide_job(int b) const noexcept;
    bool slot_has_wide_job(int b) const noexcept;
    /// Poll a wide-dispatched slot: returns 1 when finished (populating `out_draft`, `out_prob`,
    /// `out_n_drafts` under `min_p`), 0 when still drafting (`!wait`), or -1 on error.
    int poll_wide_slot(int b, bool wait, int32_t* out_draft, float* out_prob, int& out_n_drafts,
                       int max_drafts, float min_p, std::string& err);
    /// Anchor-keyed pre-`min_p` raw draft count for Pad-to-Draft promotion under `STRATA_GRAPH_KEY_COLLAPSE=2`.
    /// Returns the number of valid real MTP drafts copied into `sl.draft`/`sl.dprob` iff `anchor_pos`
    /// matches the stamped poll position; returns 0 on SAM hit, fallback, or stale position.
    void stamp_slot_raw_anchor(int b, int64_t anchor_pos) noexcept;
    void clear_slot_raw_drafts(int b) noexcept;
    int slot_last_raw_drafts(int b, int64_t anchor_pos) const noexcept;

    // ---- Opt-in GPU-Resident Rolling N-Gram Hash-Trie (`STRATA_GPU_SAM_TRIE=1` / `STRATA_SHARED_SWARM_SAM=1`, default=0) ----
    bool gpu_sam_active() const noexcept;
    bool gpu_sam_arctic_shared_active() const noexcept;
    bool gpu_sam_shared_swarm_active() const noexcept;
    bool gpu_sam_direct_handoff_active() const noexcept;
    int  gpu_sam_device() const noexcept;
    void gpu_sam_set_adapter_epoch(uint32_t epoch) noexcept;
    uint32_t gpu_sam_adapter_epoch() const noexcept;
    void gpu_sam_set_slot_tenant_key(int slot_id, uint32_t tenant_key) noexcept;
    void gpu_sam_set_slot_tenant_id(int slot_id, const char* tenant_id, size_t len) noexcept;
    uint32_t gpu_sam_slot_tenant_key(int slot_id) const noexcept;
    bool gpu_sam_reset_slot(int slot_id, void* stream = nullptr) noexcept;
    bool gpu_sam_reset_shared(uint32_t adapter_epoch, void* stream = nullptr) noexcept;
    bool gpu_sam_ingest_prompt(int slot_id, const int32_t* toks, size_t n_toks,
                               void* stream = nullptr) noexcept;
    bool gpu_sam_ingest_prompt_i64(int slot_id, const int64_t* toks, size_t n_toks,
                                   void* stream = nullptr) noexcept;
    bool gpu_sam_ingest_and_lookup_group(const int* slot_ids,
                                         const int32_t* const* accepted_toks,
                                         const int* n_accepted,
                                         const int* k_draft,
                                         int n_slots,
                                         GpuSamLookupResult* out_results,
                                         bool& out_all_matched,
                                         int min_lcs_confident = kGpuSamDefaultMinLcs,
                                         int min_drafts_confident = kGpuSamDefaultMinDrafts,
                                         void* stream = nullptr) noexcept;

    /// Non-blocking async GPU SAM ingest + lookup for group `gi` using zero-D2H mapped pinned outputs.
    bool gpu_sam_launch_group_async(int gi,
                                    const int* slot_ids,
                                    const int32_t* const* accepted_toks,
                                    const int* n_accepted,
                                    const int* k_draft,
                                    int n_slots,
                                    int min_lcs_confident = kGpuSamDefaultMinLcs,
                                    int min_drafts_confident = kGpuSamDefaultMinDrafts,
                                    void* stream = nullptr) noexcept;

    /// Harvest async GPU SAM results for group `gi` (`wait=false` uses `cudaEventQuery` -> 0 stall).
    /// Returns 1 if ready, 0 if still running (`!wait`), -1 if no job or error.
    int gpu_sam_try_harvest_group(int gi, bool wait,
                                  GpuSamLookupResult* out_results,
                                  bool& out_all_matched) noexcept;

    /// Live zero-host-sync CUDA 12.4+ CU_GRAPH_COND_TYPE_IF SAM->blk.40 handoff for same-device slot.
    /// Returns true if launched asynchronously (poll via `poll_cond_sam_slot`); false falls back cleanly.
    bool gpu_sam_try_launch_cond_handoff(int gi,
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
                                         std::string& err) noexcept;

    /// Poll a `gpu_sam_try_launch_cond_handoff` slot (`wait=false` non-blocking):
    /// Returns 2 if slot has no cond-handoff job, 0 if still running, -1 on error,
    /// 1 if completed (sets `out_sam_hit=true` + fills `out_sam_res` when SAM skipped blk.40,
    /// or `out_sam_hit=false` + fills `out_draft`/`out_prob`/`out_n_drafts` when blk.40 body ran).
    int poll_cond_sam_slot(int b, bool wait, bool& out_sam_hit, GpuSamLookupResult& out_sam_res,
                           int32_t* out_draft, float* out_prob, int& out_n_drafts,
                           int max_drafts, float min_p, std::string& err) noexcept;

    // ---- Calibrated MoE EMA Depth & Grace Stall Helpers ----
    void observe_verdict_ema(int gi, int total_drafted, int total_accepted,
                             double step_ms = 0.0, int total_produced_toks = 0) noexcept;
    void observe_verdict_ema_mle(int gi, int total_mle_trials, int total_accepted,
                                 int p2_trials, int p2_accepted,
                                 double step_ms = 0.0, int total_produced_toks = 0) noexcept;
    strata::program::piped_spec::AdaptiveDepthEmaState* ema_state_for_group(int gi) noexcept;
    bool check_grace_stall_elapsed(int gi, double threshold_ms) noexcept;
    void clear_grace_stall(int gi) noexcept;

    // ---- Per-Slot 15/16 Ratio-of-Sums Calibration & Knapsack Bucket Hysteresis (`0 B` VRAM) ----
    void observe_slot_spec_verdict(int b, uint64_t req_gen, bool is_sam,
                                   int trials, int accepted) noexcept;
    float slot_alpha_mtp(int b, uint64_t req_gen, bool& out_calibrated) const noexcept;
    float slot_alpha_sam(int b, uint64_t req_gen) const noexcept;
    bool slot_sam_gated(int b, uint64_t req_gen, bool advance_retry) noexcept;
    int group_knapsack_target_s(int gi) const noexcept;
    void record_group_knapsack_target_s(int gi, int target_s) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Compute legacy 2-pool `GroupDistMtpPlan` from live peer free VRAM and log status once at startup.
GroupDistMtpPlan mtp_dist_plan_compute_agx(int num_stages, int batch_size, int batch_groups,
                                           int home_stage, int peer_stage, int home_dev, int peer_dev,
                                           bool draft_vocab_ok, bool peer_has_qsa,
                                           uint64_t unalloc_experts_bytes,
                                           uint64_t unalloc_ple_vram_bytes,
                                           uint64_t unalloc_ple_raw_dev_bytes);

/// Compute generalized multi-pool (1/2/3/4-Pool) `GroupDistMtpPlan` from live per-GPU `cudaMemGetInfo`
/// across all candidate peer stages, enforcing >= 600 MiB post-alloc headroom and logging pool assignment.
GroupDistMtpPlan mtp_dist_plan_compute_multi_agx(int requested_pools, int num_stages,
                                                 int batch_size, int batch_groups,
                                                 int home_stage, int home_dev,
                                                 bool draft_vocab_ok,
                                                 const GroupDistMtpPeerCandidate* peer_specs,
                                                 int n_peers,
                                                 bool all_stage0_single_pool = false);

/// Cross-device safe MTP KV copy from solo `src` to slot `dst` during `copy_to_slot`.
bool mtp_copy_kv_xdev_agx(strata::core::MtpDrafter& src, strata::core::MtpDrafter& dst,
                          const strata::core::ModelGeometry& g, int64_t upto, std::string& err);

/// `piped_spec_cascade` sizing & flag helpers (zero overhead when flags are unset).
inline bool piped_adaptive_active_agx() noexcept { return env().piped_mtp_adaptive; }
inline bool piped_suffix_active_agx() noexcept { return env().piped_suffix; }
inline bool mtp_chain_wide_active_agx() noexcept { return env().mtp_chain_wide; }

inline int piped_adaptive_group_rows_agx(int stock_rows, int piped_win_lim) noexcept {
    if (!env().piped_mtp_adaptive && !env().piped_suffix && !env().gpu_sam_trie &&
        !shared_swarm_sam_enabled_agx() && !env().entropy_draft_budget && !env().indirect_knapsack) {
        return stock_rows;
    }
    int lim = (std::min)(piped_win_lim, strata::program::piped_spec::kMaxRaggedGroupRows);
    if (env().spec_row_budget > 0) {
        lim = (std::min)(lim, env().spec_row_budget);
    }
    return (std::max)(stock_rows, lim);
}

namespace detail {
inline std::atomic<int>& indirect_knapsack_max_d_cache_agx() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}
}  // namespace detail

/// Max async MTP draft chain depth per slot under `STRATA_INDIRECT_KNAPSACK=1`
/// (`STRATA_INDIRECT_KNAPSACK_MAX_D`, clamped [1, 3], default 2; read via `std::getenv`, 0 `env.hpp` bloat).
inline int indirect_knapsack_max_d_agx() noexcept {
    int v = detail::indirect_knapsack_max_d_cache_agx().load(std::memory_order_acquire);
    if (v < 0) {
        const char* s = std::getenv("STRATA_INDIRECT_KNAPSACK_MAX_D");
        int parsed_v = 2;
        if (s != nullptr && s[0] != '\0') {
            char* end = nullptr;
            const long parsed = std::strtol(s, &end, 10);
            if (end != s && *end == '\0') {
                parsed_v = static_cast<int>((std::max<long>)(1L, (std::min<long>)(3L, parsed)));
            }
        }
        detail::indirect_knapsack_max_d_cache_agx().store(parsed_v, std::memory_order_release);
        v = parsed_v;
    }
    return v;
}

inline void indirect_knapsack_max_d_reset_for_tests_agx() noexcept {
    detail::indirect_knapsack_max_d_cache_agx().store(-1, std::memory_order_release);
}

namespace detail {
inline std::atomic<int>& indirect_knapsack_cost_aware_cache_agx() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}
}  // namespace detail

/// Opt-in MoE-union-cost-aware calibrated knapsack (`STRATA_INDIRECT_KNAPSACK_COST_AWARE=1`,
/// default 0 -> legacy Pass-2 top-up; read via `std::getenv`, 0 `env.hpp` bloat).
inline bool indirect_knapsack_cost_aware_agx() noexcept {
    int v = detail::indirect_knapsack_cost_aware_cache_agx().load(std::memory_order_acquire);
    if (v < 0) {
        const char* s = std::getenv("STRATA_INDIRECT_KNAPSACK_COST_AWARE");
        const int parsed_v = (s != nullptr && s[0] != '\0' && s[0] != '0') ? 1 : 0;
        detail::indirect_knapsack_cost_aware_cache_agx().store(parsed_v, std::memory_order_release);
        v = parsed_v;
    }
    return v != 0;
}

inline void indirect_knapsack_cost_aware_reset_for_tests_agx() noexcept {
    detail::indirect_knapsack_cost_aware_cache_agx().store(-1, std::memory_order_release);
}

/// Opt-in multi-GPU wide lookup (`STRATA_PP_WIDE_LOOKUP=1`, default=0; 0 env.hpp edits).
inline bool pp_wide_lookup_enabled_agx() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* s = std::getenv("STRATA_PP_WIDE_LOOKUP");
        return s != nullptr && s[0] != '\0' && s[0] != '0';
    }();
    return on;
}

/// Stock pipelined MTP group row limit (mirrors `piped_mtp_win_lim_agx` without pulling `core_hooks.hpp`).
inline int stock_piped_win_lim_agx() noexcept {
    const int narrow_t = static_cast<int>(strata::kernels::kVerifyNarrowT);
    const int max_t = static_cast<int>(strata::kernels::kVerifyMaxT);
    if (!env().piped_mtp_wide || max_t <= narrow_t) return narrow_t;
    const int cap = (env().piped_mtp_wide_cap > 0) ? env().piped_mtp_wide_cap : max_t;
    const int bounded = (cap > narrow_t) ? cap : narrow_t;
    return (max_t < bounded) ? max_t : bounded;
}

/// Chunked KV-only catch-up through `MtpDrafter::prefill(..., sync=false)` in `<= sm->max_t()`
/// slices so accepted bursts wider than `kVerifyNarrowT` (e.g. T=16/32 Shadow-JSON jumps)
/// populate all `blk.40` KV cells without widening narrow MTP arenas or triggering reallocs.
inline bool mtp_prefill_chunked_agx(strata::core::MtpDrafter* sm,
                                    const float* src_r,
                                    size_t stride,
                                    const int32_t* tokens,
                                    int keep,
                                    int64_t pos0,
                                    std::string& err) {
    if (sm == nullptr || src_r == nullptr || tokens == nullptr || keep < 1) return false;
    const int step = (std::max)(1, sm->max_t());
    for (int done = 0; done < keep; done += step) {
        const int chunk = (std::min)(step, keep - done);
        if (!sm->prefill(src_r + static_cast<size_t>(done) * stride,
                         tokens + done,
                         chunk,
                         pos0 + done,
                         err,
                         /*sync=*/false)) {
            return false;
        }
    }
    return true;
}

inline int piped_adaptive_drafter_rows_agx(int stock_rows, int spec, int piped_win_lim) noexcept {
    static_assert(strata::program::piped_spec::kAdaptiveMaxMtpDrafts == 5,
                  "Invariant: kAdaptiveMaxMtpDrafts must remain 5");
    const int narrow_lim = static_cast<int>(strata::kernels::kVerifyNarrowT);
    const int stock_clamped = (std::min)(stock_rows, narrow_lim);
    const bool shared_sam_on = shared_swarm_sam_enabled_agx();
    if (!env().piped_mtp_adaptive && !env().piped_suffix && !env().gpu_sam_trie && !shared_sam_on &&
        !env().entropy_draft_budget && !env().jetspec_budget && !env().indirect_knapsack) {
        return stock_clamped;
    }
    int need = stock_clamped;
    if (env().piped_mtp_adaptive || env().entropy_draft_budget) {
        need = (std::max)(need, 1 + strata::program::piped_spec::kAdaptiveMaxMtpDrafts);
    } else if (env().indirect_knapsack) {
        // Keep solo C1 drafter rows >= 4 even when MAX_D=1 caps high-concurrency g_active>=2 packs.
        need = (std::max)(need, (std::max)(4, 1 + indirect_knapsack_max_d_agx()));
    }
    const int sam_max = (env().jetspec_budget || env().entropy_draft_budget || shared_sam_on)
                            ? strata::program::piped_spec::kAdaptiveMaxSamDraftsJetSpec
                            : strata::program::piped_spec::kAdaptiveMaxSamDrafts;
    if (env().piped_suffix || env().gpu_sam_trie || shared_sam_on ||
        env().jetspec_budget || env().entropy_draft_budget) {
        need = (std::max)(need, 1 + sam_max);
    }
    const int cap = (std::min)(narrow_lim, (std::min)(piped_win_lim, (std::max)(spec, 1 + sam_max)));
    return (std::max)(stock_clamped, (std::min)(need, cap));
}

inline int piped_slot_max_drafts_agx(int pm_drafts, int spec, int piped_win_lim) noexcept {
    if (!env().piped_mtp_adaptive && !env().entropy_draft_budget && !env().indirect_knapsack) return pm_drafts;
    const int cap = (std::max)(1, (std::min)(spec - 1, piped_win_lim - 1));
    return (std::min)(cap, (std::max)(pm_drafts, strata::program::piped_spec::kAdaptiveMaxMtpDrafts));
}

inline int mtp_solo_max_t_agx(int stock_mtp_t, bool piped_mtp, int batch, int batch_groups,
                              int pm_drafter_rows, int narrow_t) noexcept {
    if (!piped_mtp || (!env().mtp_chain_wide && !env().mtp_merged_catchup_draft)) return stock_mtp_t;
    const int gs = (batch_groups > 0 && batch >= batch_groups) ? (batch / batch_groups) : batch;
    const int want = (std::min)(narrow_t, (std::max)(gs, pm_drafter_rows));
    return (std::max)(stock_mtp_t, want);
}

/// Adaptive `room` ceiling for `pmtp_plan` in `generate.cpp` (`STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1` /
/// `STRATA_PIPED_SUFFIX=1` / `STRATA_GPU_SAM_TRIE=1` / `STRATA_SHARED_SWARM_SAM=1`): lifts
/// `pmtp_rows_per_slot - 1` up to `pm_drafter_rows - 1` so adaptive depth 1..5 and SAM hits 3..6
/// are never truncated at planning time.
inline int piped_plan_max_drafts_agx(int stock_room_lim, int drafter_room_lim) noexcept {
    if (!env().piped_mtp_adaptive && !env().piped_suffix && !env().gpu_sam_trie &&
        !shared_swarm_sam_enabled_agx() && !env().entropy_draft_budget && !env().indirect_knapsack) {
        return stock_room_lim;
    }
    return (std::max)(stock_room_lim, (std::max)(0, drafter_room_lim));
}

/// Ready-without-stall check in `pmtp_plan`: when `STRATA_GPU_SAM_TRIE=1`, `STRATA_SHARED_SWARM_SAM=1`,
/// or `STRATA_PIPED_SUFFIX=1` already populated a confident SAM hit for slot `sl` at `sl.p`, mark
/// `w_lk = true` and return true immediately even when `plk == false` or `dr == 0`.
template <typename BSlotT>
inline bool piped_plan_try_sam_ready_agx(BSlotT& sl, int room) noexcept {
    if ((!env().gpu_sam_trie && !shared_swarm_sam_enabled_agx() && !env().piped_suffix) || room <= 0) return false;
    namespace ps = strata::program::piped_spec;
    if (sl.lk_at != sl.p) return false;
    if (!ps::is_confident_piped_sam_hit(sl.lk_n, sl.lk_m, room,
                                        ps::kDefaultMinSamChainDrafts, ps::kDefaultMinSamLcs)) {
        return false;
    }
    sl.w_lk = true;
    sl.w_n = (std::min)(sl.lk_n, room);
    return true;
}

/// Grace-pick stall escape hatch in `generate.cpp` stage-0 group picker using
/// `piped_grace_stall_threshold_ms(n_act, eff_pm_drafts, adaptive_active)`:
///   - Solo `n_act <= 1` (`C1`) returns threshold 0.0 -> NEVER cancels/bypasses solo MTP chain.
///   - Multi-slot groups (`n_act >= 2`): non-blockingly polls ALL slots `0..GS-1` (so siblings past
///     the first lagging slot `t_lag` aren't dropped); if waiting `>= 0.5 * eff_pm_drafts` ms while
///     `>= 1` sibling is ready, cleanly drains `pm_drafting[b]` via `poll_fn(b, true)` BEFORE setting
///     `pick = gi` so `slot_mtp[b]->chain_live_` / `in_flight` NEVER leaks into the next verdict.
// =================================================================================================
// Dynamic PGroup Re-Partitioner (`STRATA_DYNAMIC_PGROUP=1`, default 0 -> 0 B VRAM, KL = 0.0)
// Pulls ready idle active slots into any free PGroup (`target_s = ceil(n_ready_idle / n_free_groups)`)
// sorted by descending `(ctx_len, draft_rows)`, saturating all PP4 GPUs at C=2..12 and eliminating
// straggler pipeline bubbles as high-concurrency batches drain.
// =================================================================================================

struct DynamicPGroupSlotCand {
    int     slot_id    = -1;
    int64_t ctx_len    = 0;      ///< sl.p (descending sort key #1)
    int     draft_rows = 1;      ///< estimated window rows 1+drafts (descending sort key #2)
    int     mtp_dev    = 0;      ///< slot_mtp[b]->device()
    bool    home_match = false;  ///< slot_id / GS == free_gi (zero-churn tie-break)
};

inline int plan_dynamic_pgroup_slots_agx(const DynamicPGroupSlotCand* cands, int n_cands,
                                         int n_free_groups, int GS, int grp_dev,
                                         bool prefer_same_dev, int* out_slots) noexcept {
    if (cands == nullptr || out_slots == nullptr || n_cands <= 0 || n_free_groups <= 0 || GS <= 0) {
        return 0;
    }
    const int max_per_grp = (std::min)(GS, kIndirectMaxRuns);
    int target_s = (n_cands + n_free_groups - 1) / n_free_groups;
    target_s = (std::max)(1, (std::min)(target_s, (std::min)(max_per_grp, n_cands)));

    int n_same = 0;
    for (int i = 0; i < n_cands; ++i) {
        if (cands[i].mtp_dev == grp_dev) ++n_same;
    }
    const bool lock_same_dev = prefer_same_dev && (n_same >= target_s);

    DynamicPGroupSlotCand sorted[kIndirectMaxSlots]{};
    const int lim = (std::min)(n_cands, kIndirectMaxSlots);
    for (int i = 0; i < lim; ++i) sorted[i] = cands[i];
    std::stable_sort(sorted, sorted + lim, [&](const DynamicPGroupSlotCand& a, const DynamicPGroupSlotCand& b) {
        if (lock_same_dev) {
            const bool a_same = (a.mtp_dev == grp_dev);
            const bool b_same = (b.mtp_dev == grp_dev);
            if (a_same != b_same) return a_same;
        }
        if (a.ctx_len != b.ctx_len) return a.ctx_len > b.ctx_len;
        if (a.draft_rows != b.draft_rows) return a.draft_rows > b.draft_rows;
        const bool a_same = (a.mtp_dev == grp_dev);
        const bool b_same = (b.mtp_dev == grp_dev);
        if (a_same != b_same) return a_same;
        if (a.home_match != b.home_match) return a.home_match;
        return a.slot_id < b.slot_id;
    });

    const int take = (std::min)(target_s, lim);
    for (int i = 0; i < take; ++i) out_slots[i] = sorted[i].slot_id;
    std::sort(out_slots, out_slots + take);
    return take;
}

template <typename PGroupVecT, typename BSlotVecT, typename PollFnT>
inline bool piped_grace_pick_group_agx(GroupMtpStageState& grp_mtp,
                                       const PGroupVecT& pg,
                                       BSlotVecT& bs,
                                       const std::vector<char>& pm_drafting,
                                       PollFnT&& poll_fn,
                                       int GS, int pm_drafts, int n_pg, int64_t rr,
                                       int& pick) {
    if (!grp_mtp.active()) return true;
    if (env().dynamic_pgroup) return true;  // Dynamic PGroup pulls ready slots across all groups without static gi*GS wait.
    if (pick >= 0) {
        grp_mtp.clear_grace_stall(pick);
        return true;
    }
    if (!env().piped_mtp_adaptive && !env().piped_suffix && !env().gpu_sam_trie) return true;
    namespace ps = strata::program::piped_spec;
    for (int j = 0; j < n_pg; ++j) {
        const int gi = static_cast<int>((rr + j) % static_cast<int64_t>(n_pg));
        if (pg[static_cast<size_t>(gi)].inflight) continue;
        int n_act = 0;
        int n_ready = 0;
        for (int t = 0; t < GS; ++t) {
            const int b = gi * GS + t;
            const auto& sl = bs[static_cast<size_t>(b)];
            if (!sl.active) continue;
            if (sl.rd_on) { n_act = 0; break; }
            ++n_act;
            if (static_cast<size_t>(b) < pm_drafting.size() && pm_drafting[static_cast<size_t>(b)] != 0) {
                const int pr = poll_fn(b, false);
                if (pr < 0) return false;
            }
            if (sl.draft_ready || (sl.lk_at == sl.p && sl.lk_n >= ps::kDefaultMinSamChainDrafts &&
                                   sl.lk_m >= ps::kDefaultMinSamLcs)) {
                ++n_ready;
            }
        }
        if (n_act <= 1 || n_ready <= 0) continue;
        const auto* ema = grp_mtp.ema_state_for_group(gi);
        const int eff_pm = (ema != nullptr && ema->current_pm_drafts > 0) ? ema->current_pm_drafts : pm_drafts;
        const double thresh_ms = ps::piped_grace_stall_threshold_ms(n_act, eff_pm, env().piped_mtp_adaptive);
        if (thresh_ms > 0.0 && grp_mtp.check_grace_stall_elapsed(gi, thresh_ms)) {
            grp_mtp.clear_grace_stall(gi);
            // Drain every still-drafting slot in group gi BEFORE launching onto Stage 0 so
            // `slot_mtp[b]->chain_live_` and `in_flight` are 100% cleared prior to next verdict.
            for (int t = 0; t < GS; ++t) {
                const int b = gi * GS + t;
                auto& sl = bs[static_cast<size_t>(b)];
                if (!sl.active || sl.rd_on) continue;
                if (static_cast<size_t>(b) < pm_drafting.size() && pm_drafting[static_cast<size_t>(b)] != 0) {
                    if (poll_fn(b, true) < 0) return false;
                }
                const bool sam_ok = (sl.lk_at == sl.p && sl.lk_n >= ps::kDefaultMinSamChainDrafts &&
                                     sl.lk_m >= ps::kDefaultMinSamLcs);
                if (!sl.draft_ready && !sam_ok) {
                    sl.w_lk = false;
                    sl.w_n = 0;
                }
            }
            pick = gi;
            return true;
        }
    }
    return true;
}

/// Ragged Piped-Suffix + Adaptive Depth stage-0 group packer (called from `generate.cpp` pump).
/// Packs `G.rows`, `G.tok`, `G.pos`, `G.S`, `G.active` when `STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1`
/// or `STRATA_PIPED_SUFFIX=1` (returning true); returns false when neither flag is active.
template <typename BSlotT, typename PGroupT, typename SfxVecT, typename SlotCapFn>
inline bool piped_pack_group_ragged_agx(PGroupT& G, int pick, int GS, int pmtp_group_cap, int pm_drafts,
                                        int max_mtp_drafts, int64_t max_context,
                                        std::vector<BSlotT>& bs, SfxVecT& slot_sfx,
                                        SlotCapFn slot_cap_fn, int drafter_row_cap = 0,
                                        GroupMtpStageState* grp_mtp = nullptr,
                                        const int* dyn_slots = nullptr, int n_dyn_slots = 0) {
    const bool is_dyn = (dyn_slots != nullptr && n_dyn_slots > 0);
    int slot_ids[strata::program::piped_spec::RaggedGroupPlan::kMaxGroupSlots]{};
    const int n_sl = is_dyn
        ? (std::min)(n_dyn_slots, strata::program::piped_spec::RaggedGroupPlan::kMaxGroupSlots)
        : (std::min)(GS, strata::program::piped_spec::RaggedGroupPlan::kMaxGroupSlots);
    for (int t = 0; t < n_sl; ++t) {
        slot_ids[t] = is_dyn ? dyn_slots[t] : (pick * GS + t);
    }
    const bool pb_warm = env().badmit_piggyback_warm;
    const bool canon_mode2 = (env().graph_collapse_mode >= 2);
    if (canon_mode2) {
        for (int t = 0; t < n_sl; ++t) {
            canonical_pad_clear_slot_agx(slot_ids[t]);
        }
    }
    const bool gpu_sam_on = env().gpu_sam_trie || shared_swarm_sam_enabled_agx();
    if (!is_dyn && !env().piped_mtp_adaptive && !env().piped_suffix && !gpu_sam_on &&
        env().spec_row_budget <= 0 && !env().entropy_draft_budget && !pb_warm && !canon_mode2 &&
        !env().token_tree_iso2 && !env().indirect_knapsack) {
        return false;
    }
    if (env().jetspec_budget) {
        static std::atomic<bool> s_logged_jetspec{false};
        if (!s_logged_jetspec.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] jetspec_budget: active\n");
        }
    }
    namespace ps = strata::program::piped_spec;
    int c_active = 0;
    int active_groups = 0;
    const int n_total_slots = static_cast<int>(bs.size());
    const int gs_safe = (std::max)(1, GS);
    const int n_groups = (n_total_slots + gs_safe - 1) / gs_safe;
    for (int g = 0; g < n_groups; ++g) {
        bool g_has_active = false;
        const int b0 = g * gs_safe;
        const int b1 = (std::min)(b0 + gs_safe, n_total_slots);
        for (int b = b0; b < b1; ++b) {
            if (bs[static_cast<size_t>(b)].active && !bs[static_cast<size_t>(b)].rd_on) {
                ++c_active;
                g_has_active = true;
            }
        }
        if (g_has_active) ++active_groups;
    }
    if (is_dyn && c_active > 0) {
        active_groups = (std::min)(n_groups, c_active);
    }
    int g_active = 0;
    int g_rd_active = 0;
    for (int t = 0; t < n_sl; ++t) {
        const auto& s = bs[static_cast<size_t>(slot_ids[t])];
        if (s.active && s.rd_on) {
            if (!pb_warm) return false;
            ++g_rd_active;
        } else if (s.active && !s.rd_on) {
            ++g_active;
        }
    }
    if (g_active <= 0 && g_rd_active <= 0) return false;
    // When no rd_on slots are present and only pb_warm is enabled, preserve stock fallback.
    if (!is_dyn && g_rd_active == 0 && !env().piped_mtp_adaptive && !env().piped_suffix &&
        !gpu_sam_on && !tool_shadow_enabled_agx() && env().spec_row_budget <= 0 &&
        !env().entropy_draft_budget && !canon_mode2 && !env().token_tree_iso2 && !env().indirect_knapsack) {
        return false;
    }

    // Reserve at least 1 row per active rd_on slot so decode priority never starves warm reads,
    // while giving all sibling decode slots priority-first packing (Sarathi-Serve invariant).
    const int stock_grp_lim = stock_piped_win_lim_agx();
    const int base_group_cap = (pp_wide_lookup_enabled_agx() && c_active >= 2)
                                   ? (std::min)(pmtp_group_cap, (std::max)(g_active, stock_grp_lim))
                                   : pmtp_group_cap;
    const int decode_group_cap = (std::max)(g_active, base_group_cap - g_rd_active);
    int eff_group_cap = (g_active > 0)
        ? ps::compute_knee_group_row_budget(env().spec_row_budget, active_groups, g_active, decode_group_cap)
        : 0;
    const bool wide_hc_unlock =
        (env().piped_mtp_adaptive_ema_mode >= 2) ||
        (env().spec_row_budget > 0 && eff_group_cap >= 18);
    if (g_active > 0 && env().spec_row_budget <= 0 && c_active > 8 && pm_drafts <= 1 &&
        !env().jetspec_budget && !(wide_hc_unlock && env().t32_dense_exact_on)) {
        eff_group_cap = (std::min)(eff_group_cap, 16);
    }
    const bool any_suffix_on = env().piped_suffix || gpu_sam_on || tool_shadow_enabled_agx();
    const int sam_max_drafts = (env().jetspec_budget || env().entropy_draft_budget || shared_swarm_sam_enabled_agx())
                                   ? ps::kAdaptiveMaxSamDraftsJetSpec
                                   : ps::kAdaptiveMaxSamDrafts;
    auto* ema_st = (grp_mtp != nullptr) ? grp_mtp->ema_state_for_group(pick) : nullptr;
    const auto sched = (g_active > 0)
        ? ps::compute_adaptive_piped_schedule_ema(
              c_active, g_active, (std::max)(1, active_groups), pm_drafts, max_mtp_drafts,
              sam_max_drafts, eff_group_cap, env().piped_mtp_adaptive, any_suffix_on, ema_st,
              mtp_chain_wide_active_agx(), env().t32_dense_exact_on, env().piped_mtp_adaptive_ema,
              wide_hc_unlock)
        : ps::AdaptivePipedSchedule{};
    int entropy_slot_drafts[ps::RaggedGroupPlan::kMaxGroupSlots]{};
    const bool use_entropy = (g_active > 0) && env().entropy_draft_budget && pick >= 0 && pick < kEntropyMaxGroups;
    int pack_slot_cap = sched.max_slot_rows;
    int eff_sam_k_pack = sched.sam_k_suf;
    // Solo c_active==1 wide Shadow-JSON ramp {8 -> 16 -> 32} inside kMaxRaggedGroupRows=32 (0 graph storms).
    // Multi-slot c_active>=2 stays strictly on GKC=2 {2,3,4,6} / indirect_knapsack.
    bool solo_wide_snap = false;
    if (c_active == 1 && g_active == 1 && g_rd_active == 0 && !is_dyn &&
        grp_mtp != nullptr && grp_mtp->active() &&
        (pp_wide_lookup_enabled_agx() || tool_shadow_enabled_agx())) {
        for (int t = 0; t < n_sl; ++t) {
            const int b = slot_ids[t];
            if (!bs[static_cast<size_t>(b)].active || bs[static_cast<size_t>(b)].rd_on) continue;
            if (static_cast<size_t>(b) < slot_sfx.size() && slot_sfx[static_cast<size_t>(b)].confident_wide()) {
                const int wt = slot_sfx[static_cast<size_t>(b)].wide_target_t();
                const int wcap = (std::min)(pmtp_group_cap, (std::min)(ps::kMaxRaggedGroupRows, wt));
                if (wcap > pack_slot_cap) {
                    eff_group_cap = (std::max)(eff_group_cap, wcap);
                    pack_slot_cap = wcap;
                    eff_sam_k_pack = (std::max)(eff_sam_k_pack, wcap - 1);
                    solo_wide_snap = true;
                }
            }
            break;
        }
    }
    const bool use_ind_knapsack = env().indirect_knapsack && g_active >= 2 && g_rd_active == 0 &&
                                  n_total_slots <= kIndirectMaxSlots && GS <= kIndirectMaxRuns;
    if (use_ind_knapsack) {
        pack_slot_cap = (std::max)(pack_slot_cap, (std::min)(1 + max_mtp_drafts, 1 + indirect_knapsack_max_d_agx()));
        if (any_suffix_on) pack_slot_cap = (std::max)(pack_slot_cap, 1 + sam_max_drafts);
    }
    // Under GKC=2 (`canon_mode2`) with multi-slot decode-only groups, clamp per-slot width to the
    // largest canonical ladder step `{2, 3, 4, 6}` that satisfies `g_active * w <= eff_group_cap`.
    // Prevents a single 4..6-row SAM hit from forcing `g_active * 6 > eff_group_cap` -> fail-closed
    // uncollapsed ragged graphs (which triggered ~140 mid-run captures / 1.72ms gap storm in R2).
    if (!use_ind_knapsack && canon_mode2 && g_active >= 2 && g_rd_active == 0 && eff_group_cap >= g_active * 2) {
        const int fair_w = eff_group_cap / g_active;
        const int canon_max_w = (fair_w >= 6) ? 6 : (fair_w >= 4 ? 4 : (fair_w >= 3 ? 3 : 2));
        pack_slot_cap = (std::min)(pack_slot_cap, canon_max_w);
    }
    ps::RaggedSlotInput in[ps::RaggedGroupPlan::kMaxGroupSlots]{};
    const int ent_probe_slot_cap = use_entropy
        ? (std::min)(decode_group_cap, (std::max)(pack_slot_cap, 1 + (any_suffix_on ? sam_max_drafts : ps::kAdaptiveMaxMtpDrafts)))
        : pack_slot_cap;
    for (int t = 0; t < n_sl; ++t) {
        const int b = slot_ids[t];
        auto& sl = bs[static_cast<size_t>(b)];
        in[t].slot_id = b;
        in[t].active = sl.active;
        in[t].rd_on = sl.rd_on;
        in[t].stop = sl.stop;
        if (!sl.active || sl.rd_on) continue;
        const int64_t cap_rem = slot_cap_fn(sl) - sl.produced - 1;
        const int64_t ctx_rem = max_context - sl.p - 2;
        const int room = sl.stop ? 0 : static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(
            ent_probe_slot_cap - 1, std::min(cap_rem, ctx_rem))));
        in[t].room = room;
        in[t].mtp_ready = sl.draft_ready;
        in[t].mtp_n = sl.draft_ready ? sl.n_drafts : 0;
        bool gpu_sam_hit = false;
        if (gpu_sam_on && sl.lk_at == sl.p && sl.lk_n > 0) {
            in[t].sam_n = sl.lk_n;
            in[t].sam_lcs = sl.lk_m;
            gpu_sam_hit = ps::is_confident_piped_sam_hit(
                sl.lk_n, sl.lk_m, room, ps::kDefaultMinSamChainDrafts, ps::kDefaultMinSamLcs);
            in[t].sam_hit = gpu_sam_hit;
        }
        // Multi-slot hybrid fallback: when gpu_sam_trie misses, fall through to per-slot slot_sfx[b]
        // gated on O(1) `has_active_shadow_cue()` (zero cross-tenant leakage).
        const bool want_slot_sfx =
            !gpu_sam_hit && static_cast<size_t>(b) < slot_sfx.size() &&
            ((env().piped_suffix && !gpu_sam_on) ||
             ((env().piped_suffix || tool_shadow_enabled_agx()) &&
              slot_sfx[static_cast<size_t>(b)].has_active_shadow_cue()));
        if (want_slot_sfx) {
            auto& sx = slot_sfx[static_cast<size_t>(b)];
            if (sl.lk_at != sl.p || (gpu_sam_on && sl.lk_n < ps::kDefaultMinSamChainDrafts)) {
                sl.lk_at = sl.p;
                const int ask = (std::min)(room, static_cast<int>(sl.lk_tok.size()));
                sl.lk_n = ask > 0 ? sx.propose(ask, sl.lk_tok.data()) : 0;
                sl.lk_m = sx.last_match();
            }
            const int src = sx.last_source();
            constexpr int kToolSchemaSrc = 8;  // SuffixDrafter::kSourceToolSchema
            const int min_lcs = (src == kToolSchemaSrc) ? 2 : ps::kDefaultMinSamLcs;
            const int min_k = (src == kToolSchemaSrc) ? 2 : ps::kDefaultMinSamChainDrafts;
            in[t].sam_n = sl.lk_n;
            in[t].sam_lcs = sl.lk_m;
            in[t].sam_hit = (room > 0 && sl.lk_n >= (std::min)(min_k, room) && sl.lk_m >= min_lcs);
        }
    }
    if (use_entropy) {
        EntropySlotInput all_in[kEntropyMaxSlots]{};
        const int n_all = (std::min)(n_total_slots, kEntropyMaxSlots);
        EntropyCliffGuardContext cliff_ctx{};
        cliff_ctx.c_active = c_active;
        cliff_ctx.t32_dense_exact_on = env().t32_dense_exact_on;
        cliff_ctx.wide_hc_unlock = wide_hc_unlock;
        cliff_ctx.mtp_max_drafts = (std::min)(max_mtp_drafts, ps::kAdaptiveMaxMtpDrafts);
        cliff_ctx.sam_max_drafts = any_suffix_on ? sam_max_drafts : 0;
        const int d_max_room = (std::max)(cliff_ctx.mtp_max_drafts, cliff_ctx.sam_max_drafts);
        for (int b = 0; b < n_all; ++b) {
            const auto& sl = bs[static_cast<size_t>(b)];
            all_in[b].slot_id = b;
            all_in[b].group_id = b / gs_safe;
            all_in[b].active = sl.active;
            all_in[b].rd_on = sl.rd_on;
            all_in[b].stop = sl.stop;
            all_in[b].req_gen = sl.req_gen;
            if (!sl.active || sl.rd_on) continue;
            const int64_t cap_rem = slot_cap_fn(sl) - sl.produced - 1;
            const int64_t ctx_rem = max_context - sl.p - 2;
            all_in[b].room = sl.stop ? 0 : static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(
                d_max_room, std::min(cap_rem, ctx_rem))));
            all_in[b].avail_drafts = sl.draft_ready ? sl.n_drafts : 0;
            if (any_suffix_on && sl.lk_at == sl.p && sl.lk_n > 0) {
                all_in[b].sam_avail = sl.lk_n;
                all_in[b].sam_lcs = sl.lk_m;
                all_in[b].sam_confident = ps::is_confident_piped_sam_hit(
                    sl.lk_n, sl.lk_m, all_in[b].room, ps::kDefaultMinSamChainDrafts, ps::kDefaultMinSamLcs);
            }
        }
        for (int t = 0; t < n_sl; ++t) {
            const int b = slot_ids[t];
            if (b < 0 || b >= n_all) continue;
            if (is_dyn) all_in[b].group_id = pick;
            all_in[b].sam_confident = in[t].sam_hit;
            all_in[b].sam_avail = in[t].sam_n;
            all_in[b].sam_lcs = in[t].sam_lcs;
        }
        EntropyBatchAllocation alloc{};
        {
            std::lock_guard<std::mutex> lk(global_entropy_draft_mutex());
            alloc = global_entropy_draft_controller().allocate_batch_guarded(
                all_in, n_all, env().spec_row_budget, decode_group_cap, cliff_ctx,
                /*enforce_graph_cache=*/true, /*target_group=*/pick);
        }
        eff_group_cap = (std::max)(g_active, (std::min)(decode_group_cap, alloc.group_rows[pick]));
        pack_slot_cap = (std::min)(decode_group_cap, (std::max)(pack_slot_cap, 1 + d_max_room));
        if (any_suffix_on && cliff_ctx.sam_max_drafts > 0) {
            eff_sam_k_pack = (std::max)(eff_sam_k_pack, cliff_ctx.sam_max_drafts);
        }
        for (int t = 0; t < n_sl; ++t) {
            const int b = slot_ids[t];
            const int d_alloc = (b >= 0 && b < n_all) ? alloc.drafts[b] : 0;
            const bool use_sam = (b >= 0 && b < n_all) && alloc.use_sam_span[b];
            entropy_slot_drafts[t] = d_alloc;
            if (use_sam) {
                in[t].target_drafts = 0;
                in[t].sam_hit = true;
                in[t].sam_n = (std::min)(in[t].sam_n, d_alloc);
                in[t].room = (std::min)(in[t].room, d_alloc);
            } else {
                in[t].target_drafts = d_alloc;
                in[t].sam_hit = false;
                in[t].sam_n = 0;
            }
        }
    }
    auto plan = (g_active > 0)
        ? ps::pack_ragged_piped_group(
              in, n_sl, sched.pm_drafts, eff_sam_k_pack, eff_group_cap, pack_slot_cap,
              any_suffix_on, env().graph_collapse && !solo_wide_snap && !use_entropy, env().jetspec_budget)
        : ps::RaggedGroupPlan{};
    if (solo_wide_snap && g_active == 1) {
        for (int t = 0; t < n_sl; ++t) {
            if (!in[t].active || in[t].rd_on || !plan.slots[t].use_sam) continue;
            const int tr = plan.slots[t].total_rows;
            if (tr > 8 && tr < 16) {
                plan.slots[t].total_rows = 8;
                plan.slots[t].draft_count = 7;
                plan.total_rows = 8;
            } else if (tr > 16 && tr < 32) {
                plan.slots[t].total_rows = 16;
                plan.slots[t].draft_count = 15;
                plan.total_rows = 16;
            }
            break;
        }
    }

    // Opt-in iso-budget 2-branch token-tree dual-source planner (`STRATA_TOKEN_TREE_ISO2=1`, default=0):
    // Enforces linear MoE guard when c_active > 4 and dual-source SAM/MTP utility selection when c_active <= 4.
    if (env().token_tree_iso2 && g_active > 0) {
        {
            static std::atomic<bool> s_logged_iso2{false};
            if (!s_logged_iso2.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] token_tree_iso2: active (fork_thresh=%.2f, max_nodes=32, batch_gate=4)\n",
                             static_cast<double>(env().token_tree_iso2_fork_thresh));
            }
        }
        int used_rows = 0;
        for (int t = 0; t < n_sl; ++t) {
            const auto& sl = bs[static_cast<size_t>(slot_ids[t])];
            if (sl.active && !sl.rd_on) used_rows += 1 + plan.slots[t].draft_count;
        }
        for (int t = 0; t < n_sl; ++t) {
            const auto& sl = bs[static_cast<size_t>(slot_ids[t])];
            if (!sl.active || sl.rd_on || sl.stop || in[t].room <= 0) continue;
            IsoTokenTreeInput t_in{};
            t_in.budget_W = (std::max)(2, (std::min)(pack_slot_cap, 1 + in[t].room));
            t_in.batch_size = c_active;
            t_in.fork_thresh = env().token_tree_iso2_fork_thresh;
            t_in.root_tok = sl.x;
            if (in[t].mtp_ready && in[t].mtp_n > 0 && !sl.draft.empty()) {
                const int mtp_n_c = (std::min)(in[t].mtp_n, static_cast<int>(sl.draft.size()));
                t_in.mtp_t1 = sl.draft[0];
                const float raw_p0 = (!sl.dprob.empty()) ? sl.dprob[0] : 0.70f;
                t_in.mtp_p1 = (raw_p0 > 0.0f && raw_p0 <= 1.0f) ? raw_p0 : 0.70f;
                t_in.mtp_chain1 = (mtp_n_c > 1) ? (sl.draft.data() + 1) : nullptr;
                t_in.mtp_chain1_p = (mtp_n_c > 1 && sl.dprob.size() >= static_cast<size_t>(mtp_n_c))
                                        ? (sl.dprob.data() + 1)
                                        : nullptr;
                t_in.mtp_chain1_n = (mtp_n_c > 1) ? (mtp_n_c - 1) : 0;
            }
            if (in[t].sam_n > 0 && sl.lk_at == sl.p) {
                t_in.sam_tok = sl.lk_tok.data();
                t_in.sam_n = (std::min)(in[t].sam_n, static_cast<int>(sl.lk_tok.size()));
                t_in.sam_lcs = in[t].sam_lcs;
            }
            const IsoTokenTreePlan tplan = plan_iso2_token_tree(t_in);
            auto& dec = plan.slots[t];
            const int old_d = dec.draft_count;
            const int avail_extra = (std::max)(0, eff_group_cap - used_rows);
            const int max_allowed = (std::min)(in[t].room, (std::min)(pack_slot_cap - 1, old_d + avail_extra));
            if (c_active > kIsoTreeHighBatchGate) {
                // Linear MoE guard for c_active > 4: strictly linear SAM (if confident) or linear MTP.
                if (tplan.source == IsoTreeSourceKind::LinearSam && in[t].sam_hit && in[t].sam_n > 0) {
                    const int nd = (std::min)(max_allowed, in[t].sam_n);
                    dec.use_sam = (nd > 0);
                    dec.draft_count = nd;
                } else {
                    const int nd = in[t].mtp_ready ? (std::min)(max_allowed, (std::min)(in[t].mtp_n, sched.pm_drafts)) : 0;
                    dec.use_sam = false;
                    dec.draft_count = nd;
                }
            } else {
                // Low-concurrency (c_active <= 4): apply iso-budget dual-source utility preference.
                if ((tplan.source == IsoTreeSourceKind::LinearSam ||
                     tplan.source == IsoTreeSourceKind::ForkDualSourceSamMtp) &&
                    in[t].sam_n > 0) {
                    const int want = (std::max)(old_d, tplan.len_a);
                    const int nd = (std::min)(max_allowed, (std::min)(in[t].sam_n, want));
                    dec.use_sam = (nd > 0);
                    dec.draft_count = nd;
                } else if (tplan.source == IsoTreeSourceKind::ForkDualSourceMtpSam &&
                           !in[t].mtp_ready && in[t].sam_n > 0) {
                    const int nd = (std::min)(max_allowed, in[t].sam_n);
                    dec.use_sam = (nd > 0);
                    dec.draft_count = nd;
                }
            }
            used_rows += (dec.draft_count - old_d);
        }
    }

    // Opt-in Single-Graph Heterogeneous T=16 Knapsack (`STRATA_INDIRECT_KNAPSACK=1`, default=0):
    // Steals draft rows from low-p1 `<think>` slots (`p1 < 0.35 -> d=0`) and awards `d=2..3` to high-p1
    // or SAM sibling slots strictly within `T_cap <= 16` with ZERO pad rows and ZERO extra graph captures.
    if (use_ind_knapsack) {
        const bool cost_aware = indirect_knapsack_cost_aware_agx();
        KnapsackSlotInput k_in[kIndirectMaxRuns]{};
        for (int t = 0; t < n_sl && t < kIndirectMaxRuns; ++t) {
            const int b = slot_ids[t];
            const auto& sl = bs[static_cast<size_t>(b)];
            k_in[t].active = sl.active && !sl.rd_on;
            k_in[t].stop   = sl.stop;
            if (!k_in[t].active || sl.stop) continue;
            k_in[t].room    = in[t].room;
            k_in[t].sam_hit = in[t].sam_hit;
            k_in[t].sam_n   = in[t].sam_n;
            if (cost_aware && grp_mtp != nullptr) {
                bool mtp_cal = false;
                k_in[t].alpha_mtp = grp_mtp->slot_alpha_mtp(b, sl.req_gen, mtp_cal);
                k_in[t].mtp_calibrated = mtp_cal;
                k_in[t].alpha_sam = grp_mtp->slot_alpha_sam(b, sl.req_gen);
                if (k_in[t].sam_hit && grp_mtp->slot_sam_gated(b, sl.req_gen, /*advance_retry=*/true)) {
                    k_in[t].sam_hit = false;
                    k_in[t].sam_n = 0;
                }
            }
            int mtp_avail = sl.draft_ready ? sl.n_drafts : 0;
            if (sl.draft_ready && grp_mtp != nullptr) {
                const int raw_avail = grp_mtp->slot_last_raw_drafts(b, sl.p);
                const int buf_cap = static_cast<int>((std::min)(sl.draft.size(), sl.dprob.size()));
                mtp_avail = (std::max)(mtp_avail, (std::min)(raw_avail, buf_cap));
            }
            k_in[t].mtp_avail = (std::min)(mtp_avail, 7);
            for (int j = 0; j < k_in[t].mtp_avail; ++j) {
                const float raw_p = (static_cast<size_t>(j) < sl.dprob.size()) ? sl.dprob[static_cast<size_t>(j)] : 0.0f;
                k_in[t].mtp_p[j] = (raw_p > 0.0f && raw_p <= 1.0f) ? raw_p : (cost_aware ? 0.0f : 0.68f);
            }
        }
        // Pin heterogeneous knapsack row cap to <= 16 by default even when STRATA_SPEC_ROW_BUDGET > 0
        // (keeps MoE decode cliff-free and bounds indirect graph cache to 4 groups x 2 bufs x 16 S = 128).
        const int knap_t_cap = (std::min)(eff_group_cap, 16);
        KnapsackCostConfig cost_cfg{};
        cost_cfg.cost_aware = cost_aware;
        if (cost_aware && grp_mtp != nullptr) {
            cost_cfg.prev_target_S = grp_mtp->group_knapsack_target_s(pick);
        }
        const KnapsackGroupPlan k_plan = plan_indirect_knapsack_group(
            k_in, n_sl, knap_t_cap, pack_slot_cap, cost_aware ? &cost_cfg : nullptr);
        if (cost_aware && grp_mtp != nullptr) {
            grp_mtp->record_group_knapsack_target_s(pick, k_plan.target_S);
        }
        for (int t = 0; t < n_sl && t < kIndirectMaxRuns; ++t) {
            const int b = slot_ids[t];
            auto& sl = bs[static_cast<size_t>(b)];
            if (!sl.active || sl.rd_on) continue;
            plan.slots[t].use_sam = k_plan.slots[t].use_sam;
            plan.slots[t].draft_count = k_plan.slots[t].draft_count;
            if (!k_plan.slots[t].use_sam && k_plan.slots[t].draft_count > sl.n_drafts) {
                sl.n_drafts = k_plan.slots[t].draft_count;
            }
            if (grp_mtp != nullptr) grp_mtp->clear_slot_raw_drafts(b);
        }
    }

    int decode_rows_used = 0;
    for (int t = 0; t < n_sl; ++t) {
        const auto& sl = bs[static_cast<size_t>(slot_ids[t])];
        if (!sl.active || sl.rd_on) continue;
        decode_rows_used += 1 + plan.slots[t].draft_count;
    }
    int spare_rows = (std::max)(0, pmtp_group_cap - decode_rows_used);
    int rd_left_slots = g_rd_active;
    const int eff_drafter_cap = (drafter_row_cap > 0) ? (std::min)(pmtp_group_cap, drafter_row_cap) : pmtp_group_cap;

    // Opt-in canonical uniform-width bucketing (`STRATA_GRAPH_KEY_COLLAPSE=2`):
    // Quantize decode-only multi-slot groups onto minimal ladder {2, 3, 4, 6}; pad rows are masked to
    // zero extra MoE experts in VerifyMoeTruncDesc and clamped strictly to real_rows at verdict.
    CanonicalBucketResult canon_res{};
    if (!use_ind_knapsack && canon_mode2 && g_active >= 2 && g_rd_active == 0) {
        int real_rows_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int max_safe_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int k_act = 0;
        for (int t = 0; t < n_sl; ++t) {
            const auto& sl = bs[static_cast<size_t>(slot_ids[t])];
            if (!sl.active || sl.rd_on) continue;
            real_rows_arr[k_act] = 1 + plan.slots[t].draft_count;
            const int64_t ctx_safe = max_context - sl.p - 1;
            const int64_t lim = (std::min<int64_t>)(eff_drafter_cap, ctx_safe);
            max_safe_arr[k_act] = (lim > 0) ? static_cast<int>(lim) : 0;
            ++k_act;
        }
        const int canon_min_w = (std::min)(
            pack_slot_cap, canonical_quantize_width(1 + (std::max)(1, sched.pm_drafts)));
        canon_res = plan_canonical_uniform_group_bucket(
            real_rows_arr, max_safe_arr, k_act, eff_group_cap, pack_slot_cap, canon_min_w);
    }

    int actual_pad_rows = 0;
    G.S = 0;
    G.active = 0;
    for (int t = 0; t < n_sl; ++t) {
        const int b = slot_ids[t];
        auto& sl = bs[static_cast<size_t>(b)];
        if (!sl.active) continue;
        if (sl.rd_on) {
            if (canon_mode2) canonical_pad_clear_slot_agx(b);
            ++G.active;
            const int64_t p1 = sl.p + static_cast<int64_t>(sl.fly);
            const int64_t rem_after_x = static_cast<int64_t>(sl.rd.size()) - static_cast<int64_t>(sl.rd_at) - static_cast<int64_t>(sl.fly);
            const int64_t rem_incl_x = (std::max<int64_t>)(1, rem_after_x + 1);
            const int64_t ctx_room = (std::max<int64_t>)(1, max_context - p1 - 1);
            const int64_t ck_cap = (sl.rd_ck > p1) ? (sl.rd_ck - p1) : 0;
            const int reserve_others = (std::max)(0, rd_left_slots - 1);
            const int slot_spare = (std::max)(1, spare_rows - reserve_others);
            const int room_g = pmtp_group_cap - G.S;
            if (room_g <= 0) break;
            const int take = sl.stop ? 1 : compute_piggyback_rd_rows_agx(
                rem_incl_x, ctx_room, ck_cap, sl.pen_n > 0,
                slot_spare, env().badmit_piggyback_rows, eff_drafter_cap);
            const int rows_now = (std::max)(1, (std::min)(take, room_g));
            int emitted = 0;
            for (int j = 0; j < rows_now && G.S < pmtp_group_cap; ++j) {
                const int64_t i = static_cast<int64_t>(sl.fly) + static_cast<int64_t>(j);
                int32_t tok_val = sl.x;
                if (i > 0) {
                    const size_t rd_idx = sl.rd_at + static_cast<size_t>(i - 1);
                    if (rd_idx >= sl.rd.size()) break;
                    tok_val = sl.rd[rd_idx];
                }
                G.rows[G.S] = b;
                G.tok[G.S] = tok_val;
                G.pos[G.S] = sl.p + i;
                ++G.S;
                ++emitted;
            }
            spare_rows = (std::max)(0, spare_rows - emitted);
            if (rd_left_slots > 0) --rd_left_slots;
            continue;
        }
        ++G.active;
        const auto& dec = plan.slots[t];
        int emit_drafts = dec.draft_count;
        // Pad-to-Draft Free Tokens (`STRATA_GRAPH_KEY_COLLAPSE=2`):
        // When a pure-MTP slot would receive dead canonical pad rows (`1 + dec.draft_count < bucket_width`),
        // promote already-computed real MTP drafts (`dec.draft_count .. raw_avail-1`) whose cumulative
        // survival probability clears the MoE truncation floor (`tau`, default 0.12) and respects `in[t].room`.
        // Yields free accepted tokens inside the exact same canonical graph at 0.00 ms extra GPU time while
        // keeping junk drafts (< floor) masked to zero MoE experts as pad rows.
        if (canon_res.padded && canon_res.bucket_width > (1 + emit_drafts) &&
            !dec.use_sam && !sl.stop && sl.draft_ready && grp_mtp != nullptr) {
            const int raw_avail = grp_mtp->slot_last_raw_drafts(b, sl.p);
            const int buf_cap = static_cast<int>((std::min)(sl.draft.size(), sl.dprob.size()));
            const int max_upgrade = (std::min)(
                (std::min)(raw_avail, buf_cap),
                (std::min)(in[t].room, canon_res.bucket_width - 1));
            if (max_upgrade > emit_drafts) {
                const int group_m_rows = g_active * canon_res.bucket_width;
                const float floor_p = ps::compute_pad_to_draft_floor_p(group_m_rows, env().verify_moe_trunc_tau);
                float p_cum = 1.0f;
                for (int j = 0; j < emit_drafts; ++j) {
                    const float raw_p = sl.dprob[static_cast<size_t>(j)];
                    const float pj = (raw_p > 0.0f && raw_p <= 1.0f) ? raw_p : 0.0f;
                    p_cum *= pj;
                }
                while (emit_drafts < max_upgrade) {
                    const float raw_p = sl.dprob[static_cast<size_t>(emit_drafts)];
                    const float pj = (raw_p > 0.0f && raw_p <= 1.0f) ? raw_p : 0.0f;
                    if (p_cum * pj < floor_p) break;
                    p_cum *= pj;
                    ++emit_drafts;
                }
                if (emit_drafts > sl.n_drafts) {
                    sl.n_drafts = emit_drafts;
                }
            }
            grp_mtp->clear_slot_raw_drafts(b);
        }
        sl.w_lk = dec.use_sam;
        sl.w_n = emit_drafts;
        G.rows[G.S] = b;
        G.tok[G.S] = sl.x;
        G.pos[G.S] = sl.p;
        ++G.S;
        for (int j = 0; j < emit_drafts; ++j) {
            G.rows[G.S] = b;
            G.tok[G.S] = dec.use_sam ? sl.lk_tok[static_cast<size_t>(j)] : sl.draft[static_cast<size_t>(j)];
            G.pos[G.S] = sl.p + 1 + j;
            ++G.S;
        }
        const int real_rows = 1 + emit_drafts;
        if (canon_res.padded && canon_res.bucket_width > real_rows) {
            const int32_t last_real_tok = G.tok[G.S - 1];
            for (int j = real_rows; j < canon_res.bucket_width; ++j) {
                G.rows[G.S] = b;
                G.tok[G.S] = last_real_tok;
                G.pos[G.S] = sl.p + j;
                ++G.S;
            }
            actual_pad_rows += (canon_res.bucket_width - real_rows);
            canonical_pad_record_slot_agx(b, sl.p, real_rows, canon_res.bucket_width);
        } else if (canon_mode2) {
            canonical_pad_clear_slot_agx(b);
        }
    }
    if (actual_pad_rows > 0) {
        canonical_telemetry_note_group_padded_agx(actual_pad_rows);
    }
    return true;
}

/// Reserve bytes on `stage_idx` for EVERY non-home pool leader's `bind(...)` (draft_vocab head +
/// logits) across all active pools (multi-pool `p >= 1` OR single-pool all-Stage-0 when Stage 0 !=
/// `home_stage`) so expert cache sizing never starves any GPU.
inline int64_t mtp_peer_bind_reserve_bytes_agx(const GroupDistMtpPlan& plan, int stage_idx,
                                               const strata::core::MtpDrafter* peer_template,
                                               uint64_t head_row_bytes, int64_t n_vocab) noexcept {
    if (!plan.active || head_row_bytes == 0 || n_vocab <= 0) {
        return 0;
    }
    const int p_idx = plan.pool_index_for_stage(stage_idx);
    if (p_idx < 0 || stage_idx == plan.home_stage) {
        return 0;  // Home stage is already reserved by stock `mtp.bind_bytes(...)`
    }
    const strata::core::MtpDrafter* leader =
        plan.pool_leaders[p_idx] != nullptr
            ? plan.pool_leaders[p_idx]
            : ((p_idx == 1 || stage_idx != plan.home_stage) ? peer_template : nullptr);
    if (leader == nullptr) {
        return 0;
    }
    return static_cast<int64_t>(leader->bind_bytes(head_row_bytes, n_vocab));
}

/// Query helpers implemented in `src/agx/core/mtp_agx.cpp` (keeps `native_head.hpp` out of this header).
bool mtp_native_embed_in_vram_agx() noexcept;
int mtp_native_head_device_agx(const strata::core::NativeHead* head) noexcept;

/// Pure testable helper selecting an isolated batch wide/full-chain leader for `pool_idx` that
/// NEVER aliases `home_mtp` (which concurrent prompt prefill's `reader` thread owns via
/// `sp.on_chunk -> active_mtp().prefill()` under `STRATA_PIPED_CONCURRENT=1`).
template <typename DrafterT, typename PredFn>
inline DrafterT* select_isolated_pool_leader_ptr_agx(const GroupDistMtpPlan& plan, int pool_idx,
                                                     const DrafterT* home_mtp,
                                                     std::type_identity_t<DrafterT* const*> plan_leaders,
                                                     std::type_identity_t<DrafterT* const*> slot_ptrs, int n_slots,
                                                     int target_dev, PredFn&& is_isolated_fn) noexcept {
    if (plan.active && pool_idx >= 0 && pool_idx < GroupDistMtpPlan::kMaxPools && plan_leaders != nullptr) {
        DrafterT* cand = plan_leaders[pool_idx];
        if (cand != nullptr && cand != home_mtp && is_isolated_fn(cand, target_dev)) {
            return cand;
        }
    }
    if (slot_ptrs != nullptr && n_slots > 0) {
        for (int b = 0; b < n_slots; ++b) {
            DrafterT* sm = slot_ptrs[b];
            if (sm != nullptr && sm != home_mtp && is_isolated_fn(sm, target_dev)) {
                return sm;
            }
        }
    }
    return nullptr;
}

template <typename SlotMtpVecT>
inline strata::core::MtpDrafter* select_isolated_pool_leader_agx(const GroupDistMtpPlan& plan, int pool_idx,
                                                                 const SlotMtpVecT& slot_mtp,
                                                                 const strata::core::MtpDrafter& home_mtp) noexcept {
    const int target_dev = (plan.active && pool_idx >= 0 && pool_idx < GroupDistMtpPlan::kMaxPools)
                               ? plan.pool_devs[pool_idx]
                               : home_mtp.device();
    auto is_iso = [](const strata::core::MtpDrafter* sm, int dev) noexcept -> bool {
        return sm != nullptr && sm->device() == dev && sm->owns_arena() && !sm->kv_only_slot();
    };
    if (plan.active && pool_idx >= 0 && pool_idx < GroupDistMtpPlan::kMaxPools) {
        strata::core::MtpDrafter* cand = plan.pool_leaders[pool_idx];
        if (cand != nullptr && cand != &home_mtp && is_iso(cand, target_dev)) {
            return cand;
        }
    }
    for (const auto& up : slot_mtp) {
        strata::core::MtpDrafter* sm = up.get();
        if (sm != nullptr && sm != &home_mtp && is_iso(sm, target_dev)) {
            return sm;
        }
    }
    return nullptr;
}

/// Pure testable helper selecting an isolated per-group wide/full-chain leader on `target_dev`
/// so sibling groups sharing one pool (e.g. G0 & G1 on Stage 0) NEVER collide on `pool_leaders[0]`
/// or alias `home_mtp`.
template <typename DrafterT, typename PredFn>
inline DrafterT* select_isolated_group_leader_ptr_agx(const GroupDistMtpPlan& plan, int group_idx,
                                                      int pool_idx,
                                                      const DrafterT* home_mtp,
                                                      std::type_identity_t<DrafterT* const*> group_leaders,
                                                      std::type_identity_t<DrafterT* const*> pool_leaders,
                                                      std::type_identity_t<DrafterT* const*> slot_ptrs, int n_slots,
                                                      int target_dev, PredFn&& is_isolated_fn) noexcept {
    if (plan.active && group_idx >= 0 && group_idx < GroupDistMtpPlan::kMaxGroups && group_leaders != nullptr) {
        DrafterT* cand = group_leaders[group_idx];
        if (cand != nullptr && cand != home_mtp && is_isolated_fn(cand, target_dev)) {
            return cand;
        }
    }
    if (slot_ptrs != nullptr && n_slots > 0 && group_idx >= 0 && plan.group_size > 0) {
        const int b0 = group_idx * plan.group_size;
        const int b1 = (std::min)(b0 + plan.group_size, n_slots);
        for (int b = b0; b < b1; ++b) {
            DrafterT* sm = slot_ptrs[b];
            if (sm != nullptr && sm != home_mtp && is_isolated_fn(sm, target_dev)) {
                return sm;
            }
        }
    }
    return select_isolated_pool_leader_ptr_agx(
        plan, pool_idx, home_mtp, pool_leaders, slot_ptrs, n_slots, target_dev, is_isolated_fn);
}

template <typename SlotMtpVecT>
inline strata::core::MtpDrafter* select_isolated_group_leader_agx(const GroupDistMtpPlan& plan, int group_idx,
                                                                  int pool_idx,
                                                                  const SlotMtpVecT& slot_mtp,
                                                                  const strata::core::MtpDrafter& home_mtp) noexcept {
    const int target_dev = (plan.active && pool_idx >= 0 && pool_idx < GroupDistMtpPlan::kMaxPools)
                               ? plan.pool_devs[pool_idx]
                               : home_mtp.device();
    auto is_iso = [](const strata::core::MtpDrafter* sm, int dev) noexcept -> bool {
        return sm != nullptr && sm->device() == dev && sm->owns_arena() && !sm->kv_only_slot();
    };
    if (plan.active && group_idx >= 0 && group_idx < GroupDistMtpPlan::kMaxGroups) {
        strata::core::MtpDrafter* cand = plan.group_leaders[group_idx];
        if (cand != nullptr && cand != &home_mtp && is_iso(cand, target_dev)) {
            return cand;
        }
    }
    if (group_idx >= 0 && plan.group_size > 0) {
        const int n_slots = static_cast<int>(slot_mtp.size());
        const int b0 = group_idx * plan.group_size;
        const int b1 = (std::min)(b0 + plan.group_size, n_slots);
        for (int b = b0; b < b1; ++b) {
            strata::core::MtpDrafter* sm = slot_mtp[static_cast<size_t>(b)].get();
            if (sm != nullptr && sm != &home_mtp && is_iso(sm, target_dev)) {
                return sm;
            }
        }
    }
    return select_isolated_pool_leader_agx(plan, pool_idx, slot_mtp, home_mtp);
}

/// Capture per-pool WeightTable pointers for stages > 0 (`stages` elements are heap-pinned unique_ptrs)
/// and bind pool 0's batch leader to its first isolated `slot_mtp` (NEVER `&home_mtp`, which
/// concurrent prompt prefill's `reader` thread runs `mtp.prefill()` on under `STRATA_PIPED_CONCURRENT=1`).
/// Build ordered peer stage indices for multi-pool MTP:
///   - Candidate 0: primary peer (`stage 0` for standard `!mtp_first`; `num_stages - 1` for `--mtp-first`),
///     preserving exact 2-Pool `{CUDA3, CUDA0}` / `{CUDA0, CUDA3}` priority when degrading.
///   - Remaining candidates: intermediate stages `1 .. num_stages - 2` in ascending order (`CUDA1`, `CUDA2`),
///     so 4-Pool standard yields `[CUDA3, CUDA0, CUDA1, CUDA2]` (`G0->CUDA3, G1->CUDA0, G2->CUDA1, G3->CUDA2`).
inline int build_mtp_peer_stage_order_agx(int num_stages, bool mtp_first,
                                          int* out_stages, int max_out) noexcept {
    if (num_stages < 2 || out_stages == nullptr || max_out <= 0) return 0;
    const int home_st = mtp_first ? 0 : (num_stages - 1);
    const int primary_peer_st = mtp_first ? (num_stages - 1) : 0;
    int n = 0;
    if (primary_peer_st != home_st && n < max_out) {
        out_stages[n++] = primary_peer_st;
    }
    for (int st = 0; st < num_stages && n < max_out; ++st) {
        if (st == home_st || st == primary_peer_st) continue;
        out_stages[n++] = st;
    }
    return n;
}

/// Boot-time multi-pool (2/3/4-Pool) slot MTP loader (`STRATA_GROUP_DIST_MTP=1|2|3|4` or
/// `STRATA_GROUP_DIST_MTP_POOLS=2|3|4`, `default=0`):
/// returns true if multi-pool loading ran (populating `slot_mtp`, `plan_out`, `peer_template_out`),
/// or false when flag is off / ineligible so caller runs stock single-GPU slot MTP load.
template <typename StagesVecT, typename BSlotSsT, typename SlotMtpVecT>
inline bool mtp_load_slots_2pool_agx(const std::string& mtp_dir,
                                     const std::string& mtp_draft_vocab,
                                     const strata::core::ModelGeometry& draft_geometry,
                                     int batch_size, int batch_groups, int spec, int piped_win_lim,
                                     bool piped_mtp, int pm_drafts, int pm_drafter_rows,
                                     int64_t slot_mtp_win, bool hnorm_stream,
                                     const std::string& mtp_q4, bool mtp_first, bool mtp_first_ok,
                                     bool kqp_slim_mtp, bool batch_direct_slot_skip_mtp_kv,
                                     const StagesVecT& stages,
                                     BSlotSsT& bslot_ss, strata::core::MtpDrafter& home_mtp,
                                     SlotMtpVecT& slot_mtp, GroupDistMtpPlan& plan_out,
                                     strata::core::MtpDrafter*& peer_template_out,
                                     std::string& err,
                                     const GreenPartitionPoolAgx* green_pool = nullptr) {
    plan_out = {};
    peer_template_out = nullptr;
    const bool all_stage0 = pp2_mtp_all_stage0_enabled_agx();
    const int req_pools = group_dist_mtp_requested_pools_agx();
    if ((!all_stage0 && req_pools < 2) || !piped_mtp || stages.empty() || kqp_slim_mtp) return false;
    if (batch_direct_slot_skip_mtp_kv) {
        std::fprintf(stderr, "strata-agx mtp: STRATA_GROUP_DIST_MTP=%d fallback to single-GPU "
                             "(batch_direct_slot_skip_mtp_kv routes active_mtp to peer slots)\n", req_pools);
        return false;
    }
    if (mtp_native_embed_in_vram_agx()) {
        std::fprintf(stderr, "strata-agx mtp: STRATA_GROUP_DIST_MTP=%d fallback to single-GPU "
                             "(NativeEmbed sits in primary-GPU VRAM, unreachable from remote MTP pool)\n", req_pools);
        return false;
    }

    const int num_stages = static_cast<int>(stages.size()) + 1;
    const int home_st = mtp_first ? 0 : (num_stages - 1);
    const int prim_dev = strata::core::primary_device();
    auto stage_dev = [&](int st) -> int {
        return (st == 0) ? prim_dev : stages[static_cast<size_t>(st - 1)]->dev;
    };
    auto stage_has_qsa = [&](int st) -> bool {
        return !bslot_ss.empty() && st >= 0 && static_cast<size_t>(st) < bslot_ss.size() &&
               !bslot_ss[static_cast<size_t>(st)].empty() &&
               bslot_ss[static_cast<size_t>(st)][0] != nullptr &&
               bslot_ss[static_cast<size_t>(st)][0]->qsa_alloc > 0;
    };

    const int home_dev = stage_dev(home_st);
    const auto& ef = env();
    std::vector<PleVramGpuBudgetSpec> ple_specs;
    const bool use_ple_list = ple_vram_parse_per_gpu_budget_specs(ef.ple_vram_per_gpu_mib_list, ple_specs);
    const uint64_t ple_uniform_mib = use_ple_list ? 0ull : ple_vram_resolve_per_gpu_mib(
        ef.ple_vram_cache_mib, ef.ple_vram_per_gpu_mib, num_stages, ef.ple_vram_distributed);
    auto ple_est_for_stage = [&](int st) noexcept -> uint64_t {
        if (!ef.ple_vram_distributed && stage_dev(st) != prim_dev) return 0ull;
        if (use_ple_list) {
            if (st < 0 || static_cast<size_t>(st) >= ple_specs.size()) return 0ull;
            const auto& sp = ple_specs[static_cast<size_t>(st)];
            // `auto:<reserve>` boots AFTER MTP binding and consumes only leftover headroom above reserve.
            if (sp.is_auto || sp.cap_mib == 0ull) return 0ull;
            return sp.cap_mib << 20;
        }
        return (ple_uniform_mib > 0ull) ? (ple_uniform_mib << 20) : 0ull;
    };

    // Exact per-pool MTP footprint estimates for strict >= 600 MiB post-alloc headroom gating:
    //   1) blk.40 weights + wide workspace + leader slot: home_mtp.vram_bytes() (fallback 1024 MiB)
    //   2) draft_vocab head + logits: home_mtp.bind_bytes(2*n_embd, 248320) (fallback 256 MiB)
    //   3) per additional slot_mtp on the pool: private QSA KV + residual buffer + 16 MiB scratch
    const uint64_t blk40_est = (home_mtp.vram_bytes() > 0) ? home_mtp.vram_bytes() : (1024ull << 20);
    const uint64_t bind_q = home_mtp.bind_bytes(static_cast<uint64_t>(draft_geometry.n_embd) * 2ull, 248320);
    const uint64_t dvocab_est = (bind_q > 0) ? bind_q : (256ull << 20);
    const int64_t kv_cells = (slot_mtp_win > 0) ? slot_mtp_win : 32768;
    const uint64_t slot_res_b = static_cast<uint64_t>((std::max)(1, pm_drafter_rows)) *
                                static_cast<uint64_t>(draft_geometry.hc) *
                                static_cast<uint64_t>(draft_geometry.n_embd) * sizeof(float);
    const uint64_t slot_kv_b = home_mtp.shared_kv_arena()
                                   ? 0ull
                                   : strata::core::qsa_state_bytes(draft_geometry, kv_cells, false, 0);
    const uint64_t extra_slot_est = slot_kv_b + slot_res_b + (16ull << 20);

    int peer_stage_order[GroupDistMtpPlan::kMaxPools]{};
    const int n_peer_cand = build_mtp_peer_stage_order_agx(
        num_stages, mtp_first, peer_stage_order, GroupDistMtpPlan::kMaxPools);

    GroupDistMtpPeerCandidate peer_specs[GroupDistMtpPlan::kMaxPools]{};
    for (int i = 0; i < n_peer_cand; ++i) {
        const int st = peer_stage_order[i];
        peer_specs[i].stage = st;
        peer_specs[i].dev = stage_dev(st);
        peer_specs[i].has_qsa = stage_has_qsa(st);
        peer_specs[i].unalloc_experts_bytes = 0ull;
        peer_specs[i].unalloc_ple_vram_bytes = ple_est_for_stage(st);
        peer_specs[i].unalloc_ple_raw_dev_bytes = 0ull;
        peer_specs[i].unalloc_stage_overhead_bytes = uint64_t(256) << 20;
        peer_specs[i].mtp_blk40_bytes = blk40_est;
        peer_specs[i].mtp_draft_vocab_bytes = dvocab_est;
        peer_specs[i].mtp_extra_slot_bytes = extra_slot_est;
    }

    plan_out = mtp_dist_plan_compute_multi_agx(
        req_pools, num_stages, batch_size, batch_groups,
        home_st, home_dev, mtp_first_ok, peer_specs, n_peer_cand, all_stage0);
    if (!plan_out.active) return false;

    // Capture per-pool WeightTable pointers for stages > 0 (`stages` elements are heap-pinned unique_ptrs).
    // Leave `pool_leaders[0] = nullptr` so pool 0's batch leader binds to its first isolated `slot_mtp`
    // (sharing read-only weights + draft head from `home_mtp`, NEVER sharing `home_mtp.cs_`/`arena_`,
    // which concurrent prompt prefill's `reader` thread owns via `sp.on_chunk -> active_mtp().prefill()`!).
    for (int p = 0; p < GroupDistMtpPlan::kMaxPools; ++p) {
        plan_out.pool_leaders[p] = nullptr;
        plan_out.pool_leader_slots[p] = -1;
    }
    for (int g_i = 0; g_i < GroupDistMtpPlan::kMaxGroups; ++g_i) {
        plan_out.group_leaders[g_i] = nullptr;
        plan_out.group_leader_slots[g_i] = -1;
    }
    for (int p = 0; p < plan_out.n_pools; ++p) {
        const int st = plan_out.pool_stages[p];
        plan_out.pool_wt[p] = (st > 0 && static_cast<size_t>(st - 1) < stages.size())
                                  ? &stages[static_cast<size_t>(st - 1)]->wt
                                  : nullptr;
    }

    const int eff_max_drafts = piped_slot_max_drafts_agx(pm_drafts, spec, piped_win_lim);
    const int gs = (batch_groups > 0 && batch_size >= batch_groups) ? (batch_size / batch_groups) : batch_size;
    for (int b = 0; b < batch_size; ++b) {
        const int g_idx = plan_out.group_of_slot(b);
        const int p_idx = plan_out.pool_for_slot(b);
        const int st_idx = plan_out.pool_stages[p_idx];
        const int dev_b = plan_out.pool_devs[p_idx];
        const strata::core::OnDevice on_b(dev_b);
        auto d = std::make_unique<strata::core::MtpDrafter>();
        if (green_pool != nullptr && green_pool->active()) {
            if (const auto* gp = green_pool->partition_for_device(dev_b)) {
                d->set_green_ctx(gp);
            }
        }
        d->set_force_capture(true);
        d->set_hnorm_per_stream(hnorm_stream);
        d->set_q4(mtp_q4 == "all" || mtp_q4 == "proj", mtp_q4 == "all" || mtp_q4 == "head");
        // Replicate `--mtp-draft-vocab` cleanly to EVERY peer GPU (`CUDA0..CUDA3`) before load & bind.
        if (!mtp_draft_vocab.empty()) d->set_draft_vocab(mtp_draft_vocab);
        const strata::core::MtpDrafter* share_from = nullptr;
        int load_t = pm_drafter_rows;
        const bool is_pool_leader = (p_idx >= 0 && p_idx < GroupDistMtpPlan::kMaxPools &&
                                     plan_out.pool_leaders[p_idx] == nullptr);
        const bool is_group_leader = (g_idx >= 0 && g_idx < GroupDistMtpPlan::kMaxGroups &&
                                      plan_out.group_leaders[g_idx] == nullptr);
        if (dev_b == home_mtp.device()) {
            share_from = &home_mtp;
            if (is_pool_leader || is_group_leader) {
                // Home pool batch leader: share read-only blk.40 weights + dhead_ from home_mtp
                // (0 B extra weight/head VRAM) with dedicated private stream/workspace sized for the group.
                if (env().mtp_chain_wide || env().mtp_merged_catchup_draft || env().mtp_full_chain_graph) {
                    load_t = (std::max)(load_t, (std::min)(gs, 8));
                }
                d->set_batch_slot_cap((std::max)(load_t, gs));
            }
        } else if (!is_pool_leader) {
            share_from = plan_out.pool_leaders[p_idx];
            if (is_group_leader) {
                // Isolated per-group leader on shared peer pool (e.g. G3 slot 18 on P1 sharing blk.40
                // weights + dhead_ with G1 slot 6 -> 0 B extra weights, zero cross-group event stalls).
                if (env().mtp_chain_wide || env().mtp_merged_catchup_draft || env().mtp_full_chain_graph) {
                    load_t = (std::max)(load_t, (std::min)(gs, 8));
                }
                d->set_batch_slot_cap((std::max)(load_t, gs));
            }
        } else {
            // Peer pool leader for GPU `dev_b`: widen max_t & batch-slot workspace cap so packed
            // WideLaunchBundle runs the whole group in parallel across all active pools (WT=16 & WT=32)
            if (env().mtp_chain_wide || env().mtp_merged_catchup_draft || env().mtp_full_chain_graph) {
                load_t = (std::max)(load_t, (std::min)(gs, 8));
            }
            d->set_batch_slot_cap((std::max)(load_t, gs));
        }
        strata::core::SessionState& slot_s = *bslot_ss[static_cast<size_t>(st_idx)][static_cast<size_t>(b)];
        if (!d->load(mtp_dir, draft_geometry, slot_s, load_t, err, slot_mtp_win, share_from)) {
            return true;  // err non-empty signals fatal load error to caller
        }
        if (is_pool_leader) {
            plan_out.pool_leaders[p_idx] = d.get();
            plan_out.pool_leader_slots[p_idx] = b;
            if (peer_template_out == nullptr && dev_b != home_mtp.device()) peer_template_out = d.get();
        }
        if (is_group_leader) {
            plan_out.group_leaders[g_idx] = d.get();
            plan_out.group_leader_slots[g_idx] = b;
        }
        d->set_max_drafts(eff_max_drafts);
        d->set_ple_session(bslot_ss[0][static_cast<size_t>(b)].get());
        slot_mtp.push_back(std::move(d));
    }
    err.clear();
    return true;
}

/// Bind all slot MTP drafters across all active pools (`1..4` GPUs: pool 0 shares `&home_mtp`,
/// each peer pool `p >= 1` materializes a local `dhead_` on `pool_devs[p]` via its leader and
/// shares it across that pool's slots, verified by fail-closed `vram_bytes()` growth check).
/// Returns true if multi-pool bind handled it (check `err.empty()` for success); false runs stock loop.
template <typename SlotMtpVecT, typename RowsVecT, typename FreeFnT>
inline bool mtp_bind_slots_2pool_agx(const GroupDistMtpPlan& plan,
                                     const strata::core::WeightTable& first_wt,
                                     const strata::core::WeightTable& last_wt,
                                     const strata::core::NativeHead* head,
                                     const strata::core::ModelGeometry& g,
                                     int pm_drafter_rows, bool piped_mtp,
                                     strata::core::MtpDrafter& home_mtp,
                                     strata::core::MtpDrafter* peer_template,
                                     SlotMtpVecT& slot_mtp, RowsVecT& slot_mtp_rows,
                                     FreeFnT free_fn, std::string& err) {
    if (!plan.active) return false;
    err.clear();
    const int prim_dev = strata::core::primary_device();
    const int head_dev = mtp_native_head_device_agx(head);
    const size_t row_bytes = static_cast<size_t>(g.hc) * static_cast<size_t>(g.n_embd) * sizeof(float);
    for (size_t b = 0; b < slot_mtp.size(); ++b) {
        auto* sm = slot_mtp[b].get();
        const int dev_b = sm->device();
        const int p_idx = plan.pool_for_slot(static_cast<int>(b));
        const strata::core::OnDevice on_b(dev_b);
        const int alloc_rows = (std::max)(pm_drafter_rows, sm->max_t());
        const size_t bytes = static_cast<size_t>(alloc_rows) * row_bytes;
        float* r = nullptr;
#if STRATA_AGX_MTP_GROUP_DIST_HAS_CUDA
        if (cudaMalloc(reinterpret_cast<void**>(&r), bytes) != cudaSuccess) {
            err = "batch MTP slot " + std::to_string(b) + " (CUDA" + std::to_string(dev_b) +
                  ") residual buffer does not fit";
            return true;
        }
#else
        (void) bytes;
        err = "batch MTP slot " + std::to_string(b) + ": CUDA runtime unavailable";
        return true;
#endif
        slot_mtp_rows.emplace_back(r, free_fn);
        const strata::core::WeightTable& wt_b =
            (dev_b == prim_dev)
                ? first_wt
                : ((p_idx >= 0 && p_idx < GroupDistMtpPlan::kMaxPools && plan.pool_wt[p_idx] != nullptr)
                       ? *plan.pool_wt[p_idx]
                       : last_wt);
        const strata::core::MtpDrafter* leader_p = plan.leader_for_pool(p_idx, &home_mtp, peer_template);
        const strata::core::MtpDrafter* share_from =
            (dev_b == home_mtp.device()) ? &home_mtp : ((sm == leader_p) ? nullptr : leader_p);
        const uint64_t vram_before_bind = sm->vram_bytes();
        if (!sm->bind(wt_b, head, r, err, share_from)) {
            return true;
        }
        if (!mtp_validate_peer_bind_head_vram_agx(dev_b, head_dev, share_from == nullptr,
                                                  vram_before_bind, sm->vram_bytes(), err)) {
            return true;
        }
        if (piped_mtp && !sm->prepare_chain(err)) {
            return true;
        }
    }
    return true;
}

/// 1-line helper for `pmtp_poll_draft` in `generate.cpp`:
/// returns 2 if slot `b` was NOT dispatched via WideLaunchBundle (caller runs stock `chain_launch`),
/// otherwise returns 1 (ready), 0 (still drafting), or -1 (error).
template <typename BSlotT>
inline int piped_poll_wide_draft_agx(GroupMtpStageState& grp_mtp, int b, bool wait,
                                     BSlotT& sl, std::vector<char>& pm_drafting,
                                     int max_drafts, float min_p, std::string& err) {
    bool sam_hit = false;
    GpuSamLookupResult sam_res{};
    int cond_nd = 1;
    const int cr = grp_mtp.poll_cond_sam_slot(
        b, wait, sam_hit, sam_res, sl.draft.data(), sl.dprob.data(), cond_nd, max_drafts, min_p, err);
    if (cr != 2) {
        if (cr <= 0) return cr;
        pm_drafting[static_cast<size_t>(b)] = 0;
        if (sam_hit || sam_res.n_drafts > 0) {
            const int copy_n = (std::min)(
                (std::max)(0, sam_res.n_drafts),
                (std::min)(kGpuSamMaxDrafts, static_cast<int>(sl.lk_tok.size())));
            sl.lk_at = sl.p;
            sl.lk_n = copy_n;
            sl.lk_m = sam_res.lcs_len;
            for (int d = 0; d < copy_n; ++d) sl.lk_tok[static_cast<size_t>(d)] = sam_res.draft_toks[d];
        }
        if (sam_hit) {
            sl.draft_ready = false;
            sl.n_drafts = 0;
            grp_mtp.clear_slot_raw_drafts(b);
        } else {
            sl.n_drafts = cond_nd;
            sl.draft_ready = true;
            grp_mtp.stamp_slot_raw_anchor(b, sl.p);
        }
        return 1;
    }
    if (!grp_mtp.slot_has_own_wide_job(b)) return 2;
    int nd = 1;
    const int r = grp_mtp.poll_wide_slot(b, wait, sl.draft.data(), sl.dprob.data(), nd,
                                         max_drafts, min_p, err);
    if (r <= 0) return r;
    pm_drafting[static_cast<size_t>(b)] = 0;
    sl.n_drafts = nd;
    sl.draft_ready = true;
    grp_mtp.stamp_slot_raw_anchor(b, sl.p);
    return 1;
}

/// Pipelined verdict MTP dispatch hook:
/// Copies group `gi` final residuals ONCE (same-dev D2D, per-pair DirectPeerD2D, or X570-safe async bounce),
/// and routes any cross-pool dynamically pulled slot (`sm->device() != grp_dev`) directly into its local
/// `slot_mtp_rows[b]` buffer so `grp_R[gi]` never dereferences across GPUs.
template <typename BlkVecT, typename PGroupT, typename VerifierT, typename PollFn, typename SlotMtpVecT,
          typename SlotRowsVecT = std::vector<std::unique_ptr<float, void(*)(float*)>>,
#if STRATA_AGX_MTP_GROUP_DIST_HAS_CUDA
          typename EventT = cudaEvent_t>
#else
          typename EventT = void*>
#endif
inline bool piped_verdict_copy_mtp_agx(GroupMtpStageState& grp_mtp, const GroupDistMtpPlan& plan,
                                       int gi, const PGroupT& G, const BlkVecT& blks,
                                       const strata::core::MtpDrafter& home_mtp,
                                       VerifierT& vk, PollFn&& poll_fn, std::string& err,
                                       SlotMtpVecT* slot_mtp_opt = nullptr,
                                       SlotRowsVecT* slot_mtp_rows_opt = nullptr,
                                       const std::vector<EventT>* pm_copied_opt = nullptr) {
    if (!grp_mtp.active()) return false;
    // Non-blocking GPU-ordered path: wait ONLY for any CPU PoolWorker thread (0 ns in async-direct),
    // drain any uncollected slot drafts, and let `copy_group_residuals()` order GPU-side via `cudaStreamWaitEvent`!
    grp_mtp.wait_group_worker_idle(gi);
    for (int prev_slot : grp_mtp.take_fallback_chain_poll_slots(gi)) {
        if (poll_fn(prev_slot, true) < 0) {
            err = "poll_draft failed";
            return false;
        }
    }
    for (const auto& blk : blks) {
        if (poll_fn(blk.b, true) < 0) {
            err = "poll_draft failed";
            return false;
        }
    }
    const int dst_dev = plan.active ? plan.device_for_group(gi) : home_mtp.device();
    bool any_on_grp_dev = (slot_mtp_opt == nullptr);
    const size_t stride = grp_mtp.row_stride_floats();
    if (slot_mtp_opt != nullptr) {
        for (const auto& blk : blks) {
            if (blk.b < 0 || static_cast<size_t>(blk.b) >= slot_mtp_opt->size()) continue;
            auto* sm = (*slot_mtp_opt)[static_cast<size_t>(blk.b)].get();
            if (sm == nullptr) continue;
            if (sm->device() == dst_dev) {
                any_on_grp_dev = true;
            } else if (slot_mtp_rows_opt != nullptr && static_cast<size_t>(blk.b) < slot_mtp_rows_opt->size()) {
                // Cross-pool dynamic pull: stage this slot's rows straight into its own device buffer.
                sm->set_qsa_sel(nullptr, 0);
                float* dst_r = (*slot_mtp_rows_opt)[static_cast<size_t>(blk.b)].get();
                const float* src_r = vk.final_R_all() + static_cast<size_t>(blk.f) * stride;
                void* ev = (pm_copied_opt != nullptr && static_cast<size_t>(blk.b) < pm_copied_opt->size())
                               ? static_cast<void*>((*pm_copied_opt)[static_cast<size_t>(blk.b)])
                               : nullptr;
                if (!grp_mtp.copy_slot_residual_async(blk.b, sm->device(), dst_r, src_r, blk.n,
                                                      (void*) vk.stream(), ev, err)) {
                    return false;
                }
            }
        }
    }
    // Copy per-slot QSA anchor selections BEFORE copy_group_residuals so ev_copied[gi] recorded on
    // vk.stream() fences BOTH grp_qsa_sel[gi] AND grp_R[gi] in a single event (same-device slots only).
    if (any_on_grp_dev && slot_mtp_opt != nullptr && env().mtp_reuse_qsa_index &&
        vk.qsa_sel_dev() != nullptr && vk.qsa_sel_cap() > 0) {
        const int cap = static_cast<int>(vk.qsa_sel_cap());
        for (size_t i = 0; i < blks.size(); ++i) {
            const auto& blk = blks[i];
            if (blk.b < 0 || static_cast<size_t>(blk.b) >= slot_mtp_opt->size()) continue;
            auto* sm = (*slot_mtp_opt)[static_cast<size_t>(blk.b)].get();
            if (sm == nullptr || sm->device() != dst_dev) continue;
            const int anchor_row = blk.f + (std::max)(0, blk.keep - 1);
            const int32_t* src_row = vk.qsa_sel_dev() + static_cast<size_t>(anchor_row) * static_cast<size_t>(cap);
            const int32_t* dst_sel = grp_mtp.copy_group_qsa_sel_slot(
                gi, static_cast<int>(i), src_row, cap, (void*) vk.stream());
            sm->set_qsa_sel(dst_sel, dst_sel != nullptr ? (std::min)(cap, 2051) : 0);
        }
    }
    if (!any_on_grp_dev) return true;
    return grp_mtp.copy_group_residuals(gi, dst_dev, vk.final_R_all(), G.S, (void*) vk.stream(), err);
}

template <typename BlkVecT, typename PGroupT, typename VerifierT, typename PollFn>
inline bool piped_verdict_copy_mtp_agx(GroupMtpStageState& grp_mtp, const GroupDistMtpPlan& plan,
                                       int gi, const PGroupT& G, const BlkVecT& blks,
                                       const strata::core::MtpDrafter& home_mtp,
                                       VerifierT& vk, PollFn&& poll_fn, std::string& err) {
    return piped_verdict_copy_mtp_agx<BlkVecT, PGroupT, VerifierT, PollFn, std::vector<std::unique_ptr<strata::core::MtpDrafter>>>(
        grp_mtp, plan, gi, G, blks, home_mtp, vk, std::forward<PollFn>(poll_fn), err, nullptr, nullptr, nullptr);
}

/// Thin CUDA stream-wait helper implemented in `src/agx/core/mtp_agx.cpp` (keeps CUDA headers out of here).
bool mtp_stream_wait_event_agx(int device, void* stream, void* event) noexcept;

/// Phase-2 of pipelined verdict MTP dispatch (runs AFTER commits + token emission):
/// launches KV-only SAM skip, packed `MtpWideLaunchBundle` (up to 4-pool parallel async), or
/// `grp_R`-backed `chain_launch`.
template <typename BlkVecT, typename BSlotT, typename PGroupT, typename SlotMtpVecT, typename SfxVecT,
          typename SlotCapFn,
          typename SlotRowsVecT = std::vector<std::unique_ptr<float, void(*)(float*)>>,
#if STRATA_AGX_MTP_GROUP_DIST_HAS_CUDA
          typename EventT = cudaEvent_t>
#else
          typename EventT = void*>
#endif
inline bool piped_verdict_launch_mtp_agx(GroupMtpStageState& grp_mtp, const GroupDistMtpPlan& plan,
                                         int gi, const PGroupT& G, const BlkVecT& blks,
                                         std::vector<BSlotT>& bs, SlotMtpVecT& slot_mtp,
                                         strata::core::MtpDrafter& home_mtp,
                                         strata::core::MtpDrafter* peer_leader,
                                         const int32_t* outb, std::vector<char>& pm_drafting,
                                         SfxVecT& slot_sfx, int pm_drafts, int max_mtp_drafts,
                                         int pmtp_group_cap, int64_t max_context, bool slot_read,
                                         SlotCapFn&& slot_cap_fn, std::string& err,
                                         SlotRowsVecT* slot_mtp_rows_opt = nullptr,
                                         const std::vector<EventT>* pm_copied_opt = nullptr) {
    if (!grp_mtp.active()) return false;
    namespace ps = strata::program::piped_spec;
    const float* grp_R = grp_mtp.group_R(gi);
    void* grp_ev = grp_mtp.group_event(gi);
    const size_t stride = grp_mtp.row_stride_floats();
    if (grp_R == nullptr || grp_ev == nullptr || stride == 0) return false;

    int c_active = 0;
    int active_groups = 0;
    const int n_total_slots = static_cast<int>(bs.size());
    const int gs_est = (plan.group_size > 0) ? plan.group_size : (std::max)(1, static_cast<int>(blks.size()));
    const int n_groups = (n_total_slots + gs_est - 1) / gs_est;
    for (int g = 0; g < n_groups; ++g) {
        bool g_has_active = false;
        const int b0 = g * gs_est;
        const int b1 = (std::min)(b0 + gs_est, n_total_slots);
        for (int b = b0; b < b1; ++b) {
            if (bs[static_cast<size_t>(b)].active && !bs[static_cast<size_t>(b)].rd_on) {
                ++c_active;
                g_has_active = true;
            }
        }
        if (g_has_active) ++active_groups;
    }
    if (env().dynamic_pgroup && c_active > 0) {
        active_groups = (std::min)(n_groups, c_active);
    }
    int g_active = 0;
    bool has_rd_ended = false;
    int grp_mle_trials = 0;
    int grp_accepted = 0;
    int grp_p2_trials = 0;
    int grp_p2_accepted = 0;
    int grp_produced = 0;
    for (const auto& blk : blks) {
        const auto& sl = bs[static_cast<size_t>(blk.b)];
        if (sl.active && !sl.rd_on) {
            ++g_active;
            if (!blk.rd) {
                grp_produced += blk.keep;
                const int real_n = (env().graph_collapse_mode >= 2)
                                       ? (std::min)(blk.n, sl.w_n + 1)
                                       : blk.n;
                if (!blk.ended && !sl.stop) {
                    if (indirect_knapsack_cost_aware_agx()) {
                        grp_mtp.observe_slot_spec_verdict(
                            blk.b, sl.req_gen, sl.w_lk,
                            (std::max)(0, real_n - 1), (std::max)(0, blk.keep - 1));
                    }
                    // Per-slot geometric MLE excluding SAM (`sl.w_lk`) and EOS-truncated (`blk.ended` / `sl.stop`)
                    // slots so SAM bursts and sequence termination never bias MTP depth estimation.
                    if (!sl.w_lk) {
                        ps::accumulate_slot_geometric_mle(
                            real_n - 1, (std::max)(0, blk.keep - 1),
                            grp_mle_trials, grp_accepted, grp_p2_trials, grp_p2_accepted);
                    }
                }
            }
        }
        if (blk.rd || (!sl.active && blk.ended)) has_rd_ended = true;
    }
    if (grp_mle_trials > 0) {
        grp_mtp.observe_verdict_ema_mle(gi, grp_mle_trials, grp_accepted,
                                        grp_p2_trials, grp_p2_accepted, 0.0, grp_produced);
    }
    const int stock_grp_lim = stock_piped_win_lim_agx();
    const int base_group_cap = (pp_wide_lookup_enabled_agx() && c_active >= 2)
                                   ? (std::min)(pmtp_group_cap, (std::max)(1, (std::max)(g_active, stock_grp_lim)))
                                   : pmtp_group_cap;
    int eff_group_cap = ps::compute_knee_group_row_budget(
        env().spec_row_budget, active_groups, (std::max)(1, g_active), base_group_cap);
    const bool wide_hc_unlock =
        (env().piped_mtp_adaptive_ema_mode >= 2) ||
        (env().spec_row_budget > 0 && eff_group_cap >= 18);
    if (env().spec_row_budget <= 0 && c_active > 8 && pm_drafts <= 1 &&
        !env().jetspec_budget && !(wide_hc_unlock && env().t32_dense_exact_on)) {
        eff_group_cap = (std::min)(eff_group_cap, 16);
    }
    const int sam_max_drafts = (env().jetspec_budget || env().entropy_draft_budget || shared_swarm_sam_enabled_agx())
                                   ? ps::kAdaptiveMaxSamDraftsJetSpec
                                   : ps::kAdaptiveMaxSamDrafts;
    const auto sched = ps::compute_adaptive_piped_schedule_ema(
        c_active, (std::max)(1, g_active), (std::max)(1, active_groups), pm_drafts, max_mtp_drafts,
        sam_max_drafts, eff_group_cap, env().piped_mtp_adaptive,
        env().piped_suffix || env().gpu_sam_trie || shared_swarm_sam_enabled_agx(), grp_mtp.ema_state_for_group(gi),
        mtp_chain_wide_active_agx(), env().t32_dense_exact_on, env().piped_mtp_adaptive_ema,
        wide_hc_unlock);
    int eff_n_out = (env().piped_mtp_adaptive || env().spec_row_budget > 0) ? (std::max)(1, sched.pm_drafts) : pm_drafts;
    // Under `STRATA_INDIRECT_KNAPSACK=1`, generate up to `STRATA_INDIRECT_KNAPSACK_MAX_D` (default 2, [1..3])
    // candidate drafts asynchronously per slot so the next wave's marginal-utility knapsack packs `T<=16`
    // without paying 3-step serial MTP chain latency unless explicitly requested.
    if (env().indirect_knapsack && g_active >= 2 && eff_group_cap > g_active) {
        const int knap_d = (std::min)((std::min)(max_mtp_drafts, indirect_knapsack_max_d_agx()), eff_group_cap - g_active);
        eff_n_out = (std::max)(eff_n_out, (std::max)(1, knap_d));
    }

    const int grp_pool_idx = plan.active ? plan.pool_for_group(gi) : 0;
    const int grp_dev = plan.active ? plan.device_for_group(gi) : home_mtp.device();
    strata::core::MtpDrafter* const grp_pool_leader =
        select_isolated_group_leader_agx(plan, gi, grp_pool_idx, slot_mtp, home_mtp);
    const bool leader_is_dedicated_group =
        plan.active && gi >= 0 && gi < GroupDistMtpPlan::kMaxGroups &&
        plan.group_leaders[gi] != nullptr && plan.group_leaders[gi] == grp_pool_leader;
    const int grp_leader_slot =
        (plan.active && gi >= 0 && gi < GroupDistMtpPlan::kMaxGroups && plan.group_leader_slots[gi] >= 0)
            ? plan.group_leader_slots[gi]
            : ((plan.active && grp_pool_idx >= 0 && grp_pool_idx < GroupDistMtpPlan::kMaxPools)
                   ? plan.pool_leader_slots[grp_pool_idx] : -1);
    bool any_cross_dev = false;
    for (const auto& blk : blks) {
        auto* sm = slot_mtp[static_cast<size_t>(blk.b)].get();
        if (sm != nullptr && sm->device() != grp_dev) {
            any_cross_dev = true;
            break;
        }
    }
    auto slot_on_grp_dev = [&](int b) noexcept -> bool {
        auto* sm = slot_mtp[static_cast<size_t>(b)].get();
        return sm != nullptr && sm->device() == grp_dev;
    };
    auto slot_residual_ptr = [&](const auto& blk) noexcept -> const float* {
        if (slot_on_grp_dev(blk.b)) return grp_R + static_cast<size_t>(blk.f) * stride;
        if (slot_mtp_rows_opt != nullptr && static_cast<size_t>(blk.b) < slot_mtp_rows_opt->size()) {
            return (*slot_mtp_rows_opt)[static_cast<size_t>(blk.b)].get();
        }
        return nullptr;
    };
    auto slot_copy_ev = [&](int b) noexcept -> void* {
        if (slot_on_grp_dev(b)) return grp_ev;
        if (pm_copied_opt != nullptr && static_cast<size_t>(b) < pm_copied_opt->size()) {
            return static_cast<void*>((*pm_copied_opt)[static_cast<size_t>(b)]);
        }
        return nullptr;
    };
    auto sync_if_pool_leader = [&](strata::core::MtpDrafter* sm) {
        if (sm == nullptr) return;
        if (sm == grp_pool_leader) {
            if (leader_is_dedicated_group) grp_mtp.wait_group_idle(gi);
            else grp_mtp.wait_pool_idle(grp_pool_idx);
        }
        // Under STRATA_DYNAMIC_PGROUP=1, a slot pulled into group `gi` may be another group/pool's
        // wide-bundle leader; drain that owner before launching directly on `sm->stream()`.
        if (plan.active && env().dynamic_pgroup) {
            for (int lg = 0; lg < GroupDistMtpPlan::kMaxGroups; ++lg) {
                if (plan.group_leaders[lg] == sm && lg != gi) grp_mtp.wait_group_idle(lg);
            }
            for (int lp = 0; lp < GroupDistMtpPlan::kMaxPools; ++lp) {
                if (plan.pool_leaders[lp] == sm && lp != grp_pool_idx) grp_mtp.wait_pool_idle(lp);
            }
        }
    };
    const bool leader_slot_busy_elsewhere =
        env().dynamic_pgroup && grp_leader_slot >= 0 &&
        static_cast<size_t>(grp_leader_slot) < pm_drafting.size() &&
        pm_drafting[static_cast<size_t>(grp_leader_slot)] != 0;

    // Track per-slot blk.40 SAM bypass (`STRATA_GPU_SAM_PER_SLOT_SKIP=1`, default=0,
    // auto-enabled when STRATA_PIPED_SUFFIX=1 && STRATA_GPU_SAM_TRIE=1 unless explicitly =0).
    bool sam_skipped[kEntropyMaxSlots]{};
    int sam_skipped_count = 0;
    auto try_per_slot_sam_kv_skip = [&](const auto& blk, auto& sl, int room) {
        if (!env().gpu_sam_per_slot_skip || has_rd_ended || blk.rd || !sl.active || sl.rd_on || sl.stop) return;
        if (blk.b < 0 || blk.b >= kEntropyMaxSlots || sam_skipped[blk.b]) return;
        if (!ps::is_confident_piped_sam_hit(sl.lk_n, sl.lk_m, room,
                                            ps::kDefaultMinSamChainDrafts, ps::kDefaultMinSamLcs)) {
            return;
        }
        auto* sm = slot_mtp[static_cast<size_t>(blk.b)].get();
        const float* src_r = slot_residual_ptr(blk);
        void* wait_ev = slot_copy_ev(blk.b);
        if (sm == nullptr || src_r == nullptr || wait_ev == nullptr) return;
        sync_if_pool_leader(sm);
        if (blk.keep >= 1 &&
            mtp_stream_wait_event_agx(sm->device(), (void*) sm->stream(), wait_ev) &&
            mtp_prefill_chunked_agx(sm, src_r, stride, outb + blk.f, blk.keep, G.pos[blk.f], err)) {
            sl.draft_ready = false;
            sl.n_drafts = 0;
            pm_drafting[static_cast<size_t>(blk.b)] = 0;
            grp_mtp.record_kv_skip_event(gi, blk.b, sm->device(), (void*) sm->stream());
            sam_skipped[blk.b] = true;
            ++sam_skipped_count;
        } else {
            err.clear();
        }
    };

    // 0a) Opt-in GPU-Resident SAM Trie (`STRATA_GPU_SAM_TRIE=1`, default=0):
    //     Ingest newly accepted tokens per slot on GPU, query lookahead drafts in one batched warp-per-slot
    //     launch (zero D2H memcpy, mapped pinned outputs, C1 L1 pre-filter), bump epoch for ended slots,
    //     and run either full-group skip or per-slot blk.40 KV-only bypass.
    if (grp_mtp.gpu_sam_active() && !blks.empty()) {
        int sam_slot_ids[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        const int32_t* sam_acc_ptrs[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int sam_acc_n[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int sam_k_draft[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int sam_room_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int sam_blk_idx[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        GpuSamLookupResult sam_res[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int keep_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        bool act_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int max_t_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int n_sam = 0;
        const int nb = (std::min)(static_cast<int>(blks.size()), ps::RaggedGroupPlan::kMaxGroupSlots);
        for (int i = 0; i < nb; ++i) {
            const auto& blk = blks[static_cast<size_t>(i)];
            auto& sl = bs[static_cast<size_t>(blk.b)];
            act_arr[i] = sl.active;
            keep_arr[i] = blk.keep;
            max_t_arr[i] = slot_mtp[static_cast<size_t>(blk.b)]->max_t();
            if (!sl.active) {
                (void) grp_mtp.gpu_sam_reset_slot(blk.b);
                continue;
            }
            if (blk.rd) {
                if (!sl.rd_on) {
                    const int32_t first_y = sl.x;
                    (void) grp_mtp.gpu_sam_ingest_prompt(blk.b, &first_y, 1u);
                }
                continue;
            }
            if (sl.rd_on || blk.b < 0 || blk.b >= static_cast<int>(kGpuSamMaxSlots)) continue;
            const int64_t cap_rem = slot_cap_fn(sl) - sl.produced - 1;
            const int64_t ctx_rem = max_context - sl.p - 2;
            const int room = sl.stop ? 0 : static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(
                (std::min)(sched.max_slot_rows - 1, static_cast<int>(sl.lk_tok.size())),
                std::min(cap_rem, ctx_rem))));
            sam_slot_ids[n_sam] = blk.b;
            sam_acc_ptrs[n_sam] = outb + blk.f;
            sam_acc_n[n_sam] = blk.keep;
            sam_k_draft[n_sam] = (std::min)(room, kGpuSamMaxDrafts);
            sam_room_arr[n_sam] = room;
            sam_blk_idx[n_sam] = i;
            ++n_sam;
        }
        // Live CU_GRAPH_COND_TYPE_IF zero-host-sync SAM -> blk.40 direct handoff (`STRATA_MTP_SAM_DIRECT_HANDOFF=1`)
        // for same-device single-active-slot groups: commits blk.40 KV + runs GPU SAM lookup + conditionally skips
        // blk.40 MoE/draft head inside ONE cudaGraphExec_t without waiting on CPU.
        if (n_sam == 1 && nb == 1 && static_cast<int>(blks.size()) == 1 && g_active == 1 &&
            !has_rd_ended && grp_mtp.gpu_sam_direct_handoff_active()) {
            const auto& blk0 = blks[static_cast<size_t>(sam_blk_idx[0])];
            auto& sl0 = bs[static_cast<size_t>(blk0.b)];
            auto* sm0 = slot_mtp[static_cast<size_t>(blk0.b)].get();
            if (!sl0.stop && sam_k_draft[0] > 0 && sm0 != nullptr &&
                sm0->device() == grp_dev && sm0->device() == grp_mtp.gpu_sam_device()) {
                sync_if_pool_leader(sm0);
                if (grp_mtp.gpu_sam_try_launch_cond_handoff(
                        gi, sm0, blk0.b, grp_R + static_cast<size_t>(blk0.f) * stride,
                        outb + blk0.f, G.pos[blk0.f], blk0.keep, sam_k_draft[0], eff_n_out,
                        ps::kDefaultMinSamLcs, ps::kDefaultMinSamChainDrafts, err)) {
                    sl0.draft_ready = false;
                    pm_drafting[static_cast<size_t>(blk0.b)] = 1;
                    return true;
                }
            }
            if (!err.empty()) return false;
        }
        bool gpu_all_matched = false;
        if (n_sam > 0 &&
            grp_mtp.gpu_sam_launch_group_async(gi, sam_slot_ids, sam_acc_ptrs, sam_acc_n, sam_k_draft, n_sam,
                                               ps::kDefaultMinSamLcs, ps::kDefaultMinSamChainDrafts)) {
            // Opt-in multi-pool captured full-chain CU_GRAPH_COND_TYPE_IF (`STRATA_MTP_FULL_CHAIN_GRAPH=1`):
            // Launches committed KV catch-up + conditional WideLaunchBundle(d=1..5) directly on Home Pool 0
            // OR Peer Pools 1/2 reading portable mapped `h_sam_grp[gi].all_matched` with ZERO host sync.
            if (grp_mtp.full_chain_cond_active() && !has_rd_ended && !env().entropy_draft_budget &&
                !any_cross_dev && !leader_slot_busy_elsewhere &&
                n_sam >= 2 && n_sam == g_active && eff_n_out >= 1 && eff_n_out <= 5) {
                bool fc_ok = true;
                MtpWideSlotJob fc_jobs[MtpWideLaunchBundle::kMaxSlots]{};
                int n_fc = 0;
                for (int k = 0; k < n_sam; ++k) {
                    const auto& blk = blks[static_cast<size_t>(sam_blk_idx[k])];
                    const auto& sl = bs[static_cast<size_t>(blk.b)];
                    if (sam_k_draft[k] <= 0 || sl.stop || !sl.active || sl.rd_on || blk.rd ||
                        blk.keep < 1 || blk.keep > 6 || n_fc >= MtpWideLaunchBundle::kMaxSlots) {
                        fc_ok = false;
                        break;
                    }
                    MtpWideSlotJob& job = fc_jobs[n_fc++];
                    job.slot_idx = blk.b;
                    job.row_offset = blk.f;
                    job.n_rows = blk.n;
                    job.keep = blk.keep;
                    job.target_drafts = eff_n_out;
                    job.pos0 = G.pos[blk.f];
                    for (int j = 0; j < blk.keep && j < 32; ++j) job.tokens[j] = outb[blk.f + j];
                    job.drafter = slot_mtp[static_cast<size_t>(blk.b)].get();
                }
                const int fc_pool = grp_pool_idx;
                strata::core::MtpDrafter* fc_leader = grp_pool_leader;
                (void) peer_leader;
                if (fc_ok && n_fc >= 2 && fc_leader != nullptr &&
                    grp_mtp.submit_full_chain_cond_group(gi, fc_pool, fc_leader, fc_jobs, n_fc, eff_n_out, err)) {
                    for (int i = 0; i < n_fc; ++i) {
                        const int b = fc_jobs[i].slot_idx;
                        bs[static_cast<size_t>(b)].draft_ready = false;
                        pm_drafting[static_cast<size_t>(b)] = 1;
                    }
                    return true;
                }
                if (!err.empty()) return false;
            }
            const bool sam_wait = !mtp_fast_stage_enabled_agx();
            if (grp_mtp.gpu_sam_try_harvest_group(gi, /*wait=*/sam_wait, sam_res, gpu_all_matched) == 1) {
                bool hybrid_all_matched = (n_sam > 0 && n_sam == g_active);
                for (int k = 0; k < n_sam; ++k) {
                    const auto& blk = blks[static_cast<size_t>(sam_blk_idx[k])];
                    auto& sl = bs[static_cast<size_t>(blk.b)];
                    const int copy_n = (std::min)(
                        (std::max)(0, sam_res[k].n_drafts),
                        (std::min)(kGpuSamMaxDrafts, static_cast<int>(sl.lk_tok.size())));
                    sl.lk_at = sl.p;
                    sl.lk_n = copy_n;
                    sl.lk_m = sam_res[k].lcs_len;
                    for (int d = 0; d < copy_n; ++d) {
                        sl.lk_tok[static_cast<size_t>(d)] = sam_res[k].draft_toks[d];
                    }
                    // On gpu_sam_trie miss for a slot with an active Shadow-JSON/tool-schema cue,
                    // probe per-slot slot_sfx[b] immediately so per-slot / full-group blk.40 bypass triggers.
                    if (copy_n < ps::kDefaultMinSamChainDrafts &&
                        (env().piped_suffix || tool_shadow_enabled_agx()) &&
                        static_cast<size_t>(blk.b) < slot_sfx.size() &&
                        slot_sfx[static_cast<size_t>(blk.b)].has_active_shadow_cue()) {
                        auto& sx = slot_sfx[static_cast<size_t>(blk.b)];
                        const int ask = (std::min)(sam_room_arr[k], static_cast<int>(sl.lk_tok.size()));
                        if (ask > 0) {
                            const int sk = sx.propose(ask, sl.lk_tok.data());
                            const int sm_l = sx.last_match();
                            const int ssrc = sx.last_source();
                            constexpr int kToolSchemaSrc = 8;  // SuffixDrafter::kSourceToolSchema
                            if (sk >= 2 && (sm_l >= ps::kDefaultMinSamLcs ||
                                            (ssrc == kToolSchemaSrc && sm_l >= 2))) {
                                sl.lk_n = sk;
                                sl.lk_m = (std::max)(sm_l, ps::kDefaultMinSamLcs);
                            }
                        }
                    }
                    if (indirect_knapsack_cost_aware_agx() &&
                        grp_mtp.slot_sam_gated(blk.b, sl.req_gen, /*advance_retry=*/false)) {
                        gpu_all_matched = false;
                        hybrid_all_matched = false;
                    } else if (!ps::is_confident_piped_sam_hit(
                                   sl.lk_n, sl.lk_m, sam_room_arr[k],
                                   ps::kDefaultMinSamChainDrafts, ps::kDefaultMinSamLcs)) {
                        hybrid_all_matched = false;
                    }
                }
                if (ps::should_skip_group_blk40_gpu_sam(true, gpu_all_matched || hybrid_all_matched, has_rd_ended) &&
                    ps::can_kv_catchup_group(keep_arr, act_arr, max_t_arr, nb)) {
                    bool all_kv_ok = true;
                    for (int i = 0; i < nb; ++i) {
                        const auto& blk = blks[static_cast<size_t>(i)];
                        auto& sl = bs[static_cast<size_t>(blk.b)];
                        if (!sl.active) continue;
                        sl.draft_ready = false;
                        sl.n_drafts = 0;
                        pm_drafting[static_cast<size_t>(blk.b)] = 0;
                        auto* sm = slot_mtp[static_cast<size_t>(blk.b)].get();
                        const float* src_r = slot_residual_ptr(blk);
                        void* wait_ev = slot_copy_ev(blk.b);
                        sync_if_pool_leader(sm);
                        if (src_r == nullptr || wait_ev == nullptr ||
                            !mtp_stream_wait_event_agx(sm->device(), (void*) sm->stream(), wait_ev) ||
                            !mtp_prefill_chunked_agx(sm, src_r, stride, outb + blk.f,
                                                     blk.keep, G.pos[blk.f], err)) {
                            all_kv_ok = false;
                            break;
                        }
                        grp_mtp.record_kv_skip_event(gi, blk.b, sm->device(), (void*) sm->stream());
                    }
                    if (all_kv_ok) return true;
                    grp_mtp.wait_group_idle(gi);
                    err.clear();
                } else if (env().gpu_sam_per_slot_skip && !has_rd_ended && !indirect_knapsack_cost_aware_agx()) {
                    // Partial-group per-slot blk.40 bypass: confident SAM hit slots run
                    // KV-only catch-up immediately; remaining slots fall through to WideLaunchBundle / chain_launch.
                    for (int k = 0; k < n_sam; ++k) {
                        const auto& blk = blks[static_cast<size_t>(sam_blk_idx[k])];
                        auto& sl = bs[static_cast<size_t>(blk.b)];
                        try_per_slot_sam_kv_skip(blk, sl, sam_room_arr[k]);
                    }
                    if (sam_skipped_count > 0 && sam_skipped_count == g_active) {
                        return true;
                    }
                }
            }
        }
    }

    // 0) Opt-in Entropy-Gated Dynamic Draft Budget (STRATA_ENTROPY_DRAFT_BUDGET=1):
    //    Observe verify verdicts + zero-overhead Top-64 (p_top1, H_bits), compute exact per-slot
    //    target draft depth (D=0 skip blk.40 on H>=1.8 up to D=5 MTP / D=6 SAM guarded against
    //    T=12->18 cliff), and route D=0 slots to KV-only catch-up.
    bool entropy_active = false;
    int entropy_target_d[kEntropyMaxSlots]{};
    bool entropy_skipped[kEntropyMaxSlots]{};
    if (env().entropy_draft_budget && !blks.empty()) {
        entropy_active = true;
        const int n_all = (std::min)(n_total_slots, kEntropyMaxSlots);
        EntropyCliffGuardContext cliff_ctx{};
        cliff_ctx.c_active = c_active;
        cliff_ctx.t32_dense_exact_on = env().t32_dense_exact_on;
        cliff_ctx.wide_hc_unlock = wide_hc_unlock;
        cliff_ctx.mtp_max_drafts = (std::min)(max_mtp_drafts, ps::kAdaptiveMaxMtpDrafts);
        cliff_ctx.sam_max_drafts = 0;  // Planning blk.40 MTP depth (SAM-skipped slots already bypassed in 0a)
        const int d_cap = cliff_ctx.mtp_max_drafts;
        EntropySlotInput all_in[kEntropyMaxSlots]{};
        EntropyBatchAllocation alloc{};
        {
            std::lock_guard<std::mutex> lk(global_entropy_draft_mutex());
            auto& ctrl = global_entropy_draft_controller();
            for (const auto& blk : blks) {
                if (blk.b < 0 || blk.b >= kEntropyMaxSlots || blk.rd) continue;
                const auto& sl = bs[static_cast<size_t>(blk.b)];
                if (!sl.active || sl.rd_on) continue;
                float p1 = 0.0f, hb = 0.0f;
                const int last_kept_row = blk.f + (std::max)(0, blk.keep - 1);
                const bool has_t64 = entropy_draft_read_head_top64_agx(last_kept_row, p1, hb);
                const int real_n = (env().graph_collapse_mode >= 2)
                                       ? (std::min)(blk.n, sl.w_n + 1)
                                       : blk.n;
                ctrl.observe_verdict(blk.b, sl.req_gen, (std::max)(0, real_n - 1),
                                     (std::max)(0, blk.keep - 1), has_t64, p1, hb);
            }
            for (int b = 0; b < n_all; ++b) {
                const auto& sl = bs[static_cast<size_t>(b)];
                all_in[b].slot_id = b;
                all_in[b].group_id = b / gs_est;
                all_in[b].active = sl.active;
                all_in[b].rd_on = sl.rd_on;
                all_in[b].stop = sl.stop;
                all_in[b].req_gen = sl.req_gen;
                if (!sl.active || sl.rd_on) continue;
                const int64_t cap_rem = slot_cap_fn(sl) - sl.produced - 1;
                const int64_t ctx_rem = max_context - sl.p - 2;
                all_in[b].room = sl.stop ? 0 : static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(
                    d_cap, std::min(cap_rem, ctx_rem))));
                all_in[b].avail_drafts = -1;
            }
            if (env().dynamic_pgroup) {
                for (const auto& blk : blks) {
                    if (blk.b >= 0 && blk.b < n_all) all_in[blk.b].group_id = gi;
                }
            }
            alloc = ctrl.allocate_batch_guarded(all_in, n_all, env().spec_row_budget, pmtp_group_cap,
                                                cliff_ctx, /*enforce_graph_cache=*/false, /*target_group=*/-1);
        }
        for (int b = 0; b < n_all; ++b) entropy_target_d[b] = alloc.drafts[b];
        for (const auto& blk : blks) {
            if (blk.b < 0 || blk.b >= n_all || blk.rd) continue;
            auto& sl = bs[static_cast<size_t>(blk.b)];
            if (!sl.active || sl.rd_on || entropy_target_d[blk.b] != 0) continue;
            auto* sm = slot_mtp[static_cast<size_t>(blk.b)].get();
            const float* src_r = slot_residual_ptr(blk);
            void* wait_ev = slot_copy_ev(blk.b);
            sync_if_pool_leader(sm);
            if (src_r != nullptr && wait_ev != nullptr &&
                blk.keep >= 1 &&
                mtp_stream_wait_event_agx(sm->device(), (void*) sm->stream(), wait_ev) &&
                mtp_prefill_chunked_agx(sm, src_r, stride, outb + blk.f,
                                        blk.keep, G.pos[blk.f], err)) {
                sl.draft_ready = false;
                sl.n_drafts = 0;
                pm_drafting[static_cast<size_t>(blk.b)] = 0;
                grp_mtp.record_kv_skip_event(gi, blk.b, sm->device(), (void*) sm->stream());
                entropy_skipped[blk.b] = true;
            } else {
                err.clear();
            }
        }
    }

    // 1) Optional full-group SAM blk.40 skip: if ALL active decode slots in this group already have
    //    confident SAM hits for the next round, run KV-only `prefill(sync=false)` instead of blk.40 MoE.
    if ((env().piped_suffix || tool_shadow_enabled_agx()) && !grp_mtp.gpu_sam_active() &&
        !has_rd_ended && !slot_sfx.empty() && !blks.empty()) {
        ps::RaggedSlotInput s_in[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int keep_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        bool act_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        int max_t_arr[ps::RaggedGroupPlan::kMaxGroupSlots]{};
        const int nb = (std::min)(static_cast<int>(blks.size()), ps::RaggedGroupPlan::kMaxGroupSlots);
        for (int i = 0; i < nb; ++i) {
            const auto& blk = blks[static_cast<size_t>(i)];
            auto& sl = bs[static_cast<size_t>(blk.b)];
            s_in[i].slot_id = blk.b;
            s_in[i].active = sl.active;
            s_in[i].rd_on = sl.rd_on;
            s_in[i].stop = sl.stop;
            act_arr[i] = sl.active;
            keep_arr[i] = blk.keep;
            max_t_arr[i] = slot_mtp[static_cast<size_t>(blk.b)]->max_t();
            if (sl.active && !sl.rd_on && static_cast<size_t>(blk.b) < slot_sfx.size()) {
                auto& sx = slot_sfx[static_cast<size_t>(blk.b)];
                if (!env().piped_suffix && !sx.has_active_shadow_cue()) continue;
                const int64_t cap_rem = slot_cap_fn(sl) - sl.produced - 1;
                const int64_t ctx_rem = max_context - sl.p - 2;
                const int max_r = (c_active == 1 && sx.confident_wide())
                    ? (std::min)(ps::kMaxRaggedGroupRows, (std::max)(sched.max_slot_rows, sx.wide_target_t()))
                    : sched.max_slot_rows;
                const int room = sl.stop ? 0 : static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(
                    max_r - 1, std::min(cap_rem, ctx_rem))));
                s_in[i].room = room;
                if (sl.lk_at != sl.p) {
                    sl.lk_at = sl.p;
                    const int ask = (std::min)(room, static_cast<int>(sl.lk_tok.size()));
                    sl.lk_n = ask > 0 ? sx.propose(ask, sl.lk_tok.data()) : 0;
                    sl.lk_m = sx.last_match();
                }
                constexpr int kToolSchemaSrc = 8;  // SuffixDrafter::kSourceToolSchema
                const int src = sx.last_source();
                const int min_lcs = (src == kToolSchemaSrc) ? 2 : ps::kDefaultMinSamLcs;
                const int min_k = (src == kToolSchemaSrc) ? 2 : ps::kDefaultMinSamChainDrafts;
                s_in[i].sam_n = sl.lk_n;
                s_in[i].sam_lcs = sl.lk_m;
                s_in[i].sam_hit = (room > 0 && sl.lk_n >= (std::min)(min_k, room) && sl.lk_m >= min_lcs);
            }
        }
        if (ps::should_skip_group_blk40(s_in, nb, true, false) &&
            ps::can_kv_catchup_group(keep_arr, act_arr, max_t_arr, nb)) {
            bool all_kv_ok = true;
            for (int i = 0; i < nb; ++i) {
                const auto& blk = blks[static_cast<size_t>(i)];
                auto& sl = bs[static_cast<size_t>(blk.b)];
                if (!sl.active) continue;
                sl.draft_ready = false;
                auto* sm = slot_mtp[static_cast<size_t>(blk.b)].get();
                const float* src_r = slot_residual_ptr(blk);
                void* wait_ev = slot_copy_ev(blk.b);
                sync_if_pool_leader(sm);
                // Wait for copy event on sm->stream(), then run KV-only prefill (no MoE, no draft head),
                // and record a tracked completion event so `grp_R[gi]` and `sm`'s MTP KV never race.
                if (src_r == nullptr || wait_ev == nullptr ||
                    !mtp_stream_wait_event_agx(sm->device(), (void*) sm->stream(), wait_ev) ||
                    !mtp_prefill_chunked_agx(sm, src_r, stride, outb + blk.f,
                                             blk.keep, G.pos[blk.f], err)) {
                    all_kv_ok = false;
                    break;
                }
                grp_mtp.record_kv_skip_event(gi, blk.b, sm->device(), (void*) sm->stream());
            }
            if (all_kv_ok) return true;
            grp_mtp.wait_group_idle(gi);
            err.clear();
        } else if (env().gpu_sam_per_slot_skip && !indirect_knapsack_cost_aware_agx()) {
            for (int i = 0; i < nb; ++i) {
                if (!s_in[i].sam_hit) continue;
                const auto& blk = blks[static_cast<size_t>(i)];
                auto& sl = bs[static_cast<size_t>(blk.b)];
                try_per_slot_sam_kv_skip(blk, sl, s_in[i].room);
            }
            if (sam_skipped_count > 0 && sam_skipped_count == g_active) {
                return true;
            }
        }
    }

    // 2) Try Packed WideLaunchBundle (1 batched async `draft_slots` pass per pool, ZERO blocking sync)
    //    when STRATA_MTP_CHAIN_WIDE=1 and >= 2 non-skipped decode slots satisfy `draft_slots` bounds
    //    (solo n_wide == 1 ALWAYS stays on zero-overhead direct single-slot chain_launch).
    MtpWideSlotJob wide_jobs[MtpWideLaunchBundle::kMaxSlots]{};
    int n_wide = 0;
    int wide_n_drafts = entropy_active ? 0 : eff_n_out;
    bool wide_eligible = grp_mtp.wide_enabled() && !any_cross_dev && !leader_slot_busy_elsewhere &&
                         (entropy_active || (eff_n_out >= 1 && eff_n_out <= 5));
    const int pool_idx = grp_pool_idx;
    strata::core::MtpDrafter* leader = grp_pool_leader;
    (void) peer_leader;
    if (leader == nullptr || leader->device() != grp_dev) wide_eligible = false;
    if (wide_eligible) {
        for (const auto& blk : blks) {
            if (blk.b >= 0 && blk.b < kEntropyMaxSlots && (sam_skipped[blk.b] || (entropy_active && entropy_skipped[blk.b]))) continue;
            const auto& sl = bs[static_cast<size_t>(blk.b)];
            const bool need = sl.active || (slot_read && blk.ended && G.pos[blk.f] + blk.n + 2 <= max_context);
            if (!need) continue;
            if (!sl.active || sl.rd_on || blk.rd || blk.keep < 1 || blk.keep > 6 ||
                n_wide >= MtpWideLaunchBundle::kMaxSlots) {
                wide_eligible = false;
                break;
            }
            MtpWideSlotJob& job = wide_jobs[n_wide++];
            job.slot_idx = blk.b;
            job.row_offset = blk.f;
            job.n_rows = blk.n;
            job.keep = blk.keep;
            job.target_drafts = (entropy_active && blk.b >= 0 && blk.b < kEntropyMaxSlots)
                                    ? (std::max)(1, entropy_target_d[blk.b])
                                    : 0;
            if (entropy_active) wide_n_drafts = (std::max)(wide_n_drafts, job.target_drafts);
            job.pos0 = G.pos[blk.f];
            for (int j = 0; j < blk.keep && j < 32; ++j) job.tokens[j] = outb[blk.f + j];
            job.drafter = slot_mtp[static_cast<size_t>(blk.b)].get();
        }
    }
    if (wide_eligible && n_wide >= 2 && wide_n_drafts >= 1 && wide_n_drafts <= 5) {
        if (grp_mtp.submit_wide_group(gi, pool_idx, leader, wide_jobs, n_wide, wide_n_drafts, err)) {
            for (int i = 0; i < n_wide; ++i) {
                const int b = wide_jobs[i].slot_idx;
                bs[static_cast<size_t>(b)].draft_ready = false;
                pm_drafting[static_cast<size_t>(b)] = 1;
            }
            return true;
        }
        if (!err.empty()) return false;
    }

    // 3) Fallback (solo C1 n_wide == 1, STRATA_MTP_CHAIN_WIDE=0, or ineligible): multi-pool `chain_launch`
    //    reading directly from `grp_R[gi]` + `grp_ev` (still benefits from 1 contiguous group copy + all-GPU split).
    for (const auto& blk : blks) {
        if (blk.b >= 0 && blk.b < kEntropyMaxSlots && (sam_skipped[blk.b] || (entropy_active && entropy_skipped[blk.b]))) continue;
        auto& sl = bs[static_cast<size_t>(blk.b)];
        if (!sl.active && !(slot_read && blk.ended && G.pos[blk.f] + blk.n + 2 <= max_context)) continue;
        auto* sm = slot_mtp[static_cast<size_t>(blk.b)].get();
        sync_if_pool_leader(sm);
        sl.draft_ready = false;
        int32_t nxt[32] = {};
        const int32_t* toks = outb + blk.f;
        if (blk.rd) {
            for (int j = 0; j + 1 < blk.n && j < 31; ++j) nxt[j] = G.tok[blk.f + j + 1];
            nxt[(std::min)(blk.n - 1, 31)] = blk.nx;
            toks = nxt;
        }
        const int n_out = (sl.active && !sl.rd_on)
                              ? ((entropy_active && blk.b >= 0 && blk.b < kEntropyMaxSlots)
                                     ? (std::max)(1, entropy_target_d[blk.b])
                                     : eff_n_out)
                              : 1;
        const bool on_grp = slot_on_grp_dev(blk.b);
        void* wait_ev = slot_copy_ev(blk.b);
        // Same-device slots read directly from `grp_R[gi]`; cross-pool dynamically pulled slots
        // read from their own bound `slot_mtp_rows[blk.b]` on `sm->device()` (`set_source_R(nullptr)`).
        sm->set_source_R(on_grp ? (grp_R + static_cast<size_t>(blk.f) * stride) : nullptr);
        const bool wait_ok = (wait_ev != nullptr) &&
                             mtp_stream_wait_event_agx(sm->device(), (void*) sm->stream(), wait_ev);
        const bool ok = wait_ok &&
                        sm->chain_launch(blk.n, toks, G.pos[blk.f], blk.keep - 1, nullptr, 0, n_out, 0, err);
        sm->set_source_R(nullptr);
        if (!ok) {
            const strata::core::OnDevice on_slot_dev(sm->device());
#if STRATA_AGX_MTP_GROUP_DIST_HAS_CUDA
            if (wait_ok && strata::core::shared_kv_is_pool_oom_error(err) && cudaPeekAtLastError() == cudaSuccess) {
#else
            if (wait_ok && strata::core::shared_kv_is_pool_oom_error(err)) {
#endif
                std::fprintf(stderr, "strata batch (pipelined): MTP slot %d chain skipped under MTP pool pressure (%s)\n",
                             blk.b, err.c_str());
                err.clear();
                sl.tainted = true;
                sl.draft_ready = false;
                continue;
            }
            return false;
        }
        grp_mtp.record_fallback_chain_event(gi, blk.b, sm->device(), (void*) sm->stream());
        pm_drafting[static_cast<size_t>(blk.b)] = 1;
    }
    return true;
}

/// Stage per-row draft probabilities and canonical pad real lengths into a stage Verifier's
/// mapped `VerifyMoeTruncDesc` before launch (`STRATA_VERIFY_MOE_TRUNC_TAU > 0` or `STRATA_GRAPH_KEY_COLLAPSE=2`).
/// Zero-overhead no-op when both are disabled.
template <typename VerifierExtPtrT, typename BSlotVecT>
inline void piped_stage_moe_trunc_agx(const VerifierExtPtrT& ext, const int* rows, int S,
                                      const BSlotVecT& bs) noexcept {
    const bool tau_on = (env().verify_moe_trunc_tau > 0.0f);
    const bool pad_on = (env().graph_collapse_mode >= 2);
    if (!tau_on && !pad_on) return;
    if (rows == nullptr || S <= 1) {
        verifier_disarm_moe_trunc_agx(ext);
        return;
    }
    float probs[strata::program::piped_spec::kMaxRaggedGroupRows]{};
    constexpr int kMaxStageSlots = 32;
    int slot_real_lens[kMaxStageSlots]{};
    const int lim = (std::min)(S, strata::program::piped_spec::kMaxRaggedGroupRows);
    int ns = 0;
    for (int t = 0; t < lim;) {
        const int b = rows[t];
        const int f = t;
        while (t < lim && rows[t] == b) ++t;
        const int slen = t - f;
        probs[f] = 1.0f;
        const bool valid_b = (b >= 0 && static_cast<size_t>(b) < bs.size());
        int rlen = slen;
        if (valid_b && pad_on) {
            rlen = canonical_pad_query_real_rows_agx(b, bs[static_cast<size_t>(b)].p, slen);
        }
        if (ns < kMaxStageSlots) {
            slot_real_lens[ns++] = rlen;
        }
        for (int u = f + 1; u < t; ++u) {
            float p = 1.0f;
            if (valid_b) {
                const auto& sl = bs[static_cast<size_t>(b)];
                const int dj = u - f - 1;
                if (!sl.rd_on && !sl.w_lk && dj >= 0 && dj < sl.n_drafts &&
                    static_cast<size_t>(dj) < sl.dprob.size()) {
                    const float raw = sl.dprob[static_cast<size_t>(dj)];
                    if (raw > 0.0f && raw <= 1.0f) p = raw;
                }
            }
            probs[u] = p;
        }
    }
    verifier_stage_moe_trunc_agx(ext, rows, lim, probs, -1.0f, pad_on ? slot_real_lens : nullptr);
}

/// Host-side exact mirror of GPU `piped_moe_trunc_mask_agx_kernel`: clamps `blk.keep <= active_len`
/// (and strictly `<= real_rows` for canonical padded slots via `CanonicalPadRegistry`) so cut or pad
/// rows (`t >= active_len`) are NEVER committed to KV or emitted.
template <typename BSlotT>
inline int piped_moe_trunc_active_len_agx(int n_rows, const BSlotT& sl, int slot_id = -1) noexcept {
    int real_lim = n_rows;
    if (env().graph_collapse_mode >= 2 && slot_id >= 0) {
        real_lim = canonical_pad_consume_real_rows_agx(slot_id, sl.p, n_rows);
    }
    const float tau = env().verify_moe_trunc_tau;
    if (!(tau > 0.0f) || real_lim <= 2 || sl.rd_on || sl.w_lk) return real_lim;
    float probs[strata::program::piped_spec::kMaxRaggedGroupRows]{};
    const int lim = (std::min)(real_lim, strata::program::piped_spec::kMaxRaggedGroupRows);
    probs[0] = 1.0f;
    for (int j = 1; j < lim; ++j) {
        const int dj = j - 1;
        float p = 1.0f;
        if (dj < sl.n_drafts && static_cast<size_t>(dj) < sl.dprob.size()) {
            const float raw = sl.dprob[static_cast<size_t>(dj)];
            if (raw > 0.0f && raw <= 1.0f) p = raw;
        }
        probs[j] = p;
    }
    return (std::min)(real_lim, strata::program::piped_spec::compute_moe_trunc_active_len(probs, lim, tau));
}

/// Solo C1 in-graph adaptive MoE truncation staging (`STRATA_VERIFY_MOE_TRUNC_TAU > 0`):
/// Stages a single slot (`rows[0..T-1] = 0`, `probs[0] = 1.0f`, `probs[1..T-1] = dprob[0..T-2]`)
/// into mapped `VerifyMoeTruncDesc` before solo `pl_launch` / `ver.run` / `run_slot_rows`.
/// Always disarms when `!eligible || T <= 2 || dprob == nullptr`; zero-overhead no-op when `tau <= 0`.
template <typename VerifierExtPtrT>
inline void solo_stage_moe_trunc_agx(const VerifierExtPtrT& ext, int T,
                                     const float* dprob, bool eligible) noexcept {
    const float tau = env().verify_moe_trunc_tau;
    if (!(tau > 0.0f)) return;
    if (!eligible || T <= 2 || dprob == nullptr) {
        verifier_disarm_moe_trunc_agx(ext);
        return;
    }
    const int lim = (std::min)(T, strata::program::piped_spec::kMaxRaggedGroupRows);
    int rows[strata::program::piped_spec::kMaxRaggedGroupRows]{};
    float probs[strata::program::piped_spec::kMaxRaggedGroupRows]{};
    probs[0] = 1.0f;
    for (int j = 1; j < lim; ++j) {
        const float raw = dprob[j - 1];
        probs[j] = (raw > 0.0f && raw <= 1.0f) ? raw : 1.0f;
    }
    verifier_stage_moe_trunc_agx(ext, rows, lim, probs, -1.0f, nullptr);
}

/// Exact host-side mirror of GPU `VerifyMoeTruncDesc` for solo C1 windows: returns `active_len`
/// in `[2..T]` using the identical `(raw > 0.0f && raw <= 1.0f) ? raw : 1.0f` normalization so
/// accept-compare and KV/GDN/PLE commit strictly stop at `a <= active_len - 1` (`0.0-ULP` lossless).
inline int solo_moe_trunc_active_len_agx(int T, const float* dprob, bool eligible) noexcept {
    const float tau = env().verify_moe_trunc_tau;
    if (!(tau > 0.0f) || !eligible || T <= 2 || dprob == nullptr) return T;
    const int lim = (std::min)(T, strata::program::piped_spec::kMaxRaggedGroupRows);
    float probs[strata::program::piped_spec::kMaxRaggedGroupRows]{};
    probs[0] = 1.0f;
    for (int j = 1; j < lim; ++j) {
        const float raw = dprob[j - 1];
        probs[j] = (raw > 0.0f && raw <= 1.0f) ? raw : 1.0f;
    }
    return (std::min)(T, strata::program::piped_spec::compute_moe_trunc_active_len(probs, lim, tau));
}

}  // namespace strata::agx
