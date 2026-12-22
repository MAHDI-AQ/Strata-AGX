// include/strata/agx/env_conv_mtp.hpp - Centralized Strata-AGX Lane C environment flags.
//
// Strictly isolated from engine/include/strata/agx/env.hpp so Lane C merges with zero conflicts
// against Lanes A/B/D. Every performance and experimental flag defaults to 0 / false (opt-in).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::agx::lane_c {

struct ConvMtpFlags {
    // 1. SharedKvPool (A-10, A-14b)
    bool shared_kv_batch_prep = false;          // STRATA_SHARED_KV_BATCH_PREP
    bool shared_kv_prefix_epoch = false;        // STRATA_SHARED_KV_PREFIX_EPOCH
    bool tier0_pinned_async = false;            // STRATA_TIER0_PINNED_ASYNC
    bool no_hot_dev_sync = false;               // STRATA_NO_HOT_DEV_SYNC
    int64_t shared_kv_tier0_cap = 0;            // STRATA_SHARED_KV_TIER0_MAX_ENTRIES (0 = default cap)
    bool kv_host_fast_init = false;             // STRATA_KV_HOST_FAST_INIT
    bool conv_floor_evict = false;              // STRATA_CONV_FLOOR_EVICT

    // 2. NVMe v2 + Memory Safety (A-04, A-05, A-18)
    bool nvme_persist = false;                  // STRATA_NVME_PERSIST
    bool nvme_delta_v2 = false;                 // STRATA_NVME_DELTA_V2
    bool nvme_delta_v3 = false;                 // STRATA_NVME_DELTA_V3
    bool nvme_stream_hydrate = false;           // STRATA_NVME_STREAM_HYDRATE
    bool nvme_flush_all = false;                // STRATA_NVME_FLUSH_ALL
    int64_t tbw_soft_gb = 0;                    // STRATA_TBW_SOFT_GB (0 = disabled / default 150 when governor active)
    int64_t tbw_hard_gb = 0;                    // STRATA_TBW_HARD_GB (0 = disabled / default 200 when governor active)
    bool conv_no_mlock = false;                 // STRATA_CONV_NO_MLOCK
    bool conv_nohugepage = false;               // STRATA_CONV_NOHUGEPAGE
    bool thp_disable = false;                   // STRATA_THP_DISABLE
    bool drop_gguf_pagecache = false;           // STRATA_DROP_GGUF_PAGECACHE
    bool segpool_v2 = false;                    // STRATA_SEGPOOL_V2

    // 3. Immutable-Base KV Dedup + AVX2 MerkleCursor + BaseClone Singleflight (A-19)
    bool merkle_cursor = false;                 // STRATA_MERKLE_CURSOR
    bool conv_base_dedup = false;               // STRATA_CONV_BASE_DEDUP
    bool base_clone_direct = false;             // STRATA_BASE_CLONE_DIRECT
    bool base_clone_singleflight = false;       // STRATA_BASE_CLONE_SINGLEFLIGHT

    // 4. Group-Distributed 2-Pool MTP + Xid 31 Eradication (B-06, B-10)
    bool group_distributed_mtp = false;         // STRATA_GROUP_DISTRIBUTED_MTP
    bool mtp_q4_shared = false;                 // STRATA_MTP_Q4_SHARED
    bool mtp_attn_chunk256 = false;             // STRATA_MTP_ATTN_CHUNK256
    bool mtp_chain_wide = false;                // STRATA_MTP_CHAIN_WIDE
    bool mtp_quad_fast = false;                 // STRATA_QWEN4_MTP_QUAD_FAST

    // 5. generate.cpp Program Sidecars (A-08, A-09, A-13, A-14a, B-17)
    bool host_ccd0_affinity = false;            // STRATA_HOST_CCD0_AFFINITY
    bool binary_ipc = false;                    // STRATA_BINARY_IPC
    bool ipc_delta = false;                     // STRATA_IPC_DELTA
    bool fast_prompt_prep = false;              // STRATA_FAST_PROMPT_PREP
    bool pick_slot_group_spread = false;        // STRATA_PICK_SLOT_GROUP_SPREAD
    bool sched_hrrn = false;                    // STRATA_SCHED_HRRN
    bool interleave_aged = false;               // STRATA_INTERLEAVE_AGED
    bool batch_admit = false;                   // STRATA_BATCH_ADMIT
    int64_t badmit_max_delta = 0;               // STRATA_BADMIT_MAX_DELTA (0 = default 8704)
    bool piped_grace_fix = false;               // STRATA_PIPED_GRACE_FIX
    bool piped_mtp_adaptive_depth = false;      // STRATA_PIPED_MTP_ADAPTIVE_DEPTH
    bool piped_suffix = false;                  // STRATA_PIPED_SUFFIX
    bool suffix_sam_528k = false;               // STRATA_SUFFIX_SAM_528K
    bool suffix_epoch_table = false;            // STRATA_SUFFIX_EPOCH_TABLE
    bool partial_p2p = false;                   // STRATA_PARTIAL_P2P
    bool prewarm_vram_guard = false;            // STRATA_PREWARM_VRAM_GUARD
};

namespace detail {

inline bool parse_env_bool(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline int64_t parse_env_i64(const char* name, int64_t def_val = 0) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    const long long parsed = std::atoll(v);
    return parsed > 0 ? static_cast<int64_t>(parsed) : def_val;
}

inline ConvMtpFlags load_conv_mtp_flags() noexcept {
    ConvMtpFlags f{};
#ifdef STRATA_AGX_EXT
    f.shared_kv_batch_prep = parse_env_bool("STRATA_SHARED_KV_BATCH_PREP");
    f.shared_kv_prefix_epoch = parse_env_bool("STRATA_SHARED_KV_PREFIX_EPOCH");
    f.tier0_pinned_async = parse_env_bool("STRATA_TIER0_PINNED_ASYNC");
    f.no_hot_dev_sync = parse_env_bool("STRATA_NO_HOT_DEV_SYNC");
    f.shared_kv_tier0_cap = parse_env_i64("STRATA_SHARED_KV_TIER0_MAX_ENTRIES", 0);
    f.kv_host_fast_init = parse_env_bool("STRATA_KV_HOST_FAST_INIT");
    f.conv_floor_evict = parse_env_bool("STRATA_CONV_FLOOR_EVICT");

    f.nvme_persist = parse_env_bool("STRATA_NVME_PERSIST");
    f.nvme_delta_v3 = parse_env_bool("STRATA_NVME_DELTA_V3");
    f.nvme_delta_v2 = parse_env_bool("STRATA_NVME_DELTA_V2") || f.nvme_delta_v3;
    f.nvme_stream_hydrate = parse_env_bool("STRATA_NVME_STREAM_HYDRATE");
    f.nvme_flush_all = parse_env_bool("STRATA_NVME_FLUSH_ALL");
    f.tbw_soft_gb = parse_env_i64("STRATA_TBW_SOFT_GB", 0);
    if (f.tbw_soft_gb <= 0) f.tbw_soft_gb = parse_env_i64("STRATA_TBW_SOFT_GB_DAY", 0);
    f.tbw_hard_gb = parse_env_i64("STRATA_TBW_HARD_GB", 0);
    if (f.tbw_hard_gb <= 0) f.tbw_hard_gb = parse_env_i64("STRATA_TBW_HARD_GB_DAY", 0);
    f.conv_no_mlock = parse_env_bool("STRATA_CONV_NO_MLOCK");
    f.conv_nohugepage = parse_env_bool("STRATA_CONV_NOHUGEPAGE");
    f.thp_disable = parse_env_bool("STRATA_THP_DISABLE");
    f.drop_gguf_pagecache = parse_env_bool("STRATA_DROP_GGUF_PAGECACHE");
    f.segpool_v2 = parse_env_bool("STRATA_SEGPOOL_V2");

    f.merkle_cursor = parse_env_bool("STRATA_MERKLE_CURSOR") || parse_env_bool("STRATA_MERKLE_CACHE");
    f.conv_base_dedup = parse_env_bool("STRATA_CONV_BASE_DEDUP") || parse_env_bool("STRATA_CONV_RAM_BASE_DEDUP");
    f.base_clone_direct = parse_env_bool("STRATA_BASE_CLONE_DIRECT");
    f.base_clone_singleflight = parse_env_bool("STRATA_BASE_CLONE_SINGLEFLIGHT");

    f.group_distributed_mtp = parse_env_bool("STRATA_GROUP_DISTRIBUTED_MTP") ||
                              parse_env_bool("STRATA_GROUP_SPREAD_MTP") ||
                              parse_env_bool("STRATA_DISTRIBUTED_MTP") ||
                              parse_env_bool("STRATA_PIPED_MTP_WIDE");
    f.mtp_q4_shared = parse_env_bool("STRATA_MTP_Q4_SHARED");
    f.mtp_attn_chunk256 = parse_env_bool("STRATA_MTP_ATTN_CHUNK256");
    f.mtp_chain_wide = parse_env_bool("STRATA_MTP_CHAIN_WIDE");
    f.mtp_quad_fast = parse_env_bool("STRATA_QWEN4_MTP_QUAD_FAST");

    f.host_ccd0_affinity = parse_env_bool("STRATA_HOST_CCD0_AFFINITY");
    f.binary_ipc = parse_env_bool("STRATA_BINARY_IPC");
    f.ipc_delta = parse_env_bool("STRATA_IPC_DELTA");
    f.fast_prompt_prep = parse_env_bool("STRATA_FAST_PROMPT_PREP");
    f.pick_slot_group_spread = parse_env_bool("STRATA_PICK_SLOT_GROUP_SPREAD");
    f.sched_hrrn = parse_env_bool("STRATA_SCHED_HRRN") || parse_env_bool("STRATA_QWEN4_SCHED_HRRN_LREM");
    f.interleave_aged = parse_env_bool("STRATA_INTERLEAVE_AGED") || parse_env_bool("STRATA_ADMIT_INTERLEAVE_AGED");
    f.batch_admit = parse_env_bool("STRATA_BATCH_ADMIT");
    f.badmit_max_delta = parse_env_i64("STRATA_BADMIT_MAX_DELTA", 0);
    if (f.badmit_max_delta <= 0) f.badmit_max_delta = parse_env_i64("STRATA_BADMIT_HEAVY_MAX_DELTA", 0);
    if (f.badmit_max_delta <= 0) f.badmit_max_delta = parse_env_i64("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", 0);
    f.piped_grace_fix = parse_env_bool("STRATA_PIPED_GRACE_FIX");
    f.piped_mtp_adaptive_depth = parse_env_bool("STRATA_PIPED_MTP_ADAPTIVE_DEPTH");
    f.piped_suffix = parse_env_bool("STRATA_PIPED_SUFFIX");
    f.suffix_sam_528k = parse_env_bool("STRATA_SUFFIX_SAM_528K") || f.piped_suffix;
    f.suffix_epoch_table = parse_env_bool("STRATA_SUFFIX_EPOCH_TABLE");
    f.partial_p2p = parse_env_bool("STRATA_PARTIAL_P2P");
    f.prewarm_vram_guard = parse_env_bool("STRATA_PREWARM_VRAM_GUARD");
#endif
    return f;
}

inline ConvMtpFlags& mutable_flags_storage() noexcept {
    static ConvMtpFlags s = load_conv_mtp_flags();
    return s;
}

}  // namespace detail

inline const ConvMtpFlags& flags() noexcept {
    return detail::mutable_flags_storage();
}

inline const ConvMtpFlags& reload_flags_for_test() noexcept {
    ConvMtpFlags& s = detail::mutable_flags_storage();
    s = detail::load_conv_mtp_flags();
    return s;
}

}  // namespace strata::agx::lane_c
