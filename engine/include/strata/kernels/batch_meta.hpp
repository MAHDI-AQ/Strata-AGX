#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

#ifdef STRATA_Q4_OPT
static constexpr int kBatchMaxRows = 64;
#else
static constexpr int kBatchMaxRows = 32;
#endif
static constexpr int kBatchMaxRuns = 16;
static constexpr int kMetaRingSlots = 16;
#ifdef STRATA_Q4_OPT
static constexpr int kBatchGdnMaxSlots = 32;
static constexpr int kInGraphZeroMaxRanges = 512;
#endif

struct alignas(16) BatchStepMeta {
    int32_t hbase = 0;
    int32_t active_S = 0;
    int32_t cap_S = 0;
    int32_t n_runs = 0;
    int32_t row_slot[kBatchMaxRows] = {};
    int32_t run_slot[kBatchMaxRuns] = {};
    int32_t run_first[kBatchMaxRuns] = {};
    int32_t run_ntok[kBatchMaxRuns] = {};
    int32_t row_is_run_head[kBatchMaxRows] = {};
#ifdef STRATA_Q4_OPT
    int32_t slot_n_tok[kBatchGdnMaxSlots] = {};    ///< per-slot active token count (0 = inactive/paused)
    uint8_t gdn_cur_buf[kBatchGdnMaxSlots] = {};   ///< CPU-authoritative active GDN ping-pong buffer (0 or 1)
    uint8_t gdn_pingpong_mode = 0;              ///< 1 when STRATA_QWEN4_GDN_PINGPONG=1 active on this stage
    uint8_t gdn_all_pingpong = 0;               ///< 1 when all runs in step have ntok <= 2 under GDN ping-pong
    uint8_t _pad_pp[14] = {};
    // Index of the first row of this row's run (used by GVR / defer_uncomm to derive committed block floor pos0/4).
    int32_t row_run_head[kBatchMaxRows] = {};
    // STRATA_QSA_SHARED_PREFIX_DEDUP=1: cross-slot shared-prefix groups over immutable SharedKvArena pages
    // [0, pgrp_shared_blocks[g]), strictly excluding any partial CoW split boundary pages.
    int32_t n_prefix_groups = 0;
    int32_t pgrp_leader_slot[kBatchMaxRuns] = {};
    int32_t pgrp_shared_blocks[kBatchMaxRuns] = {};
    int32_t pgrp_n_rows[kBatchMaxRuns] = {};
    int32_t pgrp_row_off[kBatchMaxRuns] = {};
    int32_t pgrp_rows[kBatchMaxRows] = {};
    int32_t row_shared_blocks[kBatchMaxRows] = {};
#endif
};

struct alignas(16) BatchCommitMeta {
    int32_t hbase = 0;
    int32_t active_S = 0;
    int32_t n_runs = 0;
    int32_t _pad = 0;
    int32_t run_slot[kBatchMaxRuns] = {};
    int32_t run_first[kBatchMaxRuns] = {};
    int32_t run_ntok[kBatchMaxRuns] = {};
#ifdef STRATA_Q4_OPT
    uint8_t gdn_cur_buf[kBatchGdnMaxSlots] = {};   ///< CPU-authoritative post-commit GDN buffer index (0 or 1)
    uint8_t gdn_skip_commit = 0;                ///< 1 when every run in commit has ntok <= 2 under GDN ping-pong
    uint8_t _pad_pp[15] = {};
#endif
};

struct alignas(16) SlotGdnPtrs {
    float* state = nullptr;
    float* conv = nullptr;
#ifdef STRATA_Q4_OPT
    int32_t* parity = nullptr;
    float* state_alt = nullptr;
    float* conv_alt = nullptr;
    void* _pad_gdn = nullptr;
#endif
};

#ifdef STRATA_Q4_OPT
struct alignas(16) InGraphZeroRange {
    uint64_t ptr = 0;
    uint32_t bytes = 0;
    uint32_t _pad = 0;
};

struct alignas(16) InGraphZeroDesc {
    uint32_t n_ranges = 0;
    uint32_t epoch = 0;
    uint32_t _pad[2] = {};
    InGraphZeroRange ranges[kInGraphZeroMaxRanges] = {};
};
#endif

struct alignas(16) SlotQsaPtrs {
    QsaAttnPools attn_pools{};
    KvStreamMap map{};
    KvHostPools host{};
    const float* idx_pooled = nullptr;
    const float* idx_dead = nullptr;
    float* idx_tail = nullptr;
    int32_t* idx_block_pos = nullptr;
    float* tail_snap = nullptr;
    int64_t max_cells = 0;
    int32_t idx_pooled_fp16 = 0;
    int32_t kv_hybrid = 0;
    int32_t kv_mode = 0;
#ifdef STRATA_Q4_OPT
    int32_t idx_pooled_paged = 0;
    int32_t idx_pooled_fp8 = 0;
#else
    int32_t _pad_qsa = 0;
#endif
};

inline bool qsa_attn_pools_equal(const QsaAttnPools& a, const QsaAttnPools& b) noexcept {
    return a.k_pool == b.k_pool && a.v_pool == b.v_pool &&
           a.k_q == b.k_q && a.v_q == b.v_q &&
           a.k_scale == b.k_scale && a.v_scale == b.v_scale &&
           a.k_q4 == b.k_q4 && a.v_q4 == b.v_q4 &&
           a.page_table == b.page_table
#if defined(STRATA_KV_FP8)
           && a.fp8 == b.fp8
#endif
        ;
}

inline bool kv_stream_map_equal(const KvStreamMap& a, const KvStreamMap& b) noexcept {
    return a.page_table == b.page_table && a.slot_block == b.slot_block &&
           a.slot_stamp == b.slot_stamp && a.slot_ref == b.slot_ref &&
           a.ctl == b.ctl && a.miss_block == b.miss_block && a.miss_slot == b.miss_slot &&
           a.n_blocks == b.n_blocks && a.n_slots == b.n_slots;
}

inline bool kv_host_pools_equal(const KvHostPools& a, const KvHostPools& b) noexcept {
    return a.k_pool == b.k_pool && a.v_pool == b.v_pool &&
           a.k_q == b.k_q && a.v_q == b.v_q &&
           a.k_scale == b.k_scale && a.v_scale == b.v_scale &&
           a.k_q4 == b.k_q4 && a.v_q4 == b.v_q4;
}

inline bool slot_qsa_ptrs_equal(const SlotQsaPtrs& a, const SlotQsaPtrs& b) noexcept {
    return qsa_attn_pools_equal(a.attn_pools, b.attn_pools) &&
           kv_stream_map_equal(a.map, b.map) &&
           kv_host_pools_equal(a.host, b.host) &&
           a.idx_pooled == b.idx_pooled &&
           a.idx_dead == b.idx_dead &&
           a.idx_tail == b.idx_tail &&
           a.idx_block_pos == b.idx_block_pos &&
           a.tail_snap == b.tail_snap &&
           a.max_cells == b.max_cells &&
           a.idx_pooled_fp16 == b.idx_pooled_fp16 &&
           a.kv_hybrid == b.kv_hybrid &&
           a.kv_mode == b.kv_mode
#ifdef STRATA_Q4_OPT
           && a.idx_pooled_paged == b.idx_pooled_paged &&
           a.idx_pooled_fp8 == b.idx_pooled_fp8
#endif
        ;
}

/// Updates `cur` with `next` if any pointer, pool, index buffer, or capacity field changed.
/// Returns true iff `cur` was modified (and device table `d_slot_qsa_table_` must be re-uploaded).
inline bool slot_qsa_ptrs_sync_entry(SlotQsaPtrs& cur, const SlotQsaPtrs& next) noexcept {
    if (slot_qsa_ptrs_equal(cur, next)) return false;
    cur = next;
    return true;
}

struct alignas(16) PairChainCtrl {
    QsaAttnPools st0_pools{};
    QsaAttnPools st1_pools{};
    KvHostPools host0{};
    KvHostPools host1{};
    const float* idx0_pooled = nullptr;
    const float* idx0_dead = nullptr;
    float* idx0_tail = nullptr;
    int32_t* idx0_block_pos = nullptr;
    int64_t max_cells0 = 0;
    int32_t idx0_fp16 = 0;
#ifdef STRATA_Q4_OPT
    int32_t idx0_paged = 0;
    int32_t idx0_fp8 = 0;
#else
    int32_t _pad0 = 0;
#endif
    const float* idx1_pooled = nullptr;
    const float* idx1_dead = nullptr;
    float* idx1_tail = nullptr;
    int32_t* idx1_block_pos = nullptr;
    int64_t max_cells1 = 0;
    int32_t idx1_fp16 = 0;
#ifdef STRATA_Q4_OPT
    int32_t idx1_paged = 0;
    int32_t idx1_fp8 = 0;
#else
    int32_t _pad1 = 0;
#endif
    const int32_t* m_floor1 = nullptr;
    int32_t* m_out1 = nullptr;
    float* m_prob1 = nullptr;
    float* m_max_prob1 = nullptr;
    const void* m_cparams1 = nullptr;
    const int32_t* m_chist1 = nullptr;
    void* cparams1 = nullptr;
    int32_t* cring1 = nullptr;
    void* cscratch1 = nullptr;
    int32_t* m_q1 = nullptr;
    int32_t lT0 = 0;
    int32_t lT1 = 0;
    int32_t T_total = 0;
    int32_t kv_q4 = 0;
    int32_t kv_int8 = 0;
    int32_t _pad2 = 0;
};

#ifdef STRATA_Q4_OPT
struct alignas(16) QuadChainCtrl {
    QsaAttnPools st_pools[4]{};
    KvHostPools host[4]{};
    const int32_t* m_floor[4] = {};
    int32_t* m_out[4] = {};
    float* m_prob[4] = {};
    float* m_max_prob[4] = {};
    const void* m_cparams[4] = {};
    const int32_t* m_chist[4] = {};
    void* cparams[4] = {};
    int32_t* cring[4] = {};
    void* cscratch[4] = {};
    int32_t* m_q[4] = {};
    int32_t lT[4] = {};
    int32_t off[4] = {};
    int32_t T_total = 0;
    int32_t n_slots = 4;
    int32_t kv_q4 = 0;
    int32_t kv_int8 = 0;
};

static constexpr int kMtpBatchMaxM = 8;

/// Indirect device metadata for 1D (n_cu_tier) Batch-MTP graphs (STRATA_QWEN4_BATCH_GROUP_GRAPHS=1).
struct alignas(16) MtpBatchMeta {
    int32_t n_cu = 0;        ///< valid catch-up rows [0 .. n_cu)
    int32_t n_acc = 0;       ///< valid accepted rows [0 .. n_acc)
    int32_t n_cu_tier = 0;   ///< captured tier for catch-up pass
    int32_t n_acc_tier = 0;  ///< captured tier for accepted pass (= M)
    const float* src_R_cu[kMtpBatchMaxM] = {};
    const float* src_R_acc[kMtpBatchMaxM] = {};
};
#endif

}  // namespace strata::kernels
