#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

static constexpr int kBatchMaxRows = 32;
static constexpr int kBatchMaxRuns = 16;
static constexpr int kMetaRingSlots = 16;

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
};

struct alignas(16) BatchCommitMeta {
    int32_t hbase = 0;
    int32_t active_S = 0;
    int32_t n_runs = 0;
    int32_t _pad = 0;
    int32_t run_slot[kBatchMaxRuns] = {};
    int32_t run_first[kBatchMaxRuns] = {};
    int32_t run_ntok[kBatchMaxRuns] = {};
};

struct alignas(16) SlotGdnPtrs {
    float* state = nullptr;
    float* conv = nullptr;
#ifdef STRATA_Q4_OPT
    int32_t* parity = nullptr;
    float* state_alt = nullptr;
#endif
};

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
#else
    int32_t _pad_qsa = 0;
#endif
};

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
#endif

}  // namespace strata::kernels
