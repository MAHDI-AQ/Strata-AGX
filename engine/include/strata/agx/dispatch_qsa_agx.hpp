// include/strata/agx/dispatch_qsa_agx.hpp - Zero-conflict Strata-AGX QSA sidecar dispatchers.
//
// Declares the opt-in AGX extensions implemented in:
//   - engine/src/agx/cuda/qsa_select_agx.cu       (B-16: TOPK_REG_NOSPILL, FRONTIER_ZERO, TP_SCORE1_I8, GVR,
//                                                  QSA_IDX_FP8/FP16, QSA_SHARED_PREFIX_DEDUP, paged TC/gather, meta)
//   - engine/src/agx/cuda/qsa_prompt_attn_agx.cu  (B-15: PA_FP16_TC, PA_F16TC_FAST, PROMPT_ATTN_Q4_IMMA,
//                                                  PROMPT_ATTN_SPLIT_KV, POW2, SHARED_KV, QSA_PA_IMMA, rot_out)
//   - engine/src/agx/cuda/qsa_decode_attn_agx.cu  (B-15/B-04: SMEM_CARVEOUT, Q4_COALESCE, q4_fast 0-spill,
//                                                  NOSPLIT_MIN_CHUNKS, ATTN_SPLIT_HEAD, MTP_ATTN_CHUNK256,
//                                                  QSA_MERGE_SPLIT_MIN, QSA_WAVE_ALIGN, meta/pair/quad ctrl)
//
// When STRATA_AGX_EXT is undefined (e.g. default `flash_next` geometry), every hook dispatcher compiles
// away to constant false/no-op (0-byte / 0-symbol diff).
#pragma once

#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

#ifdef STRATA_AGX_EXT

// ---- QSA Selection (qsa_select_agx.cu) ----
inline constexpr int kScoreRowsPagedMax = 8;
struct QsaScoreRowsPaged {
    const float* pooled[kScoreRowsPagedMax] = {};
    const float* dead[kScoreRowsPagedMax] = {};
    const int32_t* page_table[kScoreRowsPagedMax] = {};
    int n = 0;
    bool pooled_fp16 = false;
    bool pooled_fp8 = false;
    bool defer_uncomm = false;
    uint8_t run_head[kScoreRowsPagedMax] = {};
};

inline constexpr int kGvrGuessK = 520;
inline constexpr int kGvrCandCap = 4096;
inline constexpr int kGvrMaxQ = 64;

struct alignas(16) GvrHeader {
    uint64_t t_guess[kGvrMaxQ];
    int32_t cand_count[kGvrMaxQ];
    int32_t fallback[kGvrMaxQ + 1];
};

void qsa_block_scores_rows_paged_agx(const QsaScoreRowsPaged& rows, const float* q_idx, const int32_t* steps,
                                     int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
void qsa_block_scores_agx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                          int64_t active_blocks = -1, bool pooled_fp16 = false, const int32_t* page_table = nullptr,
                          bool pooled_fp8 = false, bool defer_uncomm = false);
void qsa_block_topk_agx(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks = -1);

void qsa_block_scores_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                           const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, const QsaShapes& s,
                           float* scores, void* stream, bool pooled_fp16, bool pooled_paged = false,
                           bool pooled_fp8 = false, bool defer_uncomm = false, bool shared_prefix_dedup = false);
bool qsa_select_long_meta_on();
void qsa_block_topk_meta(const BatchStepMeta* meta, const float* scores, const int32_t* steps, int64_t cap_S,
                         int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream);
void qsa_block_topk_long_meta(const BatchStepMeta* meta, const float* scores, const int32_t* steps, int64_t cap_S,
                              int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                              int32_t* multi_scratch);

bool qsa_paged_tc_on();
uint64_t qsa_gather_paged_pooled_bytes(int64_t n_blocks, bool pooled_fp16, bool pooled_fp8 = false);
bool qsa_gather_paged_pooled(const float* pooled, const int32_t* page_table, int64_t n_blocks,
                             const QsaShapes& s, void* dst, uint64_t dst_bytes, void* stream,
                             bool pooled_fp16 = false, bool pooled_fp8 = false);

void qsa_gvr_select(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                    int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, GvrHeader* hdr,
                    uint64_t* cand_k64, float* scores_fallback, int32_t* prev_blocks, int prev_stride,
                    void* stream, bool pooled_fp16 = false, const int32_t* page_table = nullptr,
                    bool pooled_fp8 = false, bool defer_uncomm = false);
void qsa_gvr_select_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                         const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, GvrHeader* hdr, uint64_t* cand_k64,
                         float* scores_fallback, int32_t* prev_blocks_table, void* stream,
                         bool pooled_fp16 = false, bool pooled_paged = false, bool pooled_fp8 = false,
                         bool defer_uncomm = false, bool shared_prefix_dedup = false);

bool qsa_two_pass_keys_agx(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                           uint64_t scratch_bytes, void* stream, bool pooled_fp16 = false, bool pooled_fp8 = false);
bool qsa_block_scores_two_pass_agx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                   int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                                   void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                                   bool pooled_fp16 = false, bool pooled_fp8 = false);

bool qsa_tp_score1_direct_test(const float* pooled, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores_out, void* stream,
                               bool pooled_fp16 = false, bool pooled_fp8 = false);
void qsa_select_prewarm_device_props(int dev);
bool qsa_frontier_zero_enabled();

// ---- QSA Prompt Attention (qsa_prompt_attn_agx.cu) ----
void qsa_prompt_attn_set_q4_imma(int on);
bool qsa_prompt_attn_batch_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);
bool qsa_prompt_attn_batch_gated_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                     const int32_t* steps, int64_t cap, const QsaShapes& s, const float* qf,
                                     uint16_t* o16, int64_t ld16, int64_t n_q, void* stream,
                                     bool* out_bf16 = nullptr, bool rot_out = false);

// ---- QSA Decode Attention (qsa_decode_attn_agx.cu) ----
int qsa_attn_fast_mode();
int qsa_merge_split_min();
bool qsa_wave_align();
bool mtp_attn_chunk256_on(int64_t cap);
void qsa_decode_attn_step_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                              int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream,
                              const float* q_full = nullptr, float* attn_gated = nullptr,
                              bool rot_q = false, bool rot_out = false);
void qsa_decode_attn_batch_agx(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                               const float* q_full = nullptr, float* attn_gated = nullptr,
                               bool rot_q = false, bool rot_out = false, bool chunk256 = false);
void qsa_decode_attn_batch_meta(const float* q, const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa,
                                const int32_t* ids, const int32_t* steps, int64_t cap, int kv_mode, const QsaShapes& s,
                                float* scratch, float* attn, int64_t cap_S, void* stream);
void qsa_decode_attn_pair_ctrl(const float* q, const PairChainCtrl* ctrl, const int32_t* ids, const int32_t* steps,
                               int64_t cap, int kv_mode, const QsaShapes& s, float* scratch, float* attn, void* stream,
                               bool chunk256 = false);
void qsa_decode_attn_pair_ctrl_clamped(const float* q, const PairChainCtrl* ctrl, const int32_t* ids,
                                       const int32_t* steps, int64_t cap, int64_t active_cap, int kv_mode,
                                       const QsaShapes& s, float* scratch, float* attn, void* stream,
                                       bool chunk256 = false);
void qsa_decode_attn_quad_ctrl(const float* q, const QuadChainCtrl* ctrl, const int32_t* ids, const int32_t* steps,
                               int64_t cap, int64_t active_cap, int kv_mode, const QsaShapes& s, float* scratch,
                               float* attn, int n_slots, void* stream, bool chunk256 = false);
uint64_t qsa_decode_attn_quad_scratch_floats(int64_t cap, const QsaShapes& s);

#endif  // STRATA_AGX_EXT

}  // namespace strata::kernels

namespace strata::kernels {
struct QsaScoreGroups;
struct QsaScorePageTables;
struct QsaScoreRows;
}  // namespace strata::kernels

namespace strata::agx {

#ifdef STRATA_AGX_EXT

// ---- 1-line upstream hook dispatchers (return false immediately when all AGX flags are off) ----
bool qsa_select_try_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                 int64_t nq, int64_t max_blocks, const kernels::QsaShapes& s, float* scores,
                                 void* stream, int64_t active_blocks);
bool qsa_select_try_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                               const kernels::QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks);
bool qsa_select_try_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks,
                                  void* scratch, uint64_t scratch_bytes, void* stream);
bool qsa_select_try_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx,
                                          const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks,
                                          const kernels::QsaShapes& s, float* scores, void* scratch,
                                          uint64_t scratch_bytes, void* stream, int64_t active_blocks);
bool qsa_select_try_idx_gather_paged_fp8(float* dst_linear, const float* pooled_arena, const int32_t* page_table,
                                         int64_t n_completed, const float* dead, void* stream);
bool qsa_select_try_block_scores_paged_fp8(const float* pooled, const float* dead, const int32_t* page_table,
                                           const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                           const kernels::QsaShapes& s, float* scores, void* stream,
                                           int64_t active_blocks, bool rows_env, bool early_exit);
bool qsa_select_try_block_scores_slot_groups_paged_fp8(const kernels::QsaScoreGroups& groups,
                                                       const kernels::QsaScorePageTables& pts,
                                                       const float* q_idx, const int32_t* steps, int64_t max_blocks,
                                                       const kernels::QsaShapes& s, float* scores, void* stream,
                                                       bool rows_env, bool early_exit);
bool qsa_select_try_block_scores_slots_paged_fp8(const float* const* pooled, const float* const* dead,
                                                 const int32_t* const* page_tables, const float* q_idx,
                                                 const int32_t* steps, int64_t nq, int64_t max_blocks,
                                                 const kernels::QsaShapes& s, float* scores, void* stream,
                                                 bool early_exit);
bool qsa_select_try_block_scores_rows_paged_fp8(const kernels::QsaScoreRows& rows, const int32_t* const* page_tables,
                                                const float* q_idx, const int32_t* steps, int64_t nq,
                                                int64_t max_blocks, const kernels::QsaShapes& s, float* scores,
                                                void* stream, bool early_exit);

bool qsa_prompt_attn_try_batch(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                               const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* attn,
                               int64_t n_q, void* stream);
bool qsa_prompt_attn_try_batch_gated(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                                     const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, const float* qf,
                                     uint16_t* o16, int64_t ld16, int64_t n_q, void* stream, bool* out_bf16,
                                     bool rot_out = false);

bool qsa_decode_attn_try_step(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* step, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                              float* attn, void* stream);
bool qsa_decode_attn_try_batch(const float* q, const kernels::QsaAttnPools& pools, const int32_t* ids,
                               const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                               float* attn, int64_t n_q, void* stream);
bool qsa_decode_attn_try_slots(const float* q, const kernels::QsaAttnSlotPools& pools, const int32_t* ids,
                               const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                               float* attn, int64_t n_q, void* stream);
bool qsa_decode_attn_try_batch_rows(const float* q, const kernels::QsaAttnPoolsRows& rows, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const kernels::QsaShapes& s, float* scratch,
                                    float* attn, int64_t n_q, void* stream);

#else  // !STRATA_AGX_EXT

inline constexpr bool qsa_select_try_block_scores(const float*, const float*, const float*, const int32_t*, int64_t,
                                                  int64_t, const kernels::QsaShapes&, float*, void*, int64_t) {
    return false;
}
inline constexpr bool qsa_select_try_block_topk(const float*, const int32_t*, int64_t, int64_t, int64_t,
                                                const kernels::QsaShapes&, int32_t*, void*, int64_t) {
    return false;
}
inline constexpr bool qsa_select_try_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) {
    return false;
}
inline constexpr bool qsa_select_try_block_scores_two_pass(const float*, const float*, const float*, const int32_t*,
                                                           int64_t, int64_t, int64_t, const kernels::QsaShapes&, float*,
                                                           void*, uint64_t, void*, int64_t) {
    return false;
}
inline constexpr bool qsa_select_try_idx_gather_paged_fp8(float*, const float*, const int32_t*, int64_t,
                                                          const float*, void*) {
    return false;
}
inline constexpr bool qsa_select_try_block_scores_paged_fp8(const float*, const float*, const int32_t*, const float*,
                                                            const int32_t*, int64_t, int64_t, const kernels::QsaShapes&,
                                                            float*, void*, int64_t, bool, bool) {
    return false;
}
inline constexpr bool qsa_select_try_block_scores_slot_groups_paged_fp8(const kernels::QsaScoreGroups&,
                                                                        const kernels::QsaScorePageTables&,
                                                                        const float*, const int32_t*, int64_t,
                                                                        const kernels::QsaShapes&, float*, void*,
                                                                        bool, bool) {
    return false;
}
inline constexpr bool qsa_select_try_block_scores_slots_paged_fp8(const float* const*, const float* const*,
                                                                  const int32_t* const*, const float*, const int32_t*,
                                                                  int64_t, int64_t, const kernels::QsaShapes&, float*,
                                                                  void*, bool) {
    return false;
}
inline constexpr bool qsa_select_try_block_scores_rows_paged_fp8(const kernels::QsaScoreRows&, const int32_t* const*,
                                                                 const float*, const int32_t*, int64_t, int64_t,
                                                                 const kernels::QsaShapes&, float*, void*, bool) {
    return false;
}
inline constexpr bool qsa_prompt_attn_try_batch(const float*, const kernels::QsaAttnPools&, const int32_t*,
                                                const int32_t*, int64_t, const kernels::QsaShapes&, float*, int64_t,
                                                void*) {
    return false;
}
inline constexpr bool qsa_prompt_attn_try_batch_gated(const float*, const kernels::QsaAttnPools&, const int32_t*,
                                                      const int32_t*, int64_t, const kernels::QsaShapes&, const float*,
                                                      uint16_t*, int64_t, int64_t, void*, bool*, bool = false) {
    return false;
}
inline constexpr bool qsa_decode_attn_try_step(const float*, const kernels::QsaAttnPools&, const int32_t*,
                                               const int32_t*, int64_t, const kernels::QsaShapes&, float*, float*,
                                               void*) {
    return false;
}
inline constexpr bool qsa_decode_attn_try_batch(const float*, const kernels::QsaAttnPools&, const int32_t*,
                                                const int32_t*, int64_t, const kernels::QsaShapes&, float*, float*,
                                                int64_t, void*) {
    return false;
}
inline constexpr bool qsa_decode_attn_try_slots(const float*, const kernels::QsaAttnSlotPools&, const int32_t*,
                                                const int32_t*, int64_t, const kernels::QsaShapes&, float*, float*,
                                                int64_t, void*) {
    return false;
}
inline constexpr bool qsa_decode_attn_try_batch_rows(const float*, const kernels::QsaAttnPoolsRows&, const int32_t*,
                                                     const int32_t*, int64_t, const kernels::QsaShapes&, float*, float*,
                                                     int64_t, void*) {
    return false;
}

#endif  // STRATA_AGX_EXT

}  // namespace strata::agx
