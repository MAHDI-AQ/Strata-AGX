// include/strata/agx/dispatch_decode.hpp - Clean C++ dispatch declarations for Lane B sidecars.
//
// All entry points are compiled into standalone `-rdc=false` sidecar TUs under engine/src/agx/
// (ONLY when STRATA_AGX_EXT is defined under q4_lite). Upstream files invoke them strictly via
// 1-3L `// AGX-HOOK:<id>` calls.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {
class WeightTable;
class NativeHead;
class Verifier;
struct QsaState;
struct SessionState;
}  // namespace strata::core

namespace strata::kernels {
class PleTable;
struct PleConsts;
struct PleWeights;
struct NativePlePostopsBuffers;
struct BatchStepMeta;
struct BatchCommitMeta;
struct SlotGdnPtrs;
struct SlotQsaPtrs;
struct QsaShapes;
struct RopeScaling;
struct InGraphZeroDesc;
struct SamplerParams;
struct SamplerSlotRow;
struct PairChainCtrl;
struct QuadChainCtrl;
struct MtpBatchMeta;
struct MtpWideSelectCtrl;
struct Topk64PenaltyTable;
struct LoopAdapter;
struct LoraGeometrySpec;
struct LoraWeightTargetDesc;
enum class LoopTarget : int;
}  // namespace strata::kernels

namespace strata::agx::decode {

// ---- 1. WeightTable L2 Persistence (B-02) & Boot Weight Integrity CRC (A-17) ----
bool weight_table_pack_l2_persist(strata::core::WeightTable& wt, int dev, std::string& err);
void weight_table_release_l2_persist(strata::core::WeightTable& wt);
void weight_table_crc_record(int dev, const char* kind, const char* tag, const void* dev_ptr,
                             uint64_t bytes, const void* host_ptr);
bool weight_table_crc_enabled();

// ---- 2. Stage-0 PLE Postops 24-CTA Fast Path (C-03, strictly sm_89+ gated!) ----
bool try_ple_postops_meta_batch(const float* projected_key, float* hidden, const float* value,
                                int row_t0, int n_rows, const strata::kernels::BatchStepMeta* meta,
                                float* const* slot_hists, const strata::kernels::PleWeights& weights,
                                float* hist_snap, int64_t hs, void* stream);
void ple_postops_meta(const float* projected_key, const float* hidden, const float* value,
                      int row_t, const strata::kernels::BatchStepMeta* meta, float* const* slot_hists,
                      const strata::kernels::PleWeights& weights,
                      const strata::kernels::NativePlePostopsBuffers& buffers, void* stream);

// ---- 3. PLE History/Snap Meta & 4 GiB Hot VRAM PLE Cache Kernels (A-15) ----
void ple_history_advance_meta(int row_t, const strata::kernels::BatchStepMeta* meta,
                              float* const* slot_hists, const float* normalized, void* stream);
void ple_hist_snap_meta(int row_t, const strata::kernels::BatchStepMeta* meta,
                        float* const* slot_hists, float* hist_snap, int64_t hs, void* stream);
void ple_gather_hybrid_vram_uva_raw(const uint32_t* row_ids, int64_t n_total_rows,
                                    const uint32_t* tag4, const uint8_t* vram_pool,
                                    const uint8_t* host_uva_ple, uint32_t* miss_ring,
                                    uint32_t* miss_head, uint32_t set_mask, uint32_t log2_sets,
                                    uint64_t n_rows, uint32_t rb_dev, uint32_t rb_host,
                                    int fmt_id, float* out_fp32, void* stream);
void ple_install_promoted_raw(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                              const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                              uint8_t* d_vram_pool, uint32_t* d_tag4,
                              uint32_t rb_dev, uint32_t count, void* stream);

// ---- 4. Exact FP64 Warp Router (B-05b) & Verify/GDN/Handoff/Graph Sidecars (B-09, B-13) ----
bool try_route_and_plan_256x8_fp64(const float* logits, int32_t* ids, float* weights, int n_tok,
                                   const int32_t* res_layer, const uint8_t* cache_base,
                                   const unsigned long long* slot_off, long long blob,
                                   int32_t* plan, long long capx, void* stream,
                                   uint32_t* plan_err, const int32_t* d_active_S, int row_off);
bool try_resident_plan_fast_agx(const int32_t* ids, int n_entries, int k, const int32_t* res_layer,
                                int n_expert, const uint8_t* cache_base,
                                const unsigned long long* slot_off, long long blob, int32_t* plan,
                                long long capx, uint32_t* skip, uint32_t ring, uint32_t* plan_err,
                                int fast_mode, void* stream);
void gdn_conv_l2_meta_agx(const strata::kernels::BatchStepMeta* meta,
                          const strata::kernels::SlotGdnPtrs* slot_gdn, const float* qkv,
                          const float* conv_w, float* h, int channels, int qk_heads, float eps,
                          bool commit, int cap_S, int cap_runs, void* stream, int pingpong_mode);
void gdn_step_norm_meta_agx(const strata::kernels::BatchStepMeta* meta,
                            const strata::kernels::SlotGdnPtrs* slot_gdn, const float* h,
                            int conv_channels, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y,
                            int h_k, int h_v, const int32_t* n_keep_one, int cap_runs,
                            void* stream, void* xq_out, int t_out_begin, int inline_commit);
bool gdn_commit_layers_meta_agx(const strata::kernels::BatchCommitMeta* cmeta,
                                const strata::kernels::SlotGdnPtrs* slot_gdn_table, int n_slots,
                                int64_t n_gdn_stage, int64_t gdn0, int64_t R, const float* dc_qkv,
                                const float* dc_h, const float* dc_gate, const float* dc_beta,
                                const int32_t* commitd_base, int64_t CB, int conv_channels,
                                int h_k, int h_v, int n_max, int cap_runs, void* stream,
                                int inline_commit);
bool try_gdn_ab_occ16_agx(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                          const float* dt, const float* ssm_a, float* gate, float* beta,
                          int n_embd, int h_v, int n_tok, int fast, void* stream);
void ingraph_zero_ranges_agx(const strata::kernels::InGraphZeroDesc* d_desc,
                             uint32_t* d_epoch_done, void* stream);
void gdn_state_t2_sync_to_primary_agx(float* state, const float* state_alt, int32_t* parity,
                                      int64_t ssm_elems, void* stream);
void gdn_state_t2_sync_to_primary_layers_agx(float* state, int64_t state_stride,
                                             const float* state_alt, int64_t ssm_elems,
                                             int32_t* parity, int64_t n_layers, void* stream);
void gdn_state_t2_active_copy_agx(const float* src_gdn_state, const float* src_gdn_state_alt,
                                  const int32_t* parity, float* dst_f32_gdn_state,
                                  int64_t n_layers, int64_t ssm_elems,
                                  int64_t layer_stride_floats, void* stream);
void gdn_pingpong_register_slot_agx(const float* state_alt_base, float* conv_alt_base,
                                    int64_t n_layers, int64_t ssm_elems, int64_t conv_elems,
                                    uint8_t* host_cur_buf);
void gdn_pingpong_unregister_slot_agx(const float* state_alt_base);
void gdn_pingpong_sync_to_primary_layers_agx(float* state, int64_t state_stride,
                                             const float* state_alt, int64_t ssm_elems,
                                             const float* conv_alt, int64_t conv_elems,
                                             int32_t* parity, int64_t n_layers, void* stream);
bool gdn_pingpong_any_active_agx() noexcept;
void gdn_pingpong_sync_slot_agx(const float* gdn_state_base, void* stream);
void gdn_pingpong_reset_slot_agx(const float* gdn_state_base, void* stream);
int verifier_gdn_pingpong_mode_agx(const strata::core::Verifier* self) noexcept;
int verifier_gdn_inline_commit_agx(const strata::core::Verifier* self) noexcept;
void verifier_sync_gdn_pingpong_slots_agx(const strata::core::Verifier* self,
                                          const int* rows, int S, void* stream);
void handoff_pack_compressed_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                 int64_t N, int64_t HC, int mode, const float* R, const float* bo,
                                 const float* inj2, const strata::kernels::BatchStepMeta* meta,
                                 uint32_t* d_seq, void* stream);
void handoff_unpack_compressed_agx(const void* hand_base, int64_t hb_floats, int64_t hrow0,
                                   int n_rows, int64_t N, int64_t HC, int mode, float* R,
                                   float* bo, float* inj2,
                                   const strata::kernels::BatchStepMeta* meta, void* stream);
void handoff_publish_compressed_agx(void* hand_base, int64_t hb_floats, int64_t hrow0, int n_rows,
                                    int64_t N, int64_t HC, int mode, const float* R,
                                    const float* bo, const float* inj2, uint32_t* counter,
                                    uint32_t* flag, void* stream, const uint32_t* drop);
void handoff_publish_u64_compressed_agx(void* dst0, void* dst1, int64_t hb_floats, int64_t hrow0,
                                        int n_rows, int64_t N, int64_t HC, int mode,
                                        const float* R, const float* bo, const float* inj2,
                                        uint32_t* counter, uint64_t* flag,
                                        const uint64_t* pub_seq, void* stream,
                                        const uint32_t* drop);
void handoff_consume_u64_compressed_agx(const void* src0, const void* src1, int64_t hb_floats,
                                        int64_t hrow0, int n_rows, int64_t N, int64_t HC,
                                        int mode, float* R, float* bo, float* inj2,
                                        const uint64_t* wait_seq, void* stream);
void copy_mapped_handoff_meta_agx(float* dst, const float* src, int64_t hb_stride, int64_t sub_off,
                                  int64_t row_elems, const strata::kernels::BatchStepMeta* meta,
                                  bool dst_at_hbase, void* stream);
void reset_tls_handoff_state_agx();
void dc_save_rows_meta_agx(const strata::kernels::BatchStepMeta* meta, float* dc_qkv, float* dc_h,
                           float* dc_gate, float* dc_beta, float* dc_idx, float* dc_hist,
                           const float* qkv_L, const float* h_L, const float* gate_L,
                           const float* beta_L, const float* idx_L, const float* hist_snap,
                           int64_t R, int64_t gdn0, int64_t nG_stage, int64_t qsa0,
                           int64_t nQ_stage, int64_t C, int64_t HV, int64_t ID, int64_t HS,
                           int64_t MT, bool ple, void* stream);
void copy_tail_snaps_meta_agx(const strata::kernels::BatchStepMeta* meta,
                              const strata::kernels::SlotQsaPtrs* slot_qsa, float* tail_snap_b,
                              int64_t nQall, int64_t qi, int64_t ts_floats, int cap_S,
                              void* stream);
void copy_indexed_ple_meta_agx(float* const* slot_ple_hist, const float* dc_hist, int64_t hs,
                               const int32_t* commitd_base, int64_t CB,
                               const strata::kernels::BatchCommitMeta* cmeta, int cap_runs,
                               void* stream);
void mtp_select_wide_ctrl_agx(const float* R_src, int64_t R_stride, const int32_t* ids,
                              float* R_dst, int32_t* tok_dst,
                              const strata::kernels::MtpWideSelectCtrl* ctrl, int n_slots, int j,
                              void* stream, const float* probs);
void mtp_gather_R_meta_agx(float* dst_cu, float* dst_acc,
                           const strata::kernels::MtpBatchMeta* meta, int n_cu_tier,
                           int n_acc_tier, int64_t row_elems, void* stream);

// ---- 4b. Graph Key Collapse Meta Kernels & Sidecar Lifecycle (STRATA_GRAPH_KEY_COLLAPSE=1) ----
void kv_append_q4_meta(const strata::kernels::BatchStepMeta* meta,
                       const strata::kernels::SlotQsaPtrs* slot_qsa,
                       const int32_t* step, int step_stride, int cap_S, bool v_only,
                       const float* kcur, const float* vcur,
                       const strata::kernels::QsaShapes& s, void* stream);
void kv_append_q8_meta(const strata::kernels::BatchStepMeta* meta,
                       const strata::kernels::SlotQsaPtrs* slot_qsa,
                       const int32_t* step, int step_stride,
                       const float* kcur, const float* vcur, int cur_stride, int cap_S,
                       bool k_only, const strata::kernels::QsaShapes& s, void* stream);
void kv_stream_resolve_meta(const strata::kernels::BatchStepMeta* meta,
                            const strata::kernels::SlotQsaPtrs* slot_qsa,
                            const int32_t* ids, const int32_t* steps, int cap_runs,
                            int fmt, int64_t cap, const strata::kernels::QsaShapes& s,
                            void* stream);
void native_qsa_indexer_append_meta(const strata::kernels::BatchStepMeta* meta,
                                    const strata::kernels::SlotQsaPtrs* slot_qsa,
                                    const float* raw, const int32_t* step_base, int step_stride,
                                    const float* gamma, float epsilon,
                                    const strata::kernels::QsaShapes& s,
                                    bool pooled_fp16, int64_t max_cells_ref,
                                    const strata::kernels::RopeScaling& scaling,
                                    int cap_runs, void* stream,
                                    bool pooled_fp8 = false, bool defer_pooled = false);
void native_qsa_indexer_append_steps_layers_meta(
    const strata::kernels::BatchCommitMeta* cmeta,
    const strata::kernels::SlotQsaPtrs* slot_qsa_table, int n_slots,
    const float* dc_idx, int64_t qsa0, int64_t dc_rows,
    const int32_t* commitd_base, int64_t CB,
    const float* const* gammas_dev, int n_layers, float epsilon,
    const strata::kernels::QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
    const strata::kernels::RopeScaling& scaling, int cap_runs, void* stream,
    bool pooled_fp8 = false);

bool verifier_init_collapse_agx(strata::core::Verifier* self,
                                const std::vector<strata::core::SessionState*>& slots,
                                int64_t gdn0, int64_t n_gdn_stage,
                                int64_t qsa0, int64_t n_qsa_stage,
                                int64_t gdn_floats, int64_t gdn_conv_off,
                                float* tail_snap_b, int64_t n_qsa_all, int64_t ts_floats,
                                const std::vector<const float*>& qsa_gammas,
                                void* stream, int device, std::string& err);
bool verifier_collapse_ready_agx(const strata::core::Verifier* self) noexcept;
bool verifier_batch_meta_collapsed_agx(const strata::core::Verifier* self) noexcept;
void verifier_set_batch_meta_collapsed_agx(strata::core::Verifier* self, bool on) noexcept;
bool verifier_use_collapsed_batch_key_agx(const strata::core::Verifier* self,
                                          const std::vector<strata::core::SessionState*>& slots,
                                          const int* rows, int S,
                                          bool g_batch_self_commit, bool batch_handoff_on,
                                          bool ple_ready, bool ple_batch_kv) noexcept;
bool verifier_stage_collapse_meta_agx(strata::core::Verifier* self,
                                      const std::vector<strata::core::SessionState*>& slots,
                                      const int* rows, int S, int cap_S, int hbase,
                                      void* stream, std::string& err);
bool verifier_upload_commit_meta_agx(strata::core::Verifier* self,
                                     const int* rows, int S, int hbase,
                                     void* stream, std::string& err,
                                     const int* keep = nullptr);
const strata::kernels::BatchStepMeta* verifier_collapse_step_meta_ptr_agx(const strata::core::Verifier* self) noexcept;
const strata::kernels::BatchCommitMeta* verifier_collapse_commit_meta_ptr_agx(const strata::core::Verifier* self) noexcept;
const strata::kernels::SlotGdnPtrs* verifier_collapse_gdn_table_agx(const strata::core::Verifier* self) noexcept;
const strata::kernels::SlotQsaPtrs* verifier_collapse_qsa_table_agx(const strata::core::Verifier* self) noexcept;
float* const* verifier_collapse_ple_hist_agx(const strata::core::Verifier* self) noexcept;
const float* const* verifier_collapse_qsa_gammas_agx(const strata::core::Verifier* self) noexcept;
int verifier_collapse_n_slots_agx(const strata::core::Verifier* self) noexcept;
int64_t verifier_collapse_gdn0_agx(const strata::core::Verifier* self) noexcept;
int64_t verifier_collapse_n_gdn_stage_agx(const strata::core::Verifier* self) noexcept;
int64_t verifier_collapse_qsa0_agx(const strata::core::Verifier* self) noexcept;
int64_t verifier_collapse_n_qsa_stage_agx(const strata::core::Verifier* self) noexcept;
bool verifier_retire_graph_agx(strata::core::Verifier* self, void* exec0, void* exec1, void* exec2,
                               void* stream, std::string& err);
bool verifier_drain_retired_graphs_agx(strata::core::Verifier* self, bool wait_one, std::string& err);
bool verifier_collapse_has_retired_agx(const strata::core::Verifier* self) noexcept;

// ---- 5. Zero-DRAM Split-Head BM=64 Top-64 & DIST_TOPK Sampler (B-08) ----
bool sampler_dist_split_supported_agx(int split_rows0, int split_rows1,
                                      const strata::kernels::SamplerSlotRow* rows, int n_rows,
                                      int& nb0_out, int& nb1_out, int& k_stride_out, void* stream);
bool sampler_dist_split_part_slots_agx(const float* logits_half, int half_rows, int vocab_offset,
                                       int full_n_vocab,
                                       const strata::kernels::SamplerSlotRow* rows_dev, int n_rows,
                                       int k_stride, int nb_half, void* cand_half, void* stream);
bool sampler_dist_split_merge_slots_agx(const void* cand0, int nb0, const void* cand1, int nb1,
                                        int k_stride, int full_n_vocab,
                                        const strata::kernels::SamplerSlotRow* rows_dev,
                                        int n_rows, int* out, void* stream,
                                        void* merged_topk_out);
bool sampler_dist_split_merge_spec_agx(const void* cand0, int nb0, const void* cand1, int nb1,
                                       int k_stride, int full_n_vocab,
                                       const strata::kernels::SamplerParams& p, int n_tokens,
                                       const int32_t* dtok, const int32_t* qbuf, int n_q,
                                       bool augmented, int* out, void* stream);
bool sampler_full_topk_slots_for_test_agx(const float* logits_full, int full_n_vocab,
                                          const strata::kernels::SamplerSlotRow* rows_host,
                                          int n_rows, int k_stride, int* out,
                                          void* merged_topk_out, void* stream);
bool dense_bm64_topk64_prepare_agx(int ggml_type, int n_in, int half_rows, int max_t);
bool dense_bm64_topk64_ready_agx(int ggml_type, int n_in, int half_rows, int T);
bool dense_bm64_topk64_mmvq_agx(int ggml_type, const void* w, const void* xq, void* cand_half,
                                uint32_t* nf_half, int n_in, int half_rows, int vocab_offset,
                                int T, int k_stride, void* stream, int full_n_vocab,
                                const strata::kernels::Topk64PenaltyTable* pen_table,
                                int pen_row_offset);

// ---- 6. NativeHead Zero-DRAM / DIST_TOPK Host Orchestration (B-08) ----
bool native_head_supports_zero_dram_topk(const strata::core::NativeHead& head) noexcept;
bool native_head_prepare_zero_dram_topk(const strata::core::NativeHead& head, int max_t);
bool native_head_stage_zero_dram_penalties(const strata::core::NativeHead& head,
                                           const strata::kernels::SamplerParams* params_host,
                                           const int32_t* const* hist_host_ptrs,
                                           const int* hist_lens, int T, void* stream0);
bool native_head_stage_zero_dram_penalties_from_dev_hist(
    const strata::core::NativeHead& head, const strata::kernels::SamplerParams& sp,
    const int32_t* dev0_hist, int hist_len, int T, void* stream0);
bool native_head_try_verify_split_zero_dram(const strata::core::NativeHead& head, const void* xq,
                                            void* xil, float* head_logits_dev0, int h0, int HT,
                                            bool use_il, void* arg_scratch0, int32_t* m_out_row,
                                            uint32_t* m_nf_row, void* stream0, bool skip_argmax,
                                            bool zero_dram_topk, bool* zero_dram_used);
bool native_head_sample_split_dist_topk_slots(
    const strata::core::NativeHead& head, const float* head_logits_dev0, int T,
    const strata::kernels::SamplerSlotRow* rows_host, int n_rows, const int32_t* host_hist,
    const int32_t* dev0_hist_base, int hist_stride, int32_t* out_dev, void* stream0,
    void* merged_topk_out);
bool native_head_sample_split_dist_topk_uniform(
    const strata::core::NativeHead& head, const float* head_logits_dev0, int T,
    const int32_t* dev0_hist, int hist_len, const strata::kernels::SamplerParams& p,
    int32_t* out_dev, void* stream0, void* merged_topk_out);
bool native_head_sample_split_dist_topk_spec(
    const strata::core::NativeHead& head, const float* head_logits_dev0, int T,
    const strata::kernels::SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q,
    bool augmented, int32_t* out_dev, void* stream0);

// ---- 7. 310/310 Zero-Tax Static LoRA (A-16, GDN V-head perm fix t = (v%R)*HK + v/R) ----
bool lora_load_agx(const std::string& spec, const strata::kernels::LoraGeometrySpec& geo,
                   std::string& summary, std::string& err);
bool lora_has_single_pass_agx() noexcept;
int64_t lora_n_layers_agx() noexcept;
bool lora_static_merge_q8_on();
bool lora_static_merge_promote_q8_on();
bool lora_fast_bf16_on();
bool lora_host_matrix_view(int64_t layer, strata::kernels::LoopTarget target, int in_dim,
                           int out_dim, const float** a_out, const float** b_eff_out,
                           int* rank_out);
void lora_mark_premerged(int dev, int64_t layer, strata::kernels::LoopTarget target,
                         const void* dev_ptr);
void lora_clear_premerged_device(int dev);
bool lora_prepare_stage_agx(int64_t layer_lo, int64_t layer_hi,
                            const strata::kernels::LoraWeightTargetDesc* targets,
                            size_t n_targets, std::string& err);
bool lora_stage_has_online_hooks(int64_t layer_lo, int64_t layer_hi);
bool lora_any_online_hooks();
bool try_lora_add_agx(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                      strata::kernels::LoopTarget target, int n_tok, void* stream);
void lora_add_bf16_agx(const uint16_t* x_bf16, int x_ld, float* y, int y_ld, int pass,
                       int64_t layer, strata::kernels::LoopTarget target, int n_tok, void* stream);
void lora_add_pair_agx(const float* x, int x_ld, float* y0, int y0_ld, float* y1, int y1_ld,
                       int pass, int64_t layer, strata::kernels::LoopTarget t0,
                       strata::kernels::LoopTarget t1, int n_tok, void* stream);
void lora_add_pair_f16_agx(const uint16_t* x_f16, int x_ld, float* y0, int y0_ld, float* y1,
                           int y1_ld, int pass, int64_t layer, strata::kernels::LoopTarget t0,
                           strata::kernels::LoopTarget t1, int n_tok, void* stream);
bool lora_a_pair_precompute_agx(const float* x, int x_ld, int pass, int64_t layer,
                                strata::kernels::LoopTarget t0, strata::kernels::LoopTarget t1,
                                int n_tok, void* stream);
void lora_b_from_tmp_agx(float* y, int y_ld, int pass, int64_t layer,
                         strata::kernels::LoopTarget target, int slot, int n_tok, void* stream);
void lora_add_bf16_out_agx(const float* x, int x_ld, uint16_t* y_bf16, int y_ld, int pass,
                           int64_t layer, strata::kernels::LoopTarget target, int n_tok,
                           void* stream);
void lora_add_pair_bf16_out_agx(const float* x, int x_ld, uint16_t* y0_bf16, int y0_ld,
                                uint16_t* y1_bf16, int y1_ld, int pass, int64_t layer,
                                strata::kernels::LoopTarget t0, strata::kernels::LoopTarget t1,
                                int n_tok, void* stream);
void lora_static_merge_q8_launch(uint8_t* q8_data, const uint16_t* bf16_src,
                                 uint16_t* bf16_mut, const float* a, const float* b_eff,
                                 int in_dim, int out_dim, int rank, void* stream);
void lora_static_merge_bf16_launch(uint16_t* bf16_data, const float* a, const float* b_eff,
                                   int in_dim, int out_dim, int rank, void* stream);

// ---- 8. Layer & Verifier Core Sidecar Helpers ----
void layer_qsa_release_agx(strata::core::QsaState* s);
void verifier_on_init_agx(strata::core::Verifier* self, int64_t lb, int64_t le,
                          const strata::core::WeightTable* wt, int device, std::string& err);
void verifier_ple_vram_ensure_init_agx(strata::core::Verifier* self,
                                       strata::kernels::PleTable* table,
                                       const strata::kernels::PleConsts* consts,
                                       int device, int max_t);
bool verifier_ple_vram_active_agx(strata::core::Verifier* self);
bool verifier_ple_vram_stage_rows_agx(strata::core::Verifier* self, const uint32_t* ple_rows, int n_tok);
bool verifier_try_ple_vram_gather_agx(strata::core::Verifier* self, const uint32_t* row_ids,
                                      int64_t n_total_rows, float* out_fp32, void* stream);
void verifier_ple_vram_maybe_promote_agx(strata::core::Verifier* self, void* stream);
void verifier_on_capture_boundary_agx(strata::core::Verifier* self);

// ---- 9. Graph Coalesce / Pending Deferred Commit / Async Sampler / Batch Doorbell ----
bool verifier_coalesce_save_enabled_agx() noexcept;
bool verifier_can_collapse_piggyback_agx(const strata::core::Verifier* self, bool collapsed) noexcept;
void verifier_set_deferred_exec_scope_agx(strata::core::Verifier* self, bool active,
                                          bool collapse_head_commit) noexcept;
bool verifier_in_deferred_exec_scope_agx(const strata::core::Verifier* self) noexcept;
bool verifier_in_collapse_head_commit_agx(const strata::core::Verifier* self) noexcept;
bool verifier_has_pending_dcommit_agx(const strata::core::Verifier* self) noexcept;
bool verifier_pending_dcommit_overlaps_agx(const strata::core::Verifier* self,
                                           const int* rows, int S) noexcept;
bool verifier_queue_pending_dcommit_agx(strata::core::Verifier* self, const int* rows, int S,
                                        int hbase, const int* keep, const std::vector<int>& dkey,
                                        std::string& err);
bool verifier_take_pending_dcommit_agx(strata::core::Verifier* self, std::vector<int>& dkey_out,
                                       void* stream, std::string& err);
bool verifier_stage_piggyback_commit_meta_agx(strata::core::Verifier* self, void* stream,
                                              std::string& err);

void verifier_set_sample_want_async_agx(strata::core::Verifier* self, bool want) noexcept;
bool verifier_sample_want_async_agx(const strata::core::Verifier* self) noexcept;
void verifier_set_sample_pending_agx(strata::core::Verifier* self, bool pending) noexcept;
bool verifier_sample_pending_agx(const strata::core::Verifier* self) noexcept;
bool verifier_record_sample_event_agx(strata::core::Verifier* self, void* stream,
                                      std::string& err) noexcept;
void verifier_set_sampling_agx(strata::core::Verifier* self, bool active) noexcept;
bool verifier_is_sampling_agx(const strata::core::Verifier* self) noexcept;
int verifier_poll_sample_event_agx(strata::core::Verifier* self, std::string& err) noexcept;

void verifier_set_batch_doorbell_agx(strata::core::Verifier* self, bool active,
                                     uint32_t seq_want) noexcept;
bool verifier_batch_doorbell_active_agx(const strata::core::Verifier* self) noexcept;
uint32_t verifier_batch_seq_want_agx(const strata::core::Verifier* self) noexcept;
bool verifier_zero_dram_topk_rec_agx(const strata::core::Verifier* self) noexcept;
void verifier_set_zero_dram_topk_rec_agx(strata::core::Verifier* self, bool on) noexcept;
bool verifier_last_batch_zero_dram_agx(const strata::core::Verifier* self) noexcept;
void verifier_set_last_batch_zero_dram_agx(strata::core::Verifier* self, bool on) noexcept;
bool verifier_last_run_zero_dram_topk_agx(const strata::core::Verifier* self) noexcept;
void verifier_set_last_run_zero_dram_topk_agx(strata::core::Verifier* self, bool on) noexcept;
bool verifier_can_use_batch_zero_dram_topk_agx(
    const strata::core::Verifier* self, const strata::core::NativeHead* head,
    const int* rows, int S, int cap_S,
    const std::vector<strata::kernels::SamplerParams>& slot_sp,
    const std::vector<float*>& slot_bias_dev,
    bool head_sampling, bool need_logits) noexcept;
bool verifier_stage_batch_zero_dram_penalties_agx(
    const strata::core::NativeHead* head, const int* rows, int S, const int32_t* tokens,
    size_t n_slots,
    const std::vector<strata::kernels::SamplerParams>& slot_sp,
    const std::vector<std::vector<int32_t>>& slot_tail,
    void* stream0, std::string& err);

}  // namespace strata::agx::decode
