// include/strata/agx/core/loop_adapter_lora_ext.hpp - Zero-Tax Static LoRA declarations (A-16).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

struct LoraGeometrySpec {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int64_t hc = 0;
    int64_t qsa_interval = 4;
    int64_t expected_in[14] = {};
    int64_t expected_out[14] = {};
    std::vector<uint8_t> is_qsa;
    bool validate_geometry = false;
};

struct LoraWeightTargetDesc {
    int64_t layer = -1;
    LoopTarget target = LoopTarget::kCount;
    void* native_q8_data = nullptr;
    uint64_t native_bytes = 0;
    const void* bf16_data = nullptr;
    void* bf16_mut_data = nullptr;
    int in_dim = 0;
    int out_dim = 0;
};

bool loop_lora_static_merge_q8_enabled();
bool loop_lora_static_merge_promote_q8_enabled();
bool loop_lora_fast_bf16_enabled();
bool loop_lora_host_matrix_view(int64_t layer, LoopTarget target, int in_dim, int out_dim,
                                const float** a_out, const float** b_eff_out, int* rank_out);
void loop_lora_mark_premerged(int dev, int64_t layer, LoopTarget target, const void* dev_ptr);
void loop_lora_clear_premerged_device(int dev);
bool loop_lora_prepare_stage(int64_t layer_lo, int64_t layer_hi,
                             const LoraWeightTargetDesc* targets, size_t n_targets,
                             std::string& err);
bool loop_lora_stage_has_online_hooks(int64_t layer_lo, int64_t layer_hi);
bool loop_lora_any_online_hooks();
void loop_lora_add_bf16(const uint16_t* x_bf16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                        LoopTarget target, int n_tok, void* stream);
void loop_lora_add_pair(const float* x, int x_ld, float* y0, int y0_ld, float* y1, int y1_ld,
                        int pass, int64_t layer, LoopTarget t0, LoopTarget t1, int n_tok, void* stream);
void loop_lora_add_pair_f16(const uint16_t* x_f16, int x_ld, float* y0, int y0_ld, float* y1, int y1_ld,
                            int pass, int64_t layer, LoopTarget t0, LoopTarget t1, int n_tok, void* stream);
bool loop_lora_a_pair_precompute(const float* x, int x_ld, int pass, int64_t layer,
                                 LoopTarget t0, LoopTarget t1, int n_tok, void* stream);
void loop_lora_b_from_tmp(float* y, int y_ld, int pass, int64_t layer,
                          LoopTarget target, int slot, int n_tok, void* stream);
void loop_lora_add_bf16_out(const float* x, int x_ld, uint16_t* y_bf16, int y_ld, int pass, int64_t layer,
                            LoopTarget target, int n_tok, void* stream);
void loop_lora_add_pair_bf16_out(const float* x, int x_ld, uint16_t* y0_bf16, int y0_ld, uint16_t* y1_bf16, int y1_ld,
                                 int pass, int64_t layer, LoopTarget t0, LoopTarget t1, int n_tok, void* stream);

}  // namespace strata::kernels
