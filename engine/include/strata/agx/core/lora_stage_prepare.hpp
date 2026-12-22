// include/strata/core/lora_stage_prepare.hpp - Shared idempotent single-pass LoRA stage preparation helper.
//
// Called from BOTH Prefill::init() (BEFORE WeightTable::pack_l2_persist() so static-merged BF16 weights
// ssm_alpha/ssm_beta/ffn_gate_inp land merged inside l2_slab_ and refresh their exact BootCrc entries)
// and Verifier::init() (idempotent fast-return when Prefill::init() already prepared the stage).
// Pure C++20 header with zero CUDA header dependencies so host unit tests can verify target collection directly.
#pragma once

#include "strata/core/weights.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

#if defined(STRATA_Q4_OPT) && defined(STRATA_WITH_LOOP) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)

/// Collect all Q8_0 and pure-BF16 static-merge candidate descriptors for stage `[lb, le)`.
/// `find_weight` must map `const std::string& name -> const WeightRef*` (e.g. `WeightTable::find`).
template <typename FindFn>
inline void collect_stage_lora_targets(FindFn&& find_weight, int64_t lb, int64_t le,
                                       std::vector<strata::kernels::LoraWeightTargetDesc>& out) {
    using LT = strata::kernels::LoopTarget;
    struct TargetNameSpec {
        LT tgt;
        const char* suffix;
        bool allow_bf16_only;
    };
    static constexpr TargetNameSpec kStaticTargets[] = {
        {LT::kGdnQkv,  ".attn_qkv.weight",         false},
        {LT::kGdnZ,    ".attn_gate.weight",        false},
        {LT::kGdnA,    ".ssm_alpha.weight",        true},
        {LT::kGdnB,    ".ssm_beta.weight",         true},
        {LT::kGdnOut,  ".ssm_out.weight",          false},
        {LT::kQsaQ,    ".attn_q.weight",           false},
        {LT::kQsaK,    ".attn_k.weight",           false},
        {LT::kQsaV,    ".attn_v.weight",           false},
        {LT::kQsaO,    ".attn_output.weight",      false},
        {LT::kMoeGate, ".ffn_gate_inp.weight",     true},
        {LT::kShGate,  ".ffn_gate_shexp.weight",   false},
        {LT::kShUp,    ".ffn_up_shexp.weight",     false},
        {LT::kShDown,  ".ffn_down_shexp.weight",   false},
    };
    if (lb < 0 || le <= lb) return;
    out.reserve(out.size() + static_cast<size_t>(le - lb) * 10u);
    for (int64_t l = lb; l < le; ++l) {
        const std::string pfx = "blk." + std::to_string(l);
        for (const auto& ts : kStaticTargets) {
            const WeightRef* w = find_weight(pfx + ts.suffix);
            if (w == nullptr || w->ne0 <= 0 || w->ne1 <= 0) continue;

            if (w->native_data != nullptr && w->native_type == 8) {
                strata::kernels::LoraWeightTargetDesc d{};
                d.layer = l;
                d.target = ts.tgt;
                d.native_q8_data = const_cast<void*>(w->native_data);
                d.native_bytes = w->native_bytes;
                d.in_dim = static_cast<int>(w->ne0);
                d.out_dim = static_cast<int>(w->ne1);
                // Zero double-quant for BF16-in-file projections served as Q8_0 (attn_k / attn_v, #4741).
                if (!w->quantized() && w->kind == WeightKind::Bf16InF32 && w->resident &&
                    w->data != nullptr && w->q8_scale == nullptr) {
                    d.bf16_data = w->data;
                    d.bf16_mut_data = const_cast<void*>(w->data);
                }
                out.push_back(d);
            } else if (ts.allow_bf16_only && w->native_data == nullptr && w->hc_q8 == nullptr &&
                       !w->quantized() && w->kind == WeightKind::Bf16InF32 && w->resident &&
                       w->data != nullptr && w->q8_scale == nullptr) {
                // Pure BF16 in-place static merge (ssm_alpha, ssm_beta, ffn_gate_inp: ~57 dB SQNR, 0% tax).
                strata::kernels::LoraWeightTargetDesc d{};
                d.layer = l;
                d.target = ts.tgt;
                d.native_q8_data = nullptr;
                d.native_bytes = w->bytes;
                d.bf16_data = w->data;
                d.bf16_mut_data = const_cast<void*>(w->data);
                d.in_dim = static_cast<int>(w->ne0);
                d.out_dim = static_cast<int>(w->ne1);
                out.push_back(d);
            }
        }
    }
}

/// Idempotent per-stage single-pass LoRA preparation (static Q8_0 + BF16 merge and stage-sharded online upload).
inline bool prepare_stage_single_pass_lora(const WeightTable& wt, int64_t lb, int64_t le, std::string& err) {
    if (!strata::kernels::loop_adapter().has_single_pass_lora()) return true;
    const bool do_merge = strata::kernels::loop_lora_static_merge_q8_enabled();
    const bool do_bf16 = strata::kernels::loop_lora_fast_bf16_enabled();
    if (!do_merge && !do_bf16) return true;
    std::vector<strata::kernels::LoraWeightTargetDesc> descs;
    if (do_merge) {
        collect_stage_lora_targets([&wt](const std::string& name) { return wt.find(name); }, lb, le, descs);
    }
    return strata::kernels::loop_lora_prepare_stage(lb, le, descs.data(), descs.size(), err);
}

#endif

}  // namespace strata::core
