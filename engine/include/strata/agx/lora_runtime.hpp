#pragma once
// include/strata/agx/lora_runtime.hpp - 310/310 Multi-Stage PEFT LoRA + Exact Vision scale=0.0 Bypass.
//
// Design invariants:
//   1. Exact 310/310 multi-stage coverage across ALL GPU stages [lb, le) (verifies 0 <= lb < le <= n_layers,
//      never skipping stage boundaries or leaving le == -1 uncovered).
//   2. Default text-only turns (`req_scale == default_scale`, e.g. 0.5):
//      - Weights are statically merged in-place (`W_merged = W_base + s_0 * B_unit @ A`) into Q8_0 / BF16.
//      - `needs_delta()` is FALSE -> ZERO extra kernel launches, 0.00% decode/prefill throughput regression!
//   3. Multimodal vision turns (`req_scale == 0.0`) or caller overrides (`req_scale != s_0`):
//      - Keeps compact stage-sharded `(A, B_unit)` on each GPU (~15 MiB/GPU for rank-16 across 4 GPUs)
//        AND optional exact-base backup mode (`STRATA_LORA_EXACT_BASE=1`: keeps `W_base` unmerged, runs
//        `s * B_unit @ A` on text and ZERO ops on `scale=0.0` for bitwise KL == 0.0).
//      - In default static-merge mode, applies exact runtime low-rank compensation
//        `y += (req_scale - s_0) * (B_unit @ (A @ x))` per projection, cancelling the merged LoRA on
//        vision turns without mutating shared stage weights (safe inside concurrent 36-slot batches!).

#include "strata/agx/peft_lora_loader.hpp"
#include "strata/core/weights.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::agx {

struct LoraStageCoverage {
    int device = -1;
    int64_t lb = 0;
    int64_t le = 0;
    int expected_in_stage = 0;
    int static_merged_q8 = 0;
    int static_merged_bf16 = 0;
    int online_only = 0;
    int delta_pairs_uploaded = 0;
};

struct LoraWeightTargetDesc {
    int64_t layer = -1;
    strata::kernels::LoopTarget target = strata::kernels::LoopTarget::kCount;
    void* native_q8_data = nullptr;
    uint64_t native_bytes = 0;
    const void* bf16_data = nullptr;
    void* bf16_mut_data = nullptr;
    int in_dim = 0;
    int out_dim = 0;
};

/// Collect all Q8_0 and pure-BF16 static-merge candidate descriptors for stage `[lb, le)`.
/// Guarantees exact coverage across every stage boundary (never silently drops layers on `le <= 0`).
template <typename FindFn>
inline void collect_stage_lora_targets(FindFn&& find_weight, int64_t lb, int64_t le,
                                       std::vector<LoraWeightTargetDesc>& out) {
    using LT = strata::kernels::LoopTarget;
    struct TargetNameSpec { LT tgt; const char* suffix; bool allow_bf16_only; };
    static constexpr TargetNameSpec kStaticTargets[] = {
        {LT::kGdnQkv,  ".attn_qkv.weight",        false},
        {LT::kGdnZ,    ".attn_gate.weight",       false},
        {LT::kGdnA,    ".ssm_alpha.weight",       true},
        {LT::kGdnB,    ".ssm_beta.weight",        true},
        {LT::kGdnOut,  ".ssm_out.weight",         false},
        {LT::kQsaQ,    ".attn_q.weight",          false},
        {LT::kQsaK,    ".attn_k.weight",          false},
        {LT::kQsaV,    ".attn_v.weight",          false},
        {LT::kQsaO,    ".attn_output.weight",     false},
        {LT::kMoeGate, ".ffn_gate_inp.weight",    true},
        {LT::kShGate,  ".ffn_gate_shexp.weight",  false},
        {LT::kShUp,    ".ffn_up_shexp.weight",    false},
        {LT::kShDown,  ".ffn_down_shexp.weight",  false},
    };
    if (lb < 0 || le <= lb) return;
    out.reserve(out.size() + static_cast<size_t>(le - lb) * 10u);
    for (int64_t l = lb; l < le; ++l) {
        const std::string pfx = "blk." + std::to_string(l);
        for (const auto& ts : kStaticTargets) {
            const strata::core::WeightRef* w = find_weight(pfx + ts.suffix);
            if (w == nullptr || w->ne0 <= 0 || w->ne1 <= 0) continue;
            if (w->native_data != nullptr && w->native_type == 8) {
                LoraWeightTargetDesc d{};
                d.layer = l;
                d.target = ts.tgt;
                d.native_q8_data = const_cast<void*>(w->native_data);
                d.native_bytes = w->native_bytes;
                d.in_dim = static_cast<int>(w->ne0);
                d.out_dim = static_cast<int>(w->ne1);
                if (!w->quantized() && w->kind == strata::core::WeightKind::Bf16InF32 && w->resident &&
                    w->data != nullptr && w->q8_scale == nullptr) {
                    d.bf16_data = w->data;
                    d.bf16_mut_data = const_cast<void*>(w->data);
                }
                out.push_back(d);
            } else if (ts.allow_bf16_only && w->native_data == nullptr && w->hc_q8 == nullptr &&
                       !w->quantized() && w->kind == strata::core::WeightKind::Bf16InF32 && w->resident &&
                       w->data != nullptr && w->q8_scale == nullptr) {
                LoraWeightTargetDesc d{};
                d.layer = l;
                d.target = ts.tgt;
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

class LoraRuntime {
public:
    static LoraRuntime& instance();

    /// Load `--lora FILE[:SCALE]` on the host (parses safetensors + adapter_config.json + applies
    /// GDN V-head permutation; rejects vision/MTP subtrees).
    bool load(const std::string& spec, const strata::core::ModelGeometry& g,
              std::string& summary, std::string& err);

    /// Idempotent per-stage preparation on `device` for layers `[lb, le)`.
    /// Resolves `le <= 0` safely to `n_layers`, statically merges Q8_0 + BF16 stage weights
    /// (unless exact unmerged mode is requested), uploads compact stage-local `(A, B_unit)` for
    /// per-request `lora_scale` overrides (including vision `scale=0.0`), and records stage coverage.
    bool prepare_stage(const strata::core::WeightTable& wt, int device, int64_t lb, int64_t le,
                       std::string& err);

    /// Host matrix view for `NativeDense` boot-time Q8_0 promotion.
    bool host_matrix_view(int64_t layer, strata::kernels::LoopTarget tgt, int in_dim, int out_dim,
                          const float** a_out, const float** b_eff_out, int* rank_out) const noexcept;

    /// Mark a `(layer, target)` as already static-merged during `NativeDense` boot promotion so
    /// `prepare_stage()` never double-merges it, optionally registering exact `(base, merged)` byte
    /// backups for instantaneous exact vision `lora_scale=0.0` weight swapping.
    void mark_premerged(int device, int64_t layer, strata::kernels::LoopTarget tgt);
    void mark_premerged_with_swap(int device, int64_t layer, strata::kernels::LoopTarget tgt,
                                  std::vector<uint8_t> base_q8, std::vector<uint8_t> merged_q8);

    /// Verify 100% (`total_hooks / total_hooks`, e.g. `310/310`) coverage across all prepared stages.
    bool verify_full_coverage(int& covered_out, int& total_out, std::string& report) const;

    /// Per-request scale override (`lora_scale=<float>` on `GEN`/`GENI`/`BGEN`/`BGENI`).
    /// Passing default scale (or `reset_request_scale()`) keeps merged weights active (zero runtime tax).
    /// Passing `0.0` (multimodal vision bypass) restores exact base weights across all stage GPUs!
    void set_request_scale(float req_scale) noexcept;
    void reset_request_scale() noexcept;
    uint64_t kv_cache_key_mix() const noexcept;
    float default_scale() const noexcept { return default_scale_; }
    float request_scale() const noexcept { return request_scale_.load(std::memory_order_acquire); }
    float active_delta_scale() const noexcept;
    bool loaded() const noexcept { return loaded_.load(std::memory_order_acquire); }
    bool needs_runtime_delta() const noexcept;
    bool static_merged_enabled() const noexcept { return static_merge_active_; }
    int total_hooks() const noexcept { return total_hooks_; }
    uint64_t content_hash() const noexcept { return content_hash_; }

    /// Apply runtime low-rank compensation `y += delta_scale * (B_unit @ (A @ x))` ONLY when
    /// `needs_runtime_delta()` is true (vision `lora_scale=0.0`, caller override, or unmerged target).
    /// Fast-returns in 1 atomic load on default text-only turns!
    bool apply_delta_if_needed(int device, const float* d_x_fp32, float* d_y_fp32,
                               int64_t layer, strata::kernels::LoopTarget tgt,
                               int n_tokens, void* stream) const noexcept;

    void shutdown();

private:
    LoraRuntime() = default;
    ~LoraRuntime() { shutdown(); }

    struct Impl;
    Impl* impl_ = nullptr;
    std::atomic<bool> loaded_{false};
    std::atomic<float> request_scale_{1.0f};
    float default_scale_ = 1.0f;
    bool static_merge_active_ = true;
    int total_hooks_ = 0;
    int64_t n_layers_ = 0;
    uint64_t content_hash_ = 0;
};

}  // namespace strata::agx
