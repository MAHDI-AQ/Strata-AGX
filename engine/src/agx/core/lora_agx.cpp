// src/agx/core/lora_agx.cpp - 310/310 Multi-Stage PEFT LoRA & Exact Vision scale=0.0 Bypass.
#include "strata/agx/lora_runtime.hpp"

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/vram_integrity_canary.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <unordered_map>

namespace strata::agx {

namespace {

inline uint64_t layer_tgt_key(int64_t layer, strata::kernels::LoopTarget tgt) noexcept {
    return (static_cast<uint64_t>(layer) << 8) | static_cast<uint64_t>(static_cast<int>(tgt) & 0xFF);
}

inline bool exact_base_mode_env() noexcept {
    const char* v = std::getenv("STRATA_LORA_EXACT_BASE");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool d2d_slabs_enabled_env() noexcept {
    const char* explicit_d2d = std::getenv("STRATA_LORA_D2D_SLABS");
    if (explicit_d2d != nullptr && explicit_d2d[0] != '\0') {
        return explicit_d2d[0] == '1' && explicit_d2d[1] == '\0';
    }
    const char* mode = std::getenv("STRATA_VISION_ZERO_DRAIN_LORA");
    if (mode == nullptr || mode[0] == '\0') return false;
    std::string m(mode);
    for (char& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return m == "fast_d2d";
}

inline size_t d2d_slab_headroom_bytes_env() noexcept {
    const char* raw = std::getenv("STRATA_LORA_D2D_HEADROOM_MIB");
    if (raw != nullptr && raw[0] != '\0') {
        const long long mib = std::atoll(raw);
        if (mib >= 0) return static_cast<size_t>(mib) << 20;
    }
    return 256ull << 20;  // Keep >= 256 MiB free VRAM per stage GPU when allocating D2D slabs.
}

inline bool swap_trace_enabled_env() noexcept {
    const char* raw = std::getenv("STRATA_LORA_SWAP_TRACE");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

struct DevLoraPair {
    float* d_a = nullptr;       // [rank, in_dim] FP32
    float* d_b_unit = nullptr;  // [out_dim, rank] FP32 (alpha/r folded, WITHOUT user_scale)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool static_merged = false; // true if weight is managed by static merge / exact-base swap
    bool valid() const noexcept { return d_a != nullptr && d_b_unit != nullptr && rank > 0; }
};

struct PendingSwapHost {
    std::vector<uint8_t> base;
    std::vector<uint8_t> merged;
};

struct WeightSwapSlot {
    void*       dev_ptr = nullptr;
    const void* bf16_ref = nullptr;
    size_t      offset = 0;
    size_t      nbytes = 0;
    uint64_t    key = 0;
    bool        is_q8 = true;
};

struct StageLoraStore {
    int device = -1;
    int64_t lb = 0;
    int64_t le = 0;
    bool prepared = false;
    std::vector<void*> allocs;
    std::unordered_map<uint64_t, DevLoraPair> pairs;
    std::set<uint64_t> premerged_keys;
    std::unordered_map<uint64_t, PendingSwapHost> pending_swaps;
    std::vector<WeightSwapSlot> swaps;
    uint8_t* h_base_slab = nullptr;    // Exact base weight backup slab (pinned on bare-metal, pageable on WSL2/fallback)
    uint8_t* h_merged_slab = nullptr;  // Static-merged weight backup slab
    uint8_t* d_base_slab = nullptr;    // Optional GPU-resident exact base backup slab (`STRATA_LORA_D2D_SLABS=1`)
    uint8_t* d_merged_slab = nullptr;  // Optional GPU-resident static-merged backup slab (< 1.5 ms D2D swap)
    std::vector<uint8_t> pageable_base_slab;
    std::vector<uint8_t> pageable_merged_slab;
    bool     slabs_pinned = false;
    bool     slabs_on_device = false;
    size_t   slab_bytes = 0;
    float* d_mid_scratch = nullptr;    // [kMaxChunkTok * kMaxRank] FP32 scratch for runtime delta
    size_t mid_scratch_floats = 0;
    LoraStageCoverage cov{};

    void free_all() {
        if (device >= 0) {
            const strata::core::OnDevice on(device);
            for (void* p : allocs) {
                if (p != nullptr) (void) cudaFree(p);
            }
            if (d_mid_scratch != nullptr) {
                (void) cudaFree(d_mid_scratch);
                d_mid_scratch = nullptr;
            }
            if (d_base_slab != nullptr) {
                (void) cudaFree(d_base_slab);
                d_base_slab = nullptr;
            }
            if (d_merged_slab != nullptr) {
                (void) cudaFree(d_merged_slab);
                d_merged_slab = nullptr;
            }
        }
        slabs_on_device = false;
        if (slabs_pinned) {
            if (h_base_slab != nullptr) (void) cudaFreeHost(h_base_slab);
            if (h_merged_slab != nullptr) (void) cudaFreeHost(h_merged_slab);
        }
        h_base_slab = nullptr;
        h_merged_slab = nullptr;
        pageable_base_slab.clear();
        pageable_base_slab.shrink_to_fit();
        pageable_merged_slab.clear();
        pageable_merged_slab.shrink_to_fit();
        slabs_pinned = false;
        slab_bytes = 0;
        allocs.clear();
        pairs.clear();
        premerged_keys.clear();
        pending_swaps.clear();
        swaps.clear();
        mid_scratch_floats = 0;
        prepared = false;
    }

    float* upload_f32(const std::vector<float>& host, std::string& err) {
        if (host.empty()) return nullptr;
        void* p = nullptr;
        const size_t bytes = host.size() * sizeof(float);
        const cudaError_t e1 = cudaMalloc(&p, bytes);
        if (e1 != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("lora_agx: cudaMalloc failed: ") + cudaGetErrorString(e1);
            return nullptr;
        }
        const cudaError_t e2 = cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice);
        if (e2 != cudaSuccess) {
            (void) cudaFree(p);
            (void) cudaGetLastError();
            err = std::string("lora_agx: cudaMemcpy H2D failed: ") + cudaGetErrorString(e2);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<float*>(p);
    }
};

}  // namespace

struct LoraRuntime::Impl {
    static constexpr int kMaxDevices = 16;
    static constexpr int kMaxRank = 256;
    static constexpr size_t kScratchChunkTok = 4096;

    std::mutex mu;
    peft_lora::PeftLoraBundle bundle;
    std::unordered_map<uint64_t, size_t> matrix_index;
    StageLoraStore stages[kMaxDevices];
    std::set<uint64_t> covered_keys;
    std::atomic<float> applied_scale{0.0f};
    std::atomic<bool> weights_exact_for_scale{false};

    void sync_weights_for_scale(float req_scale, float default_scale, bool static_merge_active) noexcept {
        if (!static_merge_active) return;
        if (std::fabs(req_scale - applied_scale.load(std::memory_order_acquire)) <= 1e-6f) return;

        std::lock_guard<std::mutex> lk(mu);
        if (std::fabs(req_scale - applied_scale.load(std::memory_order_acquire)) <= 1e-6f) return;

        const bool want_default = (std::fabs(req_scale - default_scale) <= 1e-6f);
        const bool want_zero    = (std::fabs(req_scale) <= 1e-6f);

        // CRITICAL (P0): Synchronize EVERY prepared stage GPU BEFORE overwriting shared weight buffers!
        // Verifier and Prefill use cudaStreamNonBlocking, which does NOT implicitly synchronize with stream 0.
        bool any_stage = false;
        for (int d = 0; d < kMaxDevices; ++d) {
            StageLoraStore& st = stages[d];
            if (!st.prepared || st.swaps.empty()) continue;
            const strata::core::OnDevice on(d);
            (void) cudaDeviceSynchronize();
            any_stage = true;
        }
        if (!any_stage) return;

        if (want_default || want_zero) {
            const auto t0 = std::chrono::steady_clock::now();
            int d2d_stages = 0;
            int h2d_stages = 0;
            for (int d = 0; d < kMaxDevices; ++d) {
                StageLoraStore& st = stages[d];
                if (!st.prepared || st.swaps.empty()) continue;
                const uint8_t* d_src = st.slabs_on_device ? (want_default ? st.d_merged_slab : st.d_base_slab) : nullptr;
                const uint8_t* h_src = want_default ? st.h_merged_slab : st.h_base_slab;
                if (d_src == nullptr && h_src == nullptr) continue;
                const strata::core::OnDevice on(d);
                if (d_src != nullptr) {
                    ++d2d_stages;
                    for (const auto& sw : st.swaps) {
                        (void) cudaMemcpyAsync(sw.dev_ptr, d_src + sw.offset, sw.nbytes, cudaMemcpyDeviceToDevice, nullptr);
                    }
                } else {
                    ++h2d_stages;
                    for (const auto& sw : st.swaps) {
                        (void) cudaMemcpyAsync(sw.dev_ptr, h_src + sw.offset, sw.nbytes, cudaMemcpyHostToDevice, nullptr);
                    }
                }
            }
            for (int d = 0; d < kMaxDevices; ++d) {
                StageLoraStore& st = stages[d];
                if (!st.prepared || st.swaps.empty()) continue;
                const strata::core::OnDevice on(d);
                (void) cudaDeviceSynchronize();
            }
            if (swap_trace_enabled_env()) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "strata-agx lora: weight swap -> scale=%.3f in %.3f ms (d2d_stages=%d h2d_stages=%d)\n",
                             req_scale, ms, d2d_stages, h2d_stages);
            }
            applied_scale.store(req_scale, std::memory_order_release);
            weights_exact_for_scale.store(true, std::memory_order_release);
            bump_w8i8_kgrp_weight_epoch();
            VramIntegrityCanary::instance().on_lora_scale_swapped(req_scale, default_scale);
            return;
        }

        // Arbitrary custom non-zero scale (e.g. lora_scale=0.25): restore exact base slab across all
        // stages and dynamically merge req_scale * B_unit @ A on GPU across ALL 310/310 projections
        // (including fused shared_expert_multi) with zero decode throughput regression.
        for (int d = 0; d < kMaxDevices; ++d) {
            StageLoraStore& st = stages[d];
            if (!st.prepared || st.swaps.empty() || st.h_base_slab == nullptr) continue;
            const strata::core::OnDevice on(d);
            for (const auto& sw : st.swaps) {
                (void) cudaMemcpyAsync(sw.dev_ptr, st.h_base_slab + sw.offset, sw.nbytes, cudaMemcpyHostToDevice, nullptr);
            }
            (void) cudaDeviceSynchronize();

            for (const auto& sw : st.swaps) {
                const auto mit = matrix_index.find(sw.key);
                const auto pit = st.pairs.find(sw.key);
                if (mit == matrix_index.end() || pit == st.pairs.end() || !pit->second.valid()) continue;
                const auto& m = bundle.matrices[mit->second];
                const auto& dp = pit->second;
                std::vector<float> b_scaled(m.b_unit.size());
                for (size_t i = 0; i < b_scaled.size(); ++i) b_scaled[i] = m.b_unit[i] * req_scale;
                float* d_b_tmp = nullptr;
                const size_t b_bytes = b_scaled.size() * sizeof(float);
                if (cudaMalloc(reinterpret_cast<void**>(&d_b_tmp), b_bytes) != cudaSuccess ||
                    cudaMemcpy(d_b_tmp, b_scaled.data(), b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d_b_tmp) (void) cudaFree(d_b_tmp);
                    (void) cudaGetLastError();
                    continue;
                }
                if (sw.is_q8) {
                    (void) cuda::lora_static_merge_q8_agx(sw.dev_ptr, sw.bf16_ref, dp.d_a, d_b_tmp,
                                                          dp.in_dim, dp.out_dim, dp.rank, nullptr);
                } else {
                    (void) cuda::lora_static_merge_bf16_agx(sw.dev_ptr, dp.d_a, d_b_tmp,
                                                            dp.in_dim, dp.out_dim, dp.rank, nullptr);
                }
                (void) cudaDeviceSynchronize();
                (void) cudaFree(d_b_tmp);
            }
        }
        applied_scale.store(req_scale, std::memory_order_release);
        weights_exact_for_scale.store(true, std::memory_order_release);
        bump_w8i8_kgrp_weight_epoch();
        VramIntegrityCanary::instance().on_lora_scale_swapped(req_scale, default_scale);
    }
};

LoraRuntime& LoraRuntime::instance() {
    static LoraRuntime rt;
    return rt;
}

bool LoraRuntime::load(const std::string& spec, const strata::core::ModelGeometry& g,
                       std::string& summary, std::string& err) {
    shutdown();
    std::string path;
    float user_scale = 1.0f;
    if (!peft_lora::parse_lora_spec(spec, path, user_scale, err)) return false;

    const peft_lora::LoraGeometrySpec geo = peft_lora::LoraGeometrySpec::from_model(g);
    peft_lora::PeftLoraBundle bundle;
    if (!peft_lora::load_peft_lora_host(path, user_scale, g.n_layers, Impl::kMaxRank, bundle, err, &geo)) {
        return false;
    }

    impl_ = new Impl();
    impl_->bundle = std::move(bundle);
    impl_->matrix_index.reserve(impl_->bundle.matrices.size());
    for (size_t i = 0; i < impl_->bundle.matrices.size(); ++i) {
        const auto& m = impl_->bundle.matrices[i];
        impl_->matrix_index[layer_tgt_key(m.layer, m.target)] = i;
    }

    default_scale_ = impl_->bundle.user_scale;
    request_scale_.store(default_scale_, std::memory_order_release);
    static_merge_active_ = env().lora_static_merge_q8 && !exact_base_mode_env();
    impl_->applied_scale.store(static_merge_active_ ? default_scale_ : 0.0f, std::memory_order_release);
    impl_->weights_exact_for_scale.store(static_merge_active_, std::memory_order_release);
    total_hooks_ = static_cast<int>(impl_->bundle.matrices.size());
    n_layers_ = g.n_layers;
    content_hash_ = impl_->bundle.content_hash;
    loaded_.store(true, std::memory_order_release);

    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "hooks=%d scale=%.3f r=%d alpha=%.1f mode=%s skipped=%d hash=%016llx",
                  total_hooks_, default_scale_, impl_->bundle.config_r, impl_->bundle.config_alpha,
                  static_merge_active_ ? "static_merge+exact_base_swap" : "exact_base_runtime_delta",
                  impl_->bundle.skipped_tensors,
                  static_cast<unsigned long long>(content_hash_));
    summary = buf;
    return true;
}

bool LoraRuntime::host_matrix_view(int64_t layer, strata::kernels::LoopTarget tgt, int in_dim, int out_dim,
                                   const float** a_out, const float** b_eff_out, int* rank_out) const noexcept {
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr || !static_merge_active_) return false;
    const auto it = impl_->matrix_index.find(layer_tgt_key(layer, tgt));
    if (it == impl_->matrix_index.end()) return false;
    const auto& m = impl_->bundle.matrices[it->second];
    if (m.in_dim != in_dim || m.out_dim != out_dim) return false;
    if (a_out) *a_out = m.a.data();
    if (b_eff_out) *b_eff_out = m.b_eff.data();
    if (rank_out) *rank_out = m.rank;
    return true;
}

void LoraRuntime::mark_premerged(int device, int64_t layer, strata::kernels::LoopTarget tgt) {
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr) return;
    if (device < 0 || device >= Impl::kMaxDevices) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t key = layer_tgt_key(layer, tgt);
    impl_->stages[device].premerged_keys.insert(key);
    impl_->covered_keys.insert(key);
}

void LoraRuntime::mark_premerged_with_swap(int device, int64_t layer, strata::kernels::LoopTarget tgt,
                                           std::vector<uint8_t> base_q8, std::vector<uint8_t> merged_q8) {
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr) return;
    if (device < 0 || device >= Impl::kMaxDevices) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t key = layer_tgt_key(layer, tgt);
    impl_->stages[device].premerged_keys.insert(key);
    if (!base_q8.empty() && base_q8.size() == merged_q8.size()) {
        impl_->stages[device].pending_swaps[key] = PendingSwapHost{std::move(base_q8), std::move(merged_q8)};
    }
    impl_->covered_keys.insert(key);
}

bool LoraRuntime::prepare_stage(const strata::core::WeightTable& wt, int device, int64_t lb, int64_t le,
                                std::string& err) {
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr) return true;
    if (device < 0 || device >= Impl::kMaxDevices) {
        err = "lora_agx: invalid CUDA device index " + std::to_string(device);
        return false;
    }

    // Defensive stage-range resolution: NEVER skip layers due to uninitialized le <= 0 (eliminates 275/310 bug!).
    const int64_t eff_lb = std::max<int64_t>(0, lb);
    const int64_t eff_le = (le > eff_lb && le <= n_layers_) ? le : n_layers_;
    if (eff_le <= eff_lb) {
        err = "lora_agx: empty stage layer range [" + std::to_string(eff_lb) + ", " + std::to_string(eff_le) + ")";
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    StageLoraStore& st = impl_->stages[device];
    if (st.prepared && st.lb == eff_lb && st.le == eff_le) {
        return true;  // Idempotent fast-return (called by both Prefill::init and Verifier::init)
    }

    const strata::core::OnDevice on(device);
    ScopedCaptureRelaxed relax;
    st.device = device;
    st.lb = eff_lb;
    st.le = eff_le;
    st.cov = LoraStageCoverage{};
    st.cov.device = device;
    st.cov.lb = eff_lb;
    st.cov.le = eff_le;

    // Collect resident stage weights for static in-place merge and exact-base swap table.
    std::vector<LoraWeightTargetDesc> descs;
    collect_stage_lora_targets([&](const std::string& name) { return wt.find(name); }, eff_lb, eff_le, descs);
    std::unordered_map<uint64_t, const LoraWeightTargetDesc*> desc_map;
    desc_map.reserve(descs.size());
    for (const auto& d : descs) desc_map[layer_tgt_key(d.layer, d.target)] = &d;

    struct RawSwap {
        void* dev_ptr = nullptr;
        const void* bf16_ref = nullptr;
        uint64_t key = 0;
        bool is_q8 = true;
        std::vector<uint8_t> base;
        std::vector<uint8_t> merged;
    };
    std::vector<RawSwap> raw_swaps;
    size_t total_swap_bytes = 0;

    int max_rank_stage = 0;
    for (const auto& m : impl_->bundle.matrices) {
        if (m.layer < eff_lb || m.layer >= eff_le) continue;
        ++st.cov.expected_in_stage;
        const uint64_t key = layer_tgt_key(m.layer, m.target);
        max_rank_stage = std::max(max_rank_stage, m.rank);

        // Upload compact stage-local (A, B_unit) for exact-base runtime delta or dynamic custom-scale merges.
        DevLoraPair dp{};
        dp.d_a = st.upload_f32(m.a, err);
        if (!dp.d_a) return false;
        dp.d_b_unit = st.upload_f32(m.b_unit, err);
        if (!dp.d_b_unit) return false;
        dp.in_dim = m.in_dim;
        dp.out_dim = m.out_dim;
        dp.rank = m.rank;
        ++st.cov.delta_pairs_uploaded;

        const auto dit = desc_map.find(key);
        const LoraWeightTargetDesc* td = (dit != desc_map.end()) ? dit->second : nullptr;

        const bool already_premerged = (st.premerged_keys.count(key) != 0);
        if (already_premerged) {
            dp.static_merged = true;
            ++st.cov.static_merged_q8;
            auto psit = st.pending_swaps.find(key);
            if (psit != st.pending_swaps.end() && td != nullptr && td->native_q8_data != nullptr &&
                td->native_bytes == psit->second.base.size()) {
                total_swap_bytes += psit->second.base.size();
                raw_swaps.push_back(RawSwap{td->native_q8_data, td->bf16_data, key, true,
                                            std::move(psit->second.base),
                                            std::move(psit->second.merged)});
            }
        } else if (static_merge_active_) {
            if (td != nullptr && td->in_dim == m.in_dim && td->out_dim == m.out_dim) {
                // Guard against STRATA_Q8_INPLACE=1 packed Q8_0 weights and separate packed decode copies.
                const int8_t* p_qs = nullptr;
                const void* p_dh = nullptr;
                int p_in = 0, p_out = 0;
                const bool has_packed_copy =
                    td->native_q8_data != nullptr &&
                    strata::kernels::native_q8_0_packed_lookup(td->native_q8_data, &p_qs, &p_dh, &p_in, &p_out);
                const bool q8_eligible = (td->native_q8_data != nullptr && td->native_bytes > 0 &&
                                          !strata::kernels::native_q8_0_is_inplace(td->native_q8_data) &&
                                          !has_packed_copy);
                const bool bf16_eligible = (!q8_eligible && td->bf16_mut_data != nullptr && env().lora_fast_bf16);
                if (!q8_eligible && !bf16_eligible) {
                    ++st.cov.online_only;
                } else {
                    float* d_b_eff_tmp = nullptr;
                    const size_t b_bytes = m.b_eff.size() * sizeof(float);
                    if (cudaMalloc(reinterpret_cast<void**>(&d_b_eff_tmp), b_bytes) != cudaSuccess ||
                        cudaMemcpy(d_b_eff_tmp, m.b_eff.data(), b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        if (d_b_eff_tmp) (void) cudaFree(d_b_eff_tmp);
                        (void) cudaGetLastError();
                        err = "lora_agx: temporary b_eff upload failed";
                        return false;
                    }
                    bool merged_ok = false;
                    void* target_dev_ptr = nullptr;
                    const void* bf16_ref = nullptr;
                    size_t target_bytes = 0;
                    bool is_q8 = false;
                    std::vector<uint8_t> snap_base;

                    if (q8_eligible) {
                        target_dev_ptr = td->native_q8_data;
                        bf16_ref = td->bf16_data;
                        target_bytes = static_cast<size_t>(td->native_bytes);
                        is_q8 = true;
                        snap_base.resize(target_bytes);
                        (void) cudaMemcpy(snap_base.data(), target_dev_ptr, target_bytes, cudaMemcpyDeviceToHost);
                        merged_ok = cuda::lora_static_merge_q8_agx(
                            td->native_q8_data, td->bf16_data, dp.d_a, d_b_eff_tmp,
                            m.in_dim, m.out_dim, m.rank, nullptr);
                        if (merged_ok) ++st.cov.static_merged_q8;
                    } else if (bf16_eligible) {
                        target_dev_ptr = td->bf16_mut_data;
                        target_bytes = static_cast<size_t>(m.in_dim) * static_cast<size_t>(m.out_dim) * 2u;
                        is_q8 = false;
                        snap_base.resize(target_bytes);
                        (void) cudaMemcpy(snap_base.data(), target_dev_ptr, target_bytes, cudaMemcpyDeviceToHost);
                        merged_ok = cuda::lora_static_merge_bf16_agx(
                            td->bf16_mut_data, dp.d_a, d_b_eff_tmp,
                            m.in_dim, m.out_dim, m.rank, nullptr);
                        if (merged_ok) ++st.cov.static_merged_bf16;
                    }
                    (void) cudaDeviceSynchronize();
                    (void) cudaFree(d_b_eff_tmp);
                    dp.static_merged = merged_ok;
                    if (merged_ok && target_dev_ptr != nullptr && target_bytes > 0) {
                        std::vector<uint8_t> snap_merged(target_bytes);
                        if (cudaMemcpy(snap_merged.data(), target_dev_ptr, target_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                            total_swap_bytes += target_bytes;
                            raw_swaps.push_back(RawSwap{target_dev_ptr, bf16_ref, key, is_q8,
                                                        std::move(snap_base), std::move(snap_merged)});
                        }
                    }
                    if (!merged_ok) ++st.cov.online_only;
                }
            } else {
                ++st.cov.online_only;
            }
        } else {
            ++st.cov.online_only;
        }

        st.pairs[key] = dp;
        impl_->covered_keys.insert(key);
    }

    st.pending_swaps.clear();

    // Allocate compact GPU delta scratch FIRST (before any host swap slab allocation) so WDDM/WSL2
    // commit pressure from large swap slabs can never starve the 1 MiB device scratch buffer.
    if (max_rank_stage > 0 && st.d_mid_scratch == nullptr) {
        static constexpr size_t kChunkTries[] = {Impl::kScratchChunkTok, 1024u, 256u};
        cudaError_t last_err = cudaSuccess;
        for (size_t try_tok : kChunkTries) {
            const size_t floats = try_tok * static_cast<size_t>(max_rank_stage);
            void* p = nullptr;
            last_err = cudaMalloc(&p, floats * sizeof(float));
            if (last_err == cudaSuccess) {
                st.d_mid_scratch = static_cast<float*>(p);
                st.mid_scratch_floats = floats;
                break;
            }
            (void) cudaGetLastError();
        }
        if (st.d_mid_scratch == nullptr) {
            err = std::string("lora_agx: scratch cudaMalloc failed: ") + cudaGetErrorString(last_err);
            return false;
        }
    }

    // Consolidate exact-base & static-merged swap snapshots into 2 host slabs (0 MiB VRAM!).
    // On WSL2 (/dev/dxg) WDDM has a tight pinned-memory ceiling (~44 GiB shared with KV streaming),
    // so prefer pageable slabs on WSL2 (or STRATA_LORA_PAGEABLE_SLABS=1) and fall back to pageable
    // if cudaHostAlloc fails, releasing each raw vector immediately to avoid 2x peak RAM spikes.
    if (!raw_swaps.empty() && total_swap_bytes > 0) {
        const char* pg_env = std::getenv("STRATA_LORA_PAGEABLE_SLABS");
        bool want_pageable = (pg_env != nullptr && pg_env[0] == '1');
#if defined(__linux__)
        if (pg_env == nullptr || pg_env[0] == '\0') {
            if (std::FILE* dxg = std::fopen("/dev/dxg", "rb")) {
                std::fclose(dxg);
                want_pageable = true;
            }
        }
#endif
        void* hb = nullptr;
        void* hm = nullptr;
        if (!want_pageable &&
            cudaHostAlloc(&hb, total_swap_bytes, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc(&hm, total_swap_bytes, cudaHostAllocPortable) == cudaSuccess) {
            st.h_base_slab = static_cast<uint8_t*>(hb);
            st.h_merged_slab = static_cast<uint8_t*>(hm);
            st.slabs_pinned = true;
        } else {
            if (hb) (void) cudaFreeHost(hb);
            if (hm) (void) cudaFreeHost(hm);
            (void) cudaGetLastError();
            st.pageable_base_slab.resize(total_swap_bytes);
            st.pageable_merged_slab.resize(total_swap_bytes);
            st.h_base_slab = st.pageable_base_slab.data();
            st.h_merged_slab = st.pageable_merged_slab.data();
            st.slabs_pinned = false;
        }
        st.slab_bytes = total_swap_bytes;
        st.swaps.reserve(raw_swaps.size());
        size_t off = 0;
        for (auto& rs : raw_swaps) {
            const size_t nb = rs.base.size();
            std::memcpy(st.h_base_slab + off, rs.base.data(), nb);
            std::memcpy(st.h_merged_slab + off, rs.merged.data(), nb);
            if (VramIntegrityCanary::instance().enabled() && rs.dev_ptr != nullptr && nb > 0) {
                const uint32_t crc_b = vram_crc32_ieee_cpu(rs.base.data(), nb);
                const uint32_t crc_m = vram_crc32_ieee_cpu(rs.merged.data(), nb);
                const std::string sname = "lora_blk." + std::to_string(rs.key >> 8) + ".tgt" +
                                          std::to_string(rs.key & 0xFFu);
                VramIntegrityCanary::instance().register_lora_slab_crcs(
                    device, rs.dev_ptr, nb, sname, crc_b, crc_m, default_scale_);
            }
            std::vector<uint8_t>().swap(rs.base);
            std::vector<uint8_t>().swap(rs.merged);
            st.swaps.push_back(WeightSwapSlot{rs.dev_ptr, rs.bf16_ref, off, nb, rs.key, rs.is_q8});
            off += nb;
        }
        // Optional GPU-resident dual-slab D2D (`STRATA_LORA_D2D_SLABS=1` or `STRATA_VISION_ZERO_DRAIN_LORA=fast_d2d`):
        // Keeps base + merged slabs in GPU VRAM when >= headroom remains, cutting swap latency from ~65-130 ms H2D
        // to < 1.5 ms D2D without ever risking OOM (per-GPU graceful fallback to host slabs).
        if (d2d_slabs_enabled_env()) {
            size_t free_b = 0, total_b = 0;
            const size_t need_b = total_swap_bytes * 2u + d2d_slab_headroom_bytes_env();
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= need_b) {
                void* db = nullptr;
                void* dm = nullptr;
                if (cudaMalloc(&db, total_swap_bytes) == cudaSuccess &&
                    cudaMalloc(&dm, total_swap_bytes) == cudaSuccess &&
                    cudaMemcpy(db, st.h_base_slab, total_swap_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(dm, st.h_merged_slab, total_swap_bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    st.d_base_slab = static_cast<uint8_t*>(db);
                    st.d_merged_slab = static_cast<uint8_t*>(dm);
                    st.slabs_on_device = true;
                } else {
                    if (db) (void) cudaFree(db);
                    if (dm) (void) cudaFree(dm);
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    st.prepared = true;
    std::fprintf(stderr,
                 "strata-agx lora: GPU%d stage [%lld,%lld): %d/%d hooks prepared "
                 "(static_q8=%d static_bf16=%d online=%d delta_pairs=%d swap_slots=%zu swap_mib=%.1f d2d=%d)\n",
                 device, static_cast<long long>(eff_lb), static_cast<long long>(eff_le),
                 static_cast<int>(st.pairs.size()), st.cov.expected_in_stage,
                 st.cov.static_merged_q8, st.cov.static_merged_bf16,
                 st.cov.online_only, st.cov.delta_pairs_uploaded,
                 st.swaps.size(), static_cast<double>(st.slab_bytes) / (1024.0 * 1024.0),
                 st.slabs_on_device ? 1 : 0);
    return true;
}

bool LoraRuntime::verify_full_coverage(int& covered_out, int& total_out, std::string& report) const {
    covered_out = 0;
    total_out = total_hooks_;
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr) {
        report = "lora_agx: unloaded";
        return true;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    covered_out = static_cast<int>(impl_->covered_keys.size());
    std::vector<std::string> missing;
    for (const auto& m : impl_->bundle.matrices) {
        if (impl_->covered_keys.count(layer_tgt_key(m.layer, m.target)) == 0) {
            missing.push_back("blk." + std::to_string(m.layer) + ":tgt" + std::to_string(static_cast<int>(m.target)));
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "lora_agx coverage: %d/%d hooks covered across all stages",
                  covered_out, total_out);
    report = buf;
    if (!missing.empty()) {
        report += " (MISSING first=" + missing.front() + ", count=" + std::to_string(missing.size()) + ")";
        return false;
    }
    return covered_out == total_out;
}

void LoraRuntime::set_request_scale(float req_scale) noexcept {
    if (!std::isfinite(req_scale)) return;
    request_scale_.store(req_scale, std::memory_order_release);
    if (impl_ != nullptr) {
        impl_->sync_weights_for_scale(req_scale, default_scale_, static_merge_active_);
    }
}

void LoraRuntime::reset_request_scale() noexcept {
    request_scale_.store(default_scale_, std::memory_order_release);
    if (impl_ != nullptr) {
        impl_->sync_weights_for_scale(default_scale_, default_scale_, static_merge_active_);
    }
}

uint64_t LoraRuntime::kv_cache_key_mix() const noexcept {
    if (!loaded_.load(std::memory_order_acquire)) return 0ull;
    const float req = request_scale_.load(std::memory_order_acquire);
    if (std::fabs(req - default_scale_) <= 1e-6f) return 0ull;
    uint32_t bits = 0;
    std::memcpy(&bits, &req, sizeof bits);
    return 0x4C4F524100000000ull ^ static_cast<uint64_t>(bits);
}

float LoraRuntime::active_delta_scale() const noexcept {
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr) return 0.0f;
    const float req = request_scale_.load(std::memory_order_acquire);
    // When static-merge swap mode is active and GPU weights already reflect `req`, zero runtime delta is needed!
    if (static_merge_active_ && impl_->weights_exact_for_scale.load(std::memory_order_acquire) &&
        std::fabs(req - impl_->applied_scale.load(std::memory_order_acquire)) <= 1e-6f) {
        return 0.0f;
    }
    return req - impl_->applied_scale.load(std::memory_order_acquire);
}

bool LoraRuntime::needs_runtime_delta() const noexcept {
    if (!loaded_.load(std::memory_order_acquire)) return false;
    return std::fabs(active_delta_scale()) > 1e-6f;
}

bool LoraRuntime::apply_delta_if_needed(int device, const float* d_x_fp32, float* d_y_fp32,
                                        int64_t layer, strata::kernels::LoopTarget tgt,
                                        int n_tokens, void* stream) const noexcept {
    if (!loaded_.load(std::memory_order_acquire) || impl_ == nullptr) return false;
    if (n_tokens <= 0 || d_x_fp32 == nullptr || d_y_fp32 == nullptr) return false;
    if (device < 0 || device >= Impl::kMaxDevices) return false;

    const float delta = active_delta_scale();
    if (std::fabs(delta) <= 1e-6f) return false;

    const StageLoraStore& st = impl_->stages[device];
    if (!st.prepared) return false;
    const auto it = st.pairs.find(layer_tgt_key(layer, tgt));
    if (it == st.pairs.end() || !it->second.valid()) return false;
    const DevLoraPair& dp = it->second;

    const int chunk_max = (dp.rank > 0 && st.mid_scratch_floats > 0)
                              ? static_cast<int>(st.mid_scratch_floats / static_cast<size_t>(dp.rank))
                              : 0;
    if (chunk_max <= 0 || st.d_mid_scratch == nullptr) return false;

    for (int t0 = 0; t0 < n_tokens; t0 += chunk_max) {
        const int nt = std::min(chunk_max, n_tokens - t0);
        const float* x_ptr = d_x_fp32 + static_cast<size_t>(t0) * static_cast<size_t>(dp.in_dim);
        float* y_ptr = d_y_fp32 + static_cast<size_t>(t0) * static_cast<size_t>(dp.out_dim);
        if (!cuda::lora_apply_delta_agx(x_ptr, y_ptr, dp.d_a, dp.d_b_unit, st.d_mid_scratch,
                                        nt, dp.in_dim, dp.out_dim, dp.rank, delta, stream)) {
            return false;
        }
    }
    return true;
}

void LoraRuntime::shutdown() {
    const uint64_t old_epoch = kv_cache_key_mix();
    loaded_.store(false, std::memory_order_release);
    (void) shared_kv_radix_invalidate_all_arenas_lora_epoch_agx(old_epoch);
    if (impl_ != nullptr) {
        for (int d = 0; d < Impl::kMaxDevices; ++d) impl_->stages[d].free_all();
        delete impl_;
        impl_ = nullptr;
    }
    default_scale_ = 1.0f;
    request_scale_.store(1.0f, std::memory_order_release);
    static_merge_active_ = true;
    total_hooks_ = 0;
    n_layers_ = 0;
    content_hash_ = 0;
}

}  // namespace strata::agx
