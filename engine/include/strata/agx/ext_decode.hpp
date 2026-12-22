// include/strata/agx/ext_decode.hpp - Lane B opaque sidecar state & TLS-cached registry.
//
// Keeps upstream headers (verify.hpp, layer.hpp, native_head.hpp, weights.hpp, ngram.hpp) and
// shared ext_state.hpp completely free of Lane B member-field scatter. Every instance's extension
// is created lazily on first AGX access and deterministically torn down via on_*_destroy() hooks.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::core {
class Verifier;
struct QsaState;
class NativeHead;
class WeightTable;
}  // namespace strata::core

namespace strata::kernels {
class PleTable;
class PleVramCache;
struct BatchStepMeta;
struct BatchCommitMeta;
struct SlotGdnPtrs;
struct SlotQsaPtrs;
struct InGraphZeroDesc;
struct Topk64PenaltyTable;
}  // namespace strata::kernels

namespace strata::agx::decode {

/// Lock-free hot-path (TLS-cached) registry mapping upstream object pointers to sidecar state.
/// Safe against pointer reuse across destroy/create via a monotonic epoch counter.
template <typename Owner, typename Ext>
class SidecarRegistry {
public:
    Ext& get_or_create(const Owner* key) {
        thread_local uint64_t tl_epoch = 0;
        thread_local const Owner* tl_key = nullptr;
        thread_local Ext* tl_val = nullptr;
        const uint64_t ep = epoch_.load(std::memory_order_acquire);
        if (tl_epoch == ep && tl_key == key && tl_val != nullptr) return *tl_val;
        std::lock_guard<std::mutex> lk(mu_);
        auto& slot = map_[key];
        if (!slot) slot = std::make_unique<Ext>();
        Ext* ptr = slot.get();
        tl_epoch = epoch_.load(std::memory_order_acquire);
        tl_key = key;
        tl_val = ptr;
        return *ptr;
    }

    Ext* find(const Owner* key) {
        thread_local uint64_t tl_epoch = 0;
        thread_local const Owner* tl_key = nullptr;
        thread_local Ext* tl_val = nullptr;
        const uint64_t ep = epoch_.load(std::memory_order_acquire);
        if (tl_epoch == ep && tl_key == key) return tl_val;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        Ext* ptr = (it != map_.end()) ? it->second.get() : nullptr;
        tl_epoch = epoch_.load(std::memory_order_acquire);
        tl_key = key;
        tl_val = ptr;
        return ptr;
    }

    void erase(const Owner* key) {
        std::unique_ptr<Ext> dead;
        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
            auto it = map_.find(key);
            if (it != map_.end()) {
                dead = std::move(it->second);
                map_.erase(it);
            }
        }
        // Destroy outside lock to avoid lock inversion on CUDA/PleTable teardown.
    }

private:
    std::mutex mu_;
    std::unordered_map<const Owner*, std::unique_ptr<Ext>> map_;
    std::atomic<uint64_t> epoch_{1};
};

/// Lane B sidecar state attached to strata::core::Verifier.
struct VerifierDecodeExt {
    // Zero-DRAM split-head Top-64 state (B-08)
    bool zero_dram_topk_rec = false;
    bool last_batch_zero_dram = false;
    bool prelaunched_zero_dram = false;
    bool last_run_zero_dram_topk = false;

    // 4 GiB Hot VRAM PLE Cache handle (A-15)
    std::unique_ptr<strata::kernels::PleVramCache> ple_vram_cache;
    uint32_t* d_ple_row_ids = nullptr;
    uint32_t* h_ple_row_ids = nullptr;
    uint32_t* m_ple_row_ids = nullptr;
    size_t d_ple_row_ids_cap = 0;
    bool ple_vram_init_tried = false;

    // Decode handoff pow2-scaled BF16 / Q8_0 (B-09)
    int dec_handoff_mode = 0;
    uint64_t* d_handoff_pub_seq = nullptr;
    uint64_t* d_handoff_wait_seq = nullptr;

    // Graph coalesce, GDN ping-pong & QSA slot resolve (B-13)
    bool lora_stage_prepared = false;
    bool gdn_pingpong_active = false;
    int gdn_pingpong_layers = 0;
    float* d_gdn_pp_state_pool = nullptr;
    float* d_gdn_pp_conv_pool = nullptr;
    int32_t* d_gdn_pp_parity_pool = nullptr;
    int64_t gdn_pp_ssm_elems = 0;
    int64_t gdn_pp_conv_elems = 0;
    int64_t gdn_pp_layer_stride = 0;
    std::vector<uint8_t> slot_gdn_cur_buf;
    std::vector<float*> slot_gdn_state_alt;
    std::vector<float*> slot_gdn_conv_alt;
    std::vector<int32_t*> slot_gdn_parity;
    std::vector<const float*> slot_gdn_state_base;

    strata::kernels::BatchStepMeta* h_step_meta_ring = nullptr;
    strata::kernels::BatchStepMeta* d_step_meta_ring = nullptr;
    strata::kernels::BatchStepMeta* d_batch_step_meta = nullptr;
    strata::kernels::BatchCommitMeta* h_commit_meta_ring = nullptr;
    strata::kernels::BatchCommitMeta* d_commit_meta_ring = nullptr;
    strata::kernels::BatchCommitMeta* d_commit_meta = nullptr;
    strata::kernels::SlotGdnPtrs* d_slot_gdn_table = nullptr;
    strata::kernels::SlotQsaPtrs* d_slot_qsa_table = nullptr;
    float** d_slot_ple_hist = nullptr;
    const float** d_qsa_gammas = nullptr;
    std::vector<strata::kernels::SlotQsaPtrs> h_slot_qsa_table;
    int n_slots_table = 0;
    int64_t gdn0_stage = 0;
    int64_t n_gdn_stage = 0;
    int64_t qsa0_stage = 0;
    int64_t n_qsa_stage = 0;
    bool batch_meta_collapsed = false;
    uint32_t meta_ring_cursor = 0;
    uint32_t cmeta_ring_cursor = 0;

    // Async graph retirement ring (prevents stream-sync stalls during eviction under collapse).
    // Opaque handles avoid pulling <cuda_runtime.h> into ext_decode.hpp.
    struct RetiredGraphEntry {
        void* ev = nullptr;
        void* exec[3] = {nullptr, nullptr, nullptr};
        int n_exec = 0;
    };
    std::deque<RetiredGraphEntry> retired_graphs;
    void* retire_stream = nullptr;

    strata::kernels::InGraphZeroDesc* h_zero_desc = nullptr;
    strata::kernels::InGraphZeroDesc* d_zero_desc = nullptr;
    uint32_t* d_zero_epoch_done = nullptr;
    bool last_zero_desc_empty = true;

    // QSA GVR / Frontier-Zero scratch (B-16)
    void* d_gvr_hdr = nullptr;
    uint64_t* d_gvr_cand_k64 = nullptr;
    int32_t* d_gvr_prev_blocks = nullptr;
    size_t d_gvr_prev_slots = 0;

    // Graph coalesce, pending deferred commit piggyback, async sampler, batch doorbell
    bool capture_deferred_exec = false;
    bool capture_collapse_head_commit = false;
    bool pending_dcommit = false;
    std::vector<int> pending_dcommit_dkey;
    strata::kernels::BatchCommitMeta* pending_dcommit_meta = nullptr;
    void* ev_sample = nullptr;
    bool sample_want_async = false;
    bool sample_pending = false;
    bool b_sampling = false;
    bool b_doorbell_active = false;
    uint32_t b_seq_want = 1;

    int device = -1;
    ~VerifierDecodeExt();
};

/// Lane B sidecar state attached to strata::core::QsaState.
struct LayerQsaDecodeExt {
    bool frontier_boot_zeroed = false;
    int64_t dirty_hwm = 0;
    int64_t clean_hwm = 0;
    bool idx_pooled_fp16 = false;
    bool idx_pooled_fp8 = false;
    uint8_t* host_base = nullptr;
    uint64_t host_bytes = 0;
    bool host_registered = false;
};

/// Lane B sidecar state attached to strata::core::NativeHead (Zero-DRAM Top-64 + DIST_TOPK).
struct NativeHeadDecodeExt {
    int device = -1;
    int peer_device = -1;
    bool peer_host_bounce = false;
    uint8_t* h_xq = nullptr;
    uint8_t* h_meta_buf = nullptr;
    size_t h_xq_bytes = 0;
    size_t h_meta_bytes = 0;

    // Distributed split-head Top-64 & Zero-DRAM penalty staging buffers
    void* cand0_dev = nullptr;
    void* cand1_peer = nullptr;
    void* cand1_dev0 = nullptr;
    void* rows_dev0 = nullptr;
    void* rows_peer = nullptr;
    int32_t* hist_dev0 = nullptr;
    int32_t* hist_peer = nullptr;
    int32_t* h_hist_pin = nullptr;
    uint32_t* zd_nf0 = nullptr;
    uint32_t* zd_nf1_peer = nullptr;
    strata::kernels::Topk64PenaltyTable* h_pen_table = nullptr;
    strata::kernels::Topk64PenaltyTable* d_pen_table0 = nullptr;
    strata::kernels::Topk64PenaltyTable* d_pen_table1 = nullptr;
    int dist_cap_rows = 0;
    int dist_cap_nb0 = 0;
    int dist_cap_nb1 = 0;
    size_t dist_cap_hist = 0;
    bool zero_dram_prepared = false;

    ~NativeHeadDecodeExt();
};

/// Lane B sidecar state attached to strata::core::WeightTable (STRATA_L2_PERSIST=1, B-02).
struct WeightTableDecodeExt {
    void* l2_slab = nullptr;
    size_t l2_bytes = 0;
    int l2_dev = -1;
    ~WeightTableDecodeExt();
};

// Process-wide Lane B sidecar registries (implemented in verify_agx.cpp / layer_agx.cpp / native_head_ple_agx.cpp).
VerifierDecodeExt& verifier_ext(const strata::core::Verifier* self);
VerifierDecodeExt* verifier_ext_if_present(const strata::core::Verifier* self);
void on_verifier_destroy(const strata::core::Verifier* self);

LayerQsaDecodeExt& layer_qsa_ext(const strata::core::QsaState* self);
LayerQsaDecodeExt* layer_qsa_ext_if_present(const strata::core::QsaState* self);
void on_layer_qsa_destroy(const strata::core::QsaState* self);

NativeHeadDecodeExt& native_head_ext(const strata::core::NativeHead* self);
NativeHeadDecodeExt* native_head_ext_if_present(const strata::core::NativeHead* self);
void on_native_head_destroy(const strata::core::NativeHead* self);

WeightTableDecodeExt& weight_table_ext(const strata::core::WeightTable* self);
WeightTableDecodeExt* weight_table_ext_if_present(const strata::core::WeightTable* self);
void on_weight_table_destroy(const strata::core::WeightTable* self);

}  // namespace strata::agx::decode
