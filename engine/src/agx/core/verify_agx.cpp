// src/agx/core/verify_agx.cpp - Lane B Verifier sidecar lifecycle, PLE VRAM cache & LoRA stage hook.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/ext_decode.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/graph_collapse.hpp"
#include "strata/agx/core/lora_stage_prepare.hpp"
#include "strata/agx/cuda/topk64_types.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::agx::decode {
namespace {

struct GdnPpSlotEntry {
    float* state = nullptr;
    float* state_alt = nullptr;
    float* conv_alt = nullptr;
    int32_t* parity = nullptr;
    int64_t n_layers = 0;
    int64_t ssm_elems = 0;
    int64_t conv_elems = 0;
    int64_t layer_stride = 0;
    uint8_t* host_cur_buf = nullptr;
    int device = -1;
};

std::mutex& gdn_pp_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const float*, GdnPpSlotEntry>& gdn_pp_slot_map() {
    static std::unordered_map<const float*, GdnPpSlotEntry> map;
    return map;
}

std::atomic<int> g_pp_active_slots{0};

void gdn_pingpong_free_and_unregister(VerifierDecodeExt& ext) {
    if (!ext.slot_gdn_state_base.empty()) {
        std::lock_guard<std::mutex> lk(gdn_pp_mu());
        auto& mp = gdn_pp_slot_map();
        for (const float* base : ext.slot_gdn_state_base) {
            if (base != nullptr && mp.erase(base) > 0) {
                g_pp_active_slots.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    for (float* alt : ext.slot_gdn_state_alt) {
        if (alt != nullptr) gdn_pingpong_unregister_slot_agx(alt);
    }
    ext.slot_gdn_state_base.clear();
    ext.slot_gdn_state_alt.clear();
    ext.slot_gdn_conv_alt.clear();
    ext.slot_gdn_parity.clear();
    ext.slot_gdn_cur_buf.clear();
    if (ext.d_gdn_pp_state_pool != nullptr || ext.d_gdn_pp_conv_pool != nullptr ||
        ext.d_gdn_pp_parity_pool != nullptr) {
        if (ext.device >= 0) {
            strata::core::OnDevice on_dev(ext.device);
            if (ext.d_gdn_pp_state_pool != nullptr) (void) cudaFree(ext.d_gdn_pp_state_pool);
            if (ext.d_gdn_pp_conv_pool != nullptr) (void) cudaFree(ext.d_gdn_pp_conv_pool);
            if (ext.d_gdn_pp_parity_pool != nullptr) (void) cudaFree(ext.d_gdn_pp_parity_pool);
        } else {
            if (ext.d_gdn_pp_state_pool != nullptr) (void) cudaFree(ext.d_gdn_pp_state_pool);
            if (ext.d_gdn_pp_conv_pool != nullptr) (void) cudaFree(ext.d_gdn_pp_conv_pool);
            if (ext.d_gdn_pp_parity_pool != nullptr) (void) cudaFree(ext.d_gdn_pp_parity_pool);
        }
        ext.d_gdn_pp_state_pool = nullptr;
        ext.d_gdn_pp_conv_pool = nullptr;
        ext.d_gdn_pp_parity_pool = nullptr;
    }
    ext.gdn_pingpong_active = false;
    ext.gdn_pingpong_layers = 0;
    ext.gdn_pp_ssm_elems = 0;
    ext.gdn_pp_conv_elems = 0;
    ext.gdn_pp_layer_stride = 0;
}

SidecarRegistry<strata::core::Verifier, VerifierDecodeExt>& verifier_registry() {
    static SidecarRegistry<strata::core::Verifier, VerifierDecodeExt> reg;
    return reg;
}

}  // namespace

VerifierDecodeExt::~VerifierDecodeExt() {
    if (ple_vram_cache) {
        ple_vram_cache->shutdown();
        ple_vram_cache.reset();
    }
    if (d_ple_row_ids != nullptr) { (void) cudaFree(d_ple_row_ids); d_ple_row_ids = nullptr; }
    if (h_ple_row_ids != nullptr) { (void) cudaFreeHost(h_ple_row_ids); h_ple_row_ids = nullptr; m_ple_row_ids = nullptr; }
    if (d_handoff_pub_seq != nullptr) { (void) cudaFree(d_handoff_pub_seq); d_handoff_pub_seq = nullptr; }
    if (d_handoff_wait_seq != nullptr) { (void) cudaFree(d_handoff_wait_seq); d_handoff_wait_seq = nullptr; }
    if (d_step_meta_ring != nullptr) { (void) cudaFree(d_step_meta_ring); d_step_meta_ring = nullptr; }
    if (d_batch_step_meta != nullptr) { (void) cudaFree(d_batch_step_meta); d_batch_step_meta = nullptr; }
    if (h_step_meta_ring != nullptr) { (void) cudaFreeHost(h_step_meta_ring); h_step_meta_ring = nullptr; }
    if (d_commit_meta_ring != nullptr) { (void) cudaFree(d_commit_meta_ring); d_commit_meta_ring = nullptr; }
    if (d_commit_meta != nullptr) { (void) cudaFree(d_commit_meta); d_commit_meta = nullptr; }
    if (h_commit_meta_ring != nullptr) { (void) cudaFreeHost(h_commit_meta_ring); h_commit_meta_ring = nullptr; }
    if (d_slot_gdn_table != nullptr) { (void) cudaFree(d_slot_gdn_table); d_slot_gdn_table = nullptr; }
    if (d_slot_qsa_table != nullptr) { (void) cudaFree(d_slot_qsa_table); d_slot_qsa_table = nullptr; }
    if (d_slot_ple_hist != nullptr) { (void) cudaFree(d_slot_ple_hist); d_slot_ple_hist = nullptr; }
    if (d_qsa_gammas != nullptr) { (void) cudaFree(d_qsa_gammas); d_qsa_gammas = nullptr; }
    for (auto& rg : retired_graphs) {
        for (int i = 0; i < rg.n_exec; ++i) {
            if (rg.exec[i] != nullptr) (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(rg.exec[i]));
        }
        if (rg.ev != nullptr) (void) cudaEventDestroy(static_cast<cudaEvent_t>(rg.ev));
    }
    retired_graphs.clear();
    if (d_zero_desc != nullptr) { (void) cudaFree(d_zero_desc); d_zero_desc = nullptr; }
    if (h_zero_desc != nullptr) { (void) cudaFreeHost(h_zero_desc); h_zero_desc = nullptr; }
    if (d_zero_epoch_done != nullptr) { (void) cudaFree(d_zero_epoch_done); d_zero_epoch_done = nullptr; }
    if (d_gvr_hdr != nullptr) { (void) cudaFree(d_gvr_hdr); d_gvr_hdr = nullptr; }
    if (d_gvr_cand_k64 != nullptr) { (void) cudaFree(d_gvr_cand_k64); d_gvr_cand_k64 = nullptr; }
    if (d_gvr_prev_blocks != nullptr) { (void) cudaFree(d_gvr_prev_blocks); d_gvr_prev_blocks = nullptr; }
    if (pending_dcommit_meta != nullptr) { delete pending_dcommit_meta; pending_dcommit_meta = nullptr; }
    if (ev_sample != nullptr) {
        if (device >= 0) {
            strata::core::OnDevice on_dev(device);
            (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ev_sample));
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_sample));
        } else {
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev_sample));
        }
        ev_sample = nullptr;
    }
    gdn_pingpong_free_and_unregister(*this);
}

VerifierDecodeExt& verifier_ext(const strata::core::Verifier* self) {
    return verifier_registry().get_or_create(self);
}

VerifierDecodeExt* verifier_ext_if_present(const strata::core::Verifier* self) {
    return verifier_registry().find(self);
}

void on_verifier_destroy(const strata::core::Verifier* self) {
    verifier_registry().erase(self);
}

void verifier_on_init_agx(strata::core::Verifier* self, int64_t lb, int64_t le,
                          const strata::core::WeightTable* wt, int device, std::string& err) {
    if (self == nullptr) return;
    VerifierDecodeExt& ext = verifier_ext(self);
    ext.device = device;
    ext.dec_handoff_mode = strata::agx::decode_env::dec_handoff_mode();
    if (wt != nullptr && !ext.lora_stage_prepared &&
        (strata::agx::decode_env::lora_static_merge_q8() || strata::agx::decode_env::lora_fast_bf16())) {
        const int64_t eff_le = (le < 0) ? lora_n_layers_agx() : le;
        std::vector<strata::kernels::LoraWeightTargetDesc> descs;
        strata::core::collect_stage_lora_targets(
            [wt](const std::string& name) { return wt->find(name); }, lb, eff_le, descs);
        std::string lerr;
        if (!descs.empty() && !lora_prepare_stage_agx(lb, eff_le, descs.data(), descs.size(), lerr)) {
            err = lerr;
            return;
        }
        ext.lora_stage_prepared = true;
    }
    if (wt != nullptr) {
        std::string l2e;
        (void) weight_table_pack_l2_persist(*const_cast<strata::core::WeightTable*>(wt), device, l2e);
    }
}

void verifier_ple_vram_ensure_init_agx(strata::core::Verifier* self,
                                       strata::kernels::PleTable* table,
                                       const strata::kernels::PleConsts* consts,
                                       int device, int max_t) {
    if (self == nullptr || table == nullptr || consts == nullptr) return;
    const uint64_t budget_mib = strata::agx::decode_env::ple_vram_cache_mib();
    if (budget_mib == 0) return;
    VerifierDecodeExt& ext = verifier_ext(self);
    if (ext.ple_vram_init_tried) return;
    ext.ple_vram_init_tried = true;
    const size_t cap_rows = static_cast<size_t>(std::max<int>(max_t, static_cast<int>(strata::kernels::kVerifyLongT))) *
                            static_cast<size_t>(strata::kernels::PLE_N_HEADS);
    const size_t bytes = cap_rows * sizeof(uint32_t);
    auto cache = std::make_unique<strata::kernels::PleVramCache>();
    std::string cerr;
    if (!cache->init(*table, device, budget_mib, *consts, cerr)) {
        std::fprintf(stderr, "strata-agx: PleVramCache disabled (%s)\n", cerr.c_str());
        return;
    }
    strata::core::OnDevice on_dev(device);
    if (cudaHostAlloc(reinterpret_cast<void**>(&ext.h_ple_row_ids), bytes,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&ext.m_ple_row_ids), ext.h_ple_row_ids, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        if (ext.h_ple_row_ids != nullptr) {
            (void) cudaFreeHost(ext.h_ple_row_ids);
            ext.h_ple_row_ids = nullptr;
            ext.m_ple_row_ids = nullptr;
        }
        cache->shutdown();
        std::fprintf(stderr, "strata-agx: PleVramCache disabled (mapped row_id staging alloc failed)\n");
        return;
    }
    std::memset(ext.h_ple_row_ids, 0, bytes);
    ext.d_ple_row_ids_cap = cap_rows;
    ext.ple_vram_cache = std::move(cache);
    std::fprintf(stderr,
                 "strata-agx: PleVramCache active on CUDA%d (%s, STRATA_PLE_VRAM_CACHE_MIB=%llu, log2_sets=%u, cap_rows=%llu, pool=%.1f MiB, tags=%.2f MiB)\n",
                 device,
                 ext.ple_vram_cache->format() == strata::kernels::PleVramFormat::BF16 ? "BF16" : "Q8_0",
                 static_cast<unsigned long long>(budget_mib),
                 ext.ple_vram_cache->log2_sets(),
                 static_cast<unsigned long long>(ext.ple_vram_cache->cached_capacity_rows()),
                 static_cast<double>(ext.ple_vram_cache->pool_bytes()) / 1048576.0,
                 static_cast<double>(ext.ple_vram_cache->tag_bytes()) / 1048576.0);
}

bool verifier_ple_vram_active_agx(strata::core::Verifier* self) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->ple_vram_cache && ext->ple_vram_cache->active() && ext->m_ple_row_ids != nullptr;
}

bool verifier_ple_vram_stage_rows_agx(strata::core::Verifier* self, const uint32_t* ple_rows, int n_tok) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->ple_vram_cache || !ext->ple_vram_cache->active() || ext->h_ple_row_ids == nullptr) {
        return false;
    }
    const size_t n_ids = static_cast<size_t>(n_tok) * static_cast<size_t>(strata::kernels::PLE_N_HEADS);
    if (n_ids > ext->d_ple_row_ids_cap || ple_rows == nullptr) return false;
    std::memcpy(ext->h_ple_row_ids, ple_rows, n_ids * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__x86_64__) && !defined(_MSC_VER)
    __asm__ __volatile__("sfence" ::: "memory");
#endif
    return true;
}

bool verifier_try_ple_vram_gather_agx(strata::core::Verifier* self, const uint32_t* row_ids,
                                      int64_t n_total_rows, float* out_fp32, void* stream) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->ple_vram_cache || !ext->ple_vram_cache->active()) return false;
    const uint32_t* src_ids = (row_ids != nullptr) ? row_ids : ext->m_ple_row_ids;
    if (src_ids == nullptr) return false;
    if (row_ids == nullptr && static_cast<size_t>(n_total_rows) > ext->d_ple_row_ids_cap) return false;
    const auto& dev = ext->ple_vram_cache->dev();
    ple_gather_hybrid_vram_uva_raw(
        src_ids, n_total_rows, dev.tag4, dev.vram_pool, dev.host_uva_ple,
        dev.miss_ring, dev.miss_head, dev.set_mask, dev.log2_sets, dev.n_rows,
        dev.rb_dev, dev.rb_host, static_cast<int>(dev.fmt), out_fp32, stream);
    return true;
}

void verifier_ple_vram_maybe_promote_agx(strata::core::Verifier* self, void* stream) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->ple_vram_cache || !ext->ple_vram_cache->active()) return;
    ext->ple_vram_cache->maybe_install_promoted(stream);
}

void verifier_on_capture_boundary_agx(strata::core::Verifier* self) {
    (void) self;
    reset_tls_handoff_state_agx();
}

namespace {

inline strata::kernels::SlotQsaPtrs make_slot_qsa_ptrs_agx(const strata::core::QsaState& qst,
                                                           float* tail_snap) noexcept {
    strata::kernels::SlotQsaPtrs qp{};
    qp.attn_pools = strata::core::qsa_attn_pools(qst);
    qp.map = qst.map;
    qp.host = qst.host;
    qp.idx_pooled = qst.idx_pooled;
    qp.idx_dead = qst.idx_dead;
    qp.idx_tail = qst.idx_tail;
    qp.idx_block_pos = qst.idx_block_pos;
    qp.tail_snap = tail_snap;
    qp.max_cells = qst.max_cells;
    qp.idx_pooled_fp16 = qst.idx_pooled_f16 ? 1 : 0;
    qp.kv_hybrid = qst.kv_hybrid ? 1 : 0;
    qp.kv_mode = qst.kv_mode;
    qp.idx_pooled_paged = qst.idx_pooled_shared ? 1 : 0;
    qp.idx_pooled_fp8 = qst.idx_pooled_fp8 ? 1 : 0;
    return qp;
}

inline void free_collapse_tables(VerifierDecodeExt& ext) {
    gdn_pingpong_free_and_unregister(ext);
    if (ext.d_batch_step_meta != nullptr) { (void) cudaFree(ext.d_batch_step_meta); ext.d_batch_step_meta = nullptr; }
    if (ext.h_step_meta_ring != nullptr) { (void) cudaFreeHost(ext.h_step_meta_ring); ext.h_step_meta_ring = nullptr; }
    if (ext.d_commit_meta != nullptr) { (void) cudaFree(ext.d_commit_meta); ext.d_commit_meta = nullptr; }
    if (ext.h_commit_meta_ring != nullptr) { (void) cudaFreeHost(ext.h_commit_meta_ring); ext.h_commit_meta_ring = nullptr; }
    if (ext.d_slot_gdn_table != nullptr) { (void) cudaFree(ext.d_slot_gdn_table); ext.d_slot_gdn_table = nullptr; }
    if (ext.d_slot_qsa_table != nullptr) { (void) cudaFree(ext.d_slot_qsa_table); ext.d_slot_qsa_table = nullptr; }
    if (ext.d_slot_ple_hist != nullptr) { (void) cudaFree(ext.d_slot_ple_hist); ext.d_slot_ple_hist = nullptr; }
    if (ext.d_qsa_gammas != nullptr) { (void) cudaFree(ext.d_qsa_gammas); ext.d_qsa_gammas = nullptr; }
    ext.h_slot_qsa_table.clear();
    ext.n_slots_table = 0;
    ext.gdn0_stage = 0;
    ext.n_gdn_stage = 0;
    ext.qsa0_stage = 0;
    ext.n_qsa_stage = 0;
    ext.batch_meta_collapsed = false;
    ext.meta_ring_cursor = 0;
    ext.cmeta_ring_cursor = 0;
}

}  // namespace

bool verifier_init_collapse_agx(strata::core::Verifier* self,
                                const std::vector<strata::core::SessionState*>& slots,
                                int64_t gdn0, int64_t n_gdn_stage,
                                int64_t qsa0, int64_t n_qsa_stage,
                                int64_t gdn_floats, int64_t gdn_conv_off,
                                float* tail_snap_b, int64_t n_qsa_all, int64_t ts_floats,
                                const std::vector<const float*>& qsa_gammas,
                                void* stream, int device, std::string& err) {
    if (self == nullptr) return true;
    VerifierDecodeExt& ext = verifier_ext(self);
    ext.device = device;
    ext.retire_stream = stream;
    strata::core::OnDevice on_dev(device);
    if (stream != nullptr) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    free_collapse_tables(ext);
    if (!strata::agx::decode_env::graph_key_collapse()) return true;
    const int S = static_cast<int>(slots.size());
    if (S <= 0) return true;
    const size_t gdn_count = static_cast<size_t>(std::max<int64_t>(n_gdn_stage, 1)) * static_cast<size_t>(S);
    const size_t qsa_count = static_cast<size_t>(std::max<int64_t>(n_qsa_stage, 1)) * static_cast<size_t>(S);
    std::vector<strata::kernels::SlotGdnPtrs> h_gdn(gdn_count);
    std::vector<strata::kernels::SlotQsaPtrs> h_qsa(qsa_count);
    std::vector<float*> h_ple(static_cast<size_t>(S), nullptr);
    const int64_t ssm_elems = gdn_conv_off;
    const int64_t conv_elems = gdn_floats - gdn_conv_off;
    if (strata::agx::decode_env::gdn_pingpong() && n_gdn_stage > 0 && S > 0 &&
        ssm_elems > 0 && conv_elems > 0) {
        bool slots_ok = true;
        for (int si = 0; si < S; ++si) {
            const strata::core::SessionState& sx = *slots[static_cast<size_t>(si)];
            if (sx.gdn_alloc != n_gdn_stage || sx.gdn_ord0 != gdn0 || sx.gdn_state == nullptr) {
                slots_ok = false;
                break;
            }
        }
        if (slots_ok) {
            const size_t alt_s_bytes = static_cast<size_t>(S) * static_cast<size_t>(n_gdn_stage) *
                                       static_cast<size_t>(ssm_elems) * sizeof(float);
            const size_t alt_c_bytes = static_cast<size_t>(S) * static_cast<size_t>(n_gdn_stage) *
                                       static_cast<size_t>(conv_elems) * sizeof(float);
            const size_t par_bytes = static_cast<size_t>(S) * static_cast<size_t>(n_gdn_stage) * sizeof(int32_t);
            const size_t total_pp_bytes = alt_s_bytes + alt_c_bytes + par_bytes;
            static constexpr size_t kPingPongVramReserve = 1024ULL << 20;
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > total_pp_bytes + kPingPongVramReserve) {
                if (cudaMalloc(&ext.d_gdn_pp_state_pool, alt_s_bytes) == cudaSuccess &&
                    cudaMalloc(&ext.d_gdn_pp_conv_pool, alt_c_bytes) == cudaSuccess &&
                    cudaMalloc(&ext.d_gdn_pp_parity_pool, par_bytes) == cudaSuccess) {
                    (void) cudaMemset(ext.d_gdn_pp_state_pool, 0, alt_s_bytes);
                    (void) cudaMemset(ext.d_gdn_pp_conv_pool, 0, alt_c_bytes);
                    (void) cudaMemset(ext.d_gdn_pp_parity_pool, 0, par_bytes);
                    ext.slot_gdn_cur_buf.assign(static_cast<size_t>(S), 0u);
                    ext.slot_gdn_state_alt.assign(static_cast<size_t>(S), nullptr);
                    ext.slot_gdn_conv_alt.assign(static_cast<size_t>(S), nullptr);
                    ext.slot_gdn_parity.assign(static_cast<size_t>(S), nullptr);
                    ext.slot_gdn_state_base.assign(static_cast<size_t>(S), nullptr);
                    {
                        std::lock_guard<std::mutex> lk(gdn_pp_mu());
                        auto& mp = gdn_pp_slot_map();
                        for (int si = 0; si < S; ++si) {
                            strata::core::SessionState& sx = *slots[static_cast<size_t>(si)];
                            float* s_alt = ext.d_gdn_pp_state_pool +
                                           static_cast<size_t>(si) * static_cast<size_t>(n_gdn_stage) *
                                           static_cast<size_t>(ssm_elems);
                            float* c_alt = ext.d_gdn_pp_conv_pool +
                                           static_cast<size_t>(si) * static_cast<size_t>(n_gdn_stage) *
                                           static_cast<size_t>(conv_elems);
                            int32_t* par = ext.d_gdn_pp_parity_pool +
                                           static_cast<size_t>(si) * static_cast<size_t>(n_gdn_stage);
                            ext.slot_gdn_state_alt[static_cast<size_t>(si)] = s_alt;
                            ext.slot_gdn_conv_alt[static_cast<size_t>(si)] = c_alt;
                            ext.slot_gdn_parity[static_cast<size_t>(si)] = par;
                            ext.slot_gdn_state_base[static_cast<size_t>(si)] = sx.gdn_state;
                            gdn_pingpong_register_slot_agx(
                                s_alt, c_alt, n_gdn_stage, ssm_elems, conv_elems,
                                &ext.slot_gdn_cur_buf[static_cast<size_t>(si)]);
                            GdnPpSlotEntry e{};
                            e.state = sx.gdn_state;
                            e.state_alt = s_alt;
                            e.conv_alt = c_alt;
                            e.parity = par;
                            e.n_layers = n_gdn_stage;
                            e.ssm_elems = ssm_elems;
                            e.conv_elems = conv_elems;
                            e.layer_stride = gdn_floats;
                            e.host_cur_buf = &ext.slot_gdn_cur_buf[static_cast<size_t>(si)];
                            e.device = device;
                            if (mp.insert_or_assign(sx.gdn_state, e).second) {
                                g_pp_active_slots.fetch_add(1, std::memory_order_acq_rel);
                            }
                        }
                    }
                    ext.gdn_pingpong_active = true;
                    ext.gdn_pingpong_layers = static_cast<int>(n_gdn_stage);
                    ext.gdn_pp_ssm_elems = ssm_elems;
                    ext.gdn_pp_conv_elems = conv_elems;
                    ext.gdn_pp_layer_stride = gdn_floats;
                    std::fprintf(stderr,
                                 "strata verify: STRATA_QWEN4_GDN_PINGPONG=1 active on CUDA%d "
                                 "(%.1f MiB S+conv4 alt pool, %.0f MiB free)\n",
                                 device, static_cast<double>(total_pp_bytes) / 1048576.0,
                                 static_cast<double>(fb - total_pp_bytes) / 1048576.0);
                } else {
                    (void) cudaGetLastError();
                    gdn_pingpong_free_and_unregister(ext);
                    std::fprintf(stderr,
                                 "strata verify: STRATA_QWEN4_GDN_PINGPONG=1 skipped on CUDA%d (alloc failed)\n",
                                 device);
                }
            } else {
                std::fprintf(stderr,
                             "strata verify: STRATA_QWEN4_GDN_PINGPONG=1 skipped on CUDA%d (%.0f MiB free <= reserve)\n",
                             device, static_cast<double>(fb) / 1048576.0);
            }
        }
    }
    for (int si = 0; si < S; ++si) {
        const strata::core::SessionState& sx = *slots[static_cast<size_t>(si)];
        h_ple[static_cast<size_t>(si)] = sx.ple_hist;
        for (int64_t lgi = 0; lgi < n_gdn_stage; ++lgi) {
            float* st = sx.gdn_state + static_cast<size_t>((gdn0 + lgi) - sx.gdn_ord0) * static_cast<size_t>(gdn_floats);
            auto& gp = h_gdn[static_cast<size_t>(lgi) * static_cast<size_t>(S) + static_cast<size_t>(si)];
            gp.state = st;
            gp.conv = st + gdn_conv_off;
            if (ext.gdn_pingpong_active) {
                gp.state_alt = ext.slot_gdn_state_alt[static_cast<size_t>(si)] +
                               static_cast<size_t>(lgi) * static_cast<size_t>(ssm_elems);
                gp.conv_alt = ext.slot_gdn_conv_alt[static_cast<size_t>(si)] +
                              static_cast<size_t>(lgi) * static_cast<size_t>(conv_elems);
                gp.parity = ext.slot_gdn_parity[static_cast<size_t>(si)] + static_cast<size_t>(lgi);
            }
        }
        for (int64_t lqi = 0; lqi < n_qsa_stage; ++lqi) {
            const strata::core::QsaState& qst = sx.qsa_states[static_cast<size_t>(qsa0 + lqi)];
            float* tsnap = tail_snap_b != nullptr
                ? (tail_snap_b + (static_cast<size_t>(si) * static_cast<size_t>(std::max<int64_t>(n_qsa_all, 1)) +
                                  static_cast<size_t>(qsa0 + lqi)) * static_cast<size_t>(ts_floats))
                : nullptr;
            h_qsa[static_cast<size_t>(lqi) * static_cast<size_t>(S) + static_cast<size_t>(si)] =
                make_slot_qsa_ptrs_agx(qst, tsnap);
        }
    }
    const size_t meta_ring_bytes = static_cast<size_t>(strata::kernels::kMetaRingSlots) *
                                   sizeof(strata::kernels::BatchStepMeta);
    const size_t cmeta_ring_bytes = static_cast<size_t>(strata::kernels::kMetaRingSlots) *
                                    sizeof(strata::kernels::BatchCommitMeta);
    constexpr size_t kMaxGammas = 16;
    if (cudaMalloc(&ext.d_batch_step_meta, sizeof(strata::kernels::BatchStepMeta)) != cudaSuccess ||
        cudaMallocHost(&ext.h_step_meta_ring, meta_ring_bytes) != cudaSuccess ||
        cudaMalloc(&ext.d_commit_meta, sizeof(strata::kernels::BatchCommitMeta)) != cudaSuccess ||
        cudaMallocHost(&ext.h_commit_meta_ring, cmeta_ring_bytes) != cudaSuccess ||
        cudaMalloc(&ext.d_slot_gdn_table, h_gdn.size() * sizeof(strata::kernels::SlotGdnPtrs)) != cudaSuccess ||
        cudaMalloc(&ext.d_slot_qsa_table, h_qsa.size() * sizeof(strata::kernels::SlotQsaPtrs)) != cudaSuccess ||
        cudaMalloc(&ext.d_slot_ple_hist, h_ple.size() * sizeof(float*)) != cudaSuccess ||
        cudaMalloc(&ext.d_qsa_gammas, kMaxGammas * sizeof(const float*)) != cudaSuccess ||
        cudaMemcpy(ext.d_slot_gdn_table, h_gdn.data(), h_gdn.size() * sizeof(strata::kernels::SlotGdnPtrs), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ext.d_slot_qsa_table, h_qsa.data(), h_qsa.size() * sizeof(strata::kernels::SlotQsaPtrs), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ext.d_slot_ple_hist, h_ple.data(), h_ple.size() * sizeof(float*), cudaMemcpyHostToDevice) != cudaSuccess) {
        free_collapse_tables(ext);
        err = "verify: failed allocating collapsed batch metadata/slot tables";
        return false;
    }
    const size_t ng = std::min(qsa_gammas.size(), kMaxGammas);
    if (ng > 0 && cudaMemcpy(ext.d_qsa_gammas, qsa_gammas.data(), ng * sizeof(const float*), cudaMemcpyHostToDevice) != cudaSuccess) {
        free_collapse_tables(ext);
        err = "verify: failed copying qsa gammas table";
        return false;
    }
    std::memset(ext.h_step_meta_ring, 0, meta_ring_bytes);
    std::memset(ext.h_commit_meta_ring, 0, cmeta_ring_bytes);
    ext.h_slot_qsa_table = std::move(h_qsa);
    ext.n_slots_table = S;
    ext.gdn0_stage = gdn0;
    ext.n_gdn_stage = n_gdn_stage;
    ext.qsa0_stage = qsa0;
    ext.n_qsa_stage = n_qsa_stage;
    std::fprintf(stderr,
                 "strata-agx: graph_key_collapse active (slots=%d, gdn_stage=%lld, qsa_stage=%lld, s_tiers=%d)\n",
                 S, static_cast<long long>(n_gdn_stage), static_cast<long long>(n_qsa_stage),
                 strata::agx::decode_env::graph_s_tiers() ? 1 : 0);
    return true;
}

bool verifier_collapse_ready_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->d_batch_step_meta != nullptr && ext->h_step_meta_ring != nullptr;
}

bool verifier_batch_meta_collapsed_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->batch_meta_collapsed;
}

void verifier_set_batch_meta_collapsed_agx(strata::core::Verifier* self, bool on) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).batch_meta_collapsed = on;
}

bool verifier_use_collapsed_batch_key_agx(const strata::core::Verifier* self,
                                          const std::vector<strata::core::SessionState*>& slots,
                                          const int* rows, int S,
                                          bool g_batch_self_commit, bool batch_handoff_on,
                                          bool ple_ready, bool ple_batch_kv) noexcept {
    if (!strata::agx::decode_env::graph_key_collapse()) return false;
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || ext->d_batch_step_meta == nullptr || S < 1 ||
        S > strata::kernels::kBatchMaxRows || slots.empty() || g_batch_self_commit || batch_handoff_on)
        return false;
    if (ple_ready && !ple_batch_kv) return false;
    int n_runs = 0;
    for (int t = 0; t < S;) {
        const int r = rows[t];
        if (r < 0 || r >= static_cast<int>(slots.size()) || slots[static_cast<size_t>(r)] == nullptr)
            return false;
        const strata::core::SessionState& sx = *slots[static_cast<size_t>(r)];
        if (sx.qsa_states != nullptr && ext->n_qsa_stage > 0) {
            const strata::core::QsaState& q0 = sx.qsa_states[static_cast<size_t>(ext->qsa0_stage)];
            if (q0.kv_mode == 2) return false;
            if (!q0.kv_q4 && !q0.kv_int8 && !q0.kv_hybrid) return false;
            const strata::core::QsaState& r0 = slots[0]->qsa_states[static_cast<size_t>(ext->qsa0_stage)];
            if (q0.kv_mode != r0.kv_mode || q0.kv_q4 != r0.kv_q4 || q0.kv_int8 != r0.kv_int8 ||
                q0.kv_hybrid != r0.kv_hybrid || q0.kv_rot != r0.kv_rot ||
                q0.idx_pooled_fp8 != r0.idx_pooled_fp8 || q0.idx_pooled_f16 != r0.idx_pooled_f16)
                return false;
        }
        ++n_runs;
        if (n_runs > strata::kernels::kBatchMaxRuns) return false;
        while (t < S && rows[t] == r) ++t;
    }
    return true;
}

bool verifier_stage_collapse_meta_agx(strata::core::Verifier* self,
                                      const std::vector<strata::core::SessionState*>& slots,
                                      const int* rows, int S, int cap_S, int hbase,
                                      void* stream, std::string& err) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || ext->d_batch_step_meta == nullptr || ext->h_step_meta_ring == nullptr) {
        err = "verify: collapse metadata ring not initialized";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (ext->n_qsa_stage > 0 && ext->d_slot_qsa_table != nullptr && !ext->h_slot_qsa_table.empty()) {
        bool qsa_dirty = false;
        for (int64_t lqi = 0; lqi < ext->n_qsa_stage; ++lqi) {
            for (int si = 0; si < ext->n_slots_table; ++si) {
                const strata::core::QsaState& qst =
                    slots[static_cast<size_t>(si)]->qsa_states[static_cast<size_t>(ext->qsa0_stage + lqi)];
                auto& cur = ext->h_slot_qsa_table[static_cast<size_t>(lqi) * static_cast<size_t>(ext->n_slots_table) +
                                                  static_cast<size_t>(si)];
                const auto next = make_slot_qsa_ptrs_agx(qst, cur.tail_snap);
                if (strata::kernels::slot_qsa_ptrs_sync_entry(cur, next)) qsa_dirty = true;
            }
        }
        if (qsa_dirty &&
            cudaMemcpyAsync(ext->d_slot_qsa_table, ext->h_slot_qsa_table.data(),
                            ext->h_slot_qsa_table.size() * sizeof(strata::kernels::SlotQsaPtrs),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "verify: updating qsa slot table failed";
            return false;
        }
    }
    const uint32_t rslot = ext->meta_ring_cursor;
    ext->meta_ring_cursor = (rslot + 1u) % static_cast<uint32_t>(strata::kernels::kMetaRingSlots);
    strata::kernels::BatchStepMeta& m = ext->h_step_meta_ring[rslot];
    if (!fill_batch_step_meta(m, rows, S, cap_S, hbase, static_cast<int>(slots.size()))) {
        err = "verify: fill_batch_step_meta bounds exceeded";
        return false;
    }
    for (int t = S; t < cap_S; ++t) m.row_slot[t] = -1;
    if (ext->gdn_pingpong_active) {
        bool all_le2 = true;
        for (int r = 0; r < m.n_runs; ++r) {
            if (m.run_ntok[r] > 2) all_le2 = false;
        }
        for (int si = 0; si < static_cast<int>(slots.size()) && si < strata::kernels::kBatchGdnMaxSlots; ++si) {
            m.gdn_cur_buf[si] = (static_cast<size_t>(si) < ext->slot_gdn_cur_buf.size())
                                    ? (ext->slot_gdn_cur_buf[static_cast<size_t>(si)] & 1u)
                                    : 0u;
        }
        m.gdn_pingpong_mode = 1u;
        m.gdn_all_pingpong = all_le2 ? 1u : 0u;
    }
    if (cudaMemcpyAsync(ext->d_batch_step_meta, &m, sizeof(m), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        err = "verify: batch step metadata copy failed";
        return false;
    }
    return true;
}

bool verifier_upload_commit_meta_agx(strata::core::Verifier* self,
                                     const int* rows, int S, int hbase,
                                     void* stream, std::string& err,
                                     const int* keep) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || ext->d_commit_meta == nullptr || ext->h_commit_meta_ring == nullptr) {
        err = "verify: collapse commit metadata ring not initialized";
        return false;
    }
    const uint32_t cslot = ext->cmeta_ring_cursor;
    ext->cmeta_ring_cursor = (cslot + 1u) % static_cast<uint32_t>(strata::kernels::kMetaRingSlots);
    strata::kernels::BatchCommitMeta& cm = ext->h_commit_meta_ring[cslot];
    if (!fill_batch_commit_meta(cm, rows, S, hbase, ext->n_slots_table)) {
        err = "verify: fill_batch_commit_meta bounds exceeded";
        return false;
    }
    if (ext->gdn_pingpong_active) {
        bool all_le2 = true;
        for (int r = 0; r < cm.n_runs; ++r) {
            const int rslot = cm.run_slot[r];
            const int rntok = cm.run_ntok[r];
            if (rntok > 2) all_le2 = false;
            if (keep != nullptr && rslot >= 0 && static_cast<size_t>(rslot) < ext->slot_gdn_cur_buf.size()) {
                if (rntok == 2 && keep[rslot] == 1) {
                    ext->slot_gdn_cur_buf[static_cast<size_t>(rslot)] ^= 1u;
                }
            }
            if (rslot >= 0 && rslot < strata::kernels::kBatchGdnMaxSlots &&
                static_cast<size_t>(rslot) < ext->slot_gdn_cur_buf.size()) {
                cm.gdn_cur_buf[rslot] = ext->slot_gdn_cur_buf[static_cast<size_t>(rslot)] & 1u;
            }
        }
        cm.gdn_skip_commit = all_le2 ? 1u : 0u;
    }
    if (cudaMemcpyAsync(ext->d_commit_meta, &cm, sizeof(cm), cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        err = "verify: batch commit metadata copy failed";
        return false;
    }
    return true;
}

bool gdn_pingpong_any_active_agx() noexcept {
    return g_pp_active_slots.load(std::memory_order_acquire) > 0;
}

void gdn_pingpong_sync_slot_agx(const float* gdn_state_base, void* stream) {
    if (gdn_state_base == nullptr || !gdn_pingpong_any_active_agx()) return;
    GdnPpSlotEntry e{};
    {
        std::lock_guard<std::mutex> lk(gdn_pp_mu());
        auto it = gdn_pp_slot_map().find(gdn_state_base);
        if (it == gdn_pp_slot_map().end()) return;
        e = it->second;
        if (e.host_cur_buf != nullptr) *e.host_cur_buf = 0u;
    }
    if (e.state == nullptr || e.parity == nullptr || e.n_layers <= 0) return;
    if (e.device >= 0) {
        strata::core::OnDevice on_dev(e.device);
        gdn_pingpong_sync_to_primary_layers_agx(
            e.state, e.layer_stride, e.state_alt, e.ssm_elems,
            e.conv_alt, e.conv_elems, e.parity, e.n_layers, stream);
    } else {
        gdn_pingpong_sync_to_primary_layers_agx(
            e.state, e.layer_stride, e.state_alt, e.ssm_elems,
            e.conv_alt, e.conv_elems, e.parity, e.n_layers, stream);
    }
}

void gdn_pingpong_reset_slot_agx(const float* gdn_state_base, void* stream) {
    if (gdn_state_base == nullptr || !gdn_pingpong_any_active_agx()) return;
    GdnPpSlotEntry e{};
    {
        std::lock_guard<std::mutex> lk(gdn_pp_mu());
        auto it = gdn_pp_slot_map().find(gdn_state_base);
        if (it == gdn_pp_slot_map().end()) return;
        e = it->second;
        if (e.host_cur_buf != nullptr) *e.host_cur_buf = 0u;
    }
    if (e.parity == nullptr || e.n_layers <= 0) return;
    if (e.device >= 0) {
        strata::core::OnDevice on_dev(e.device);
        (void) cudaMemsetAsync(e.parity, 0, static_cast<size_t>(e.n_layers) * sizeof(int32_t),
                               static_cast<cudaStream_t>(stream));
    } else {
        (void) cudaMemsetAsync(e.parity, 0, static_cast<size_t>(e.n_layers) * sizeof(int32_t),
                               static_cast<cudaStream_t>(stream));
    }
}

int verifier_gdn_pingpong_mode_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return (ext != nullptr && ext->gdn_pingpong_active) ? 1 : 0;
}

int verifier_gdn_inline_commit_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return (ext != nullptr && ext->gdn_pingpong_active) ? 3 : 0;
}

void verifier_sync_gdn_pingpong_slots_agx(const strata::core::Verifier* self,
                                          const int* rows, int S, void* stream) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->gdn_pingpong_active || rows == nullptr || S <= 0) return;
    for (int t = 0; t < S;) {
        const int r = rows[t];
        while (t < S && rows[t] == r) ++t;
        if (r >= 0 && static_cast<size_t>(r) < ext->slot_gdn_state_base.size()) {
            const float* base = ext->slot_gdn_state_base[static_cast<size_t>(r)];
            if (base != nullptr) gdn_pingpong_sync_slot_agx(base, stream);
        }
    }
}

const strata::kernels::BatchStepMeta* verifier_collapse_step_meta_ptr_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->d_batch_step_meta : nullptr;
}

const strata::kernels::BatchCommitMeta* verifier_collapse_commit_meta_ptr_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->d_commit_meta : nullptr;
}

const strata::kernels::SlotGdnPtrs* verifier_collapse_gdn_table_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->d_slot_gdn_table : nullptr;
}

const strata::kernels::SlotQsaPtrs* verifier_collapse_qsa_table_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->d_slot_qsa_table : nullptr;
}

float* const* verifier_collapse_ple_hist_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->d_slot_ple_hist : nullptr;
}

const float* const* verifier_collapse_qsa_gammas_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->d_qsa_gammas : nullptr;
}

int verifier_collapse_n_slots_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->n_slots_table : 0;
}

int64_t verifier_collapse_gdn0_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->gdn0_stage : 0;
}

int64_t verifier_collapse_n_gdn_stage_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->n_gdn_stage : 0;
}

int64_t verifier_collapse_qsa0_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->qsa0_stage : 0;
}

int64_t verifier_collapse_n_qsa_stage_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->n_qsa_stage : 0;
}

bool verifier_retire_graph_agx(strata::core::Verifier* self, void* exec0, void* exec1, void* exec2,
                               void* stream, std::string& err) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr) return true;
    VerifierDecodeExt::RetiredGraphEntry rg;
    if (exec0 != nullptr) rg.exec[rg.n_exec++] = exec0;
    if (exec1 != nullptr) rg.exec[rg.n_exec++] = exec1;
    if (exec2 != nullptr) rg.exec[rg.n_exec++] = exec2;
    if (rg.n_exec == 0) return true;
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventRecord(ev, static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        if (ev != nullptr) (void) cudaEventDestroy(ev);
        err = "verify: failed recording retired graph event";
        return false;
    }
    rg.ev = ev;
    ext->retired_graphs.push_back(rg);
    return true;
}

bool verifier_drain_retired_graphs_agx(strata::core::Verifier* self, bool wait_one, std::string& err) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr) return true;
    while (!ext->retired_graphs.empty()) {
        auto& rg = ext->retired_graphs.front();
        cudaEvent_t ev = static_cast<cudaEvent_t>(rg.ev);
        cudaError_t qe = cudaEventQuery(ev);
        if (qe == cudaErrorNotReady) {
            (void) cudaGetLastError();
            if (!wait_one) break;
            qe = cudaEventSynchronize(ev);
            wait_one = false;
        }
        if (qe != cudaSuccess) {
            err = std::string("verify: retired graph event failed: ") + cudaGetErrorString(qe);
            return false;
        }
        for (int i = 0; i < rg.n_exec; ++i) {
            if (rg.exec[i] != nullptr) (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(rg.exec[i]));
        }
        (void) cudaEventDestroy(ev);
        ext->retired_graphs.pop_front();
    }
    return true;
}

bool verifier_collapse_has_retired_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && !ext->retired_graphs.empty();
}

// ---- 9. Graph Coalesce / Pending Deferred Commit / Async Sampler / Batch Doorbell ----

bool verifier_coalesce_save_enabled_agx() noexcept {
    return strata::agx::decode_env::graph_coalesce() || strata::agx::decode_env::graph_key_collapse();
}

bool verifier_can_collapse_piggyback_agx(const strata::core::Verifier* self, bool collapsed) noexcept {
    if (!strata::agx::decode_env::graph_key_collapse() || !collapsed) return false;
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->d_commit_meta != nullptr && ext->h_commit_meta_ring != nullptr;
}

void verifier_set_deferred_exec_scope_agx(strata::core::Verifier* self, bool active,
                                          bool collapse_head_commit) noexcept {
    if (self == nullptr) return;
    VerifierDecodeExt& ext = verifier_ext(self);
    ext.capture_deferred_exec = active;
    ext.capture_collapse_head_commit = active && collapse_head_commit;
}

bool verifier_in_deferred_exec_scope_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->capture_deferred_exec;
}

bool verifier_in_collapse_head_commit_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->capture_collapse_head_commit;
}

bool verifier_has_pending_dcommit_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->pending_dcommit;
}

bool verifier_pending_dcommit_overlaps_agx(const strata::core::Verifier* self,
                                           const int* rows, int S) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->pending_dcommit || ext->pending_dcommit_meta == nullptr || rows == nullptr) {
        return false;
    }
    const auto& cm = *ext->pending_dcommit_meta;
    for (int t = 0; t < S; ++t) {
        for (int r = 0; r < cm.n_runs; ++r) {
            if (cm.run_slot[r] == rows[t]) return true;
        }
    }
    return false;
}

bool verifier_queue_pending_dcommit_agx(strata::core::Verifier* self, const int* rows, int S,
                                        int hbase, const int* keep, const std::vector<int>& dkey,
                                        std::string& err) {
    if (self == nullptr) { err = "verify: null verifier in queue_pending_dcommit"; return false; }
    VerifierDecodeExt& ext = verifier_ext(self);
    if (ext.d_commit_meta == nullptr || ext.h_commit_meta_ring == nullptr) {
        err = "verify: collapse commit metadata ring not initialized";
        return false;
    }
    if (ext.pending_dcommit_meta == nullptr) {
        ext.pending_dcommit_meta = new strata::kernels::BatchCommitMeta{};
    }
    strata::kernels::BatchCommitMeta& cm = *ext.pending_dcommit_meta;
    cm = {};
    if (!fill_batch_commit_meta(cm, rows, S, hbase, ext.n_slots_table)) {
        err = "verify: fill_batch_commit_meta bounds exceeded";
        return false;
    }
    if (ext.gdn_pingpong_active) {
        bool all_le2 = true;
        for (int r = 0; r < cm.n_runs; ++r) {
            const int rslot = cm.run_slot[r];
            const int rntok = cm.run_ntok[r];
            if (rntok > 2) all_le2 = false;
            if (keep != nullptr && rslot >= 0 && static_cast<size_t>(rslot) < ext.slot_gdn_cur_buf.size()) {
                if (rntok == 2 && keep[rslot] == 1) {
                    ext.slot_gdn_cur_buf[static_cast<size_t>(rslot)] ^= 1u;
                }
            }
            if (rslot >= 0 && rslot < strata::kernels::kBatchGdnMaxSlots &&
                static_cast<size_t>(rslot) < ext.slot_gdn_cur_buf.size()) {
                cm.gdn_cur_buf[rslot] = ext.slot_gdn_cur_buf[static_cast<size_t>(rslot)] & 1u;
            }
        }
        cm.gdn_skip_commit = all_le2 ? 1u : 0u;
    }
    ext.pending_dcommit_dkey = dkey;
    ext.pending_dcommit = true;
    return true;
}

bool verifier_take_pending_dcommit_agx(strata::core::Verifier* self, std::vector<int>& dkey_out,
                                       void* stream, std::string& err) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->pending_dcommit) return false;
    ext->pending_dcommit = false;
    dkey_out = ext->pending_dcommit_dkey;
    if (ext->d_commit_meta == nullptr || ext->h_commit_meta_ring == nullptr ||
        ext->pending_dcommit_meta == nullptr) {
        err = "verify: flush pending deferred commit missing metadata buffer";
        return false;
    }
    const uint32_t cslot = ext->cmeta_ring_cursor;
    ext->cmeta_ring_cursor = (cslot + 1u) % static_cast<uint32_t>(strata::kernels::kMetaRingSlots);
    strata::kernels::BatchCommitMeta& cm = ext->h_commit_meta_ring[cslot];
    cm = *ext->pending_dcommit_meta;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaMemcpyAsync(ext->d_commit_meta, &cm, sizeof(cm), cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        err = "verify: flush pending commit metadata copy failed";
        return false;
    }
    return true;
}

bool verifier_stage_piggyback_commit_meta_agx(strata::core::Verifier* self, void* stream,
                                              std::string& err) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || ext->d_commit_meta == nullptr || ext->h_commit_meta_ring == nullptr) {
        err = "verify: piggyback commit metadata ring not initialized";
        return false;
    }
    const uint32_t cslot = ext->cmeta_ring_cursor;
    ext->cmeta_ring_cursor = (cslot + 1u) % static_cast<uint32_t>(strata::kernels::kMetaRingSlots);
    strata::kernels::BatchCommitMeta& cm = ext->h_commit_meta_ring[cslot];
    if (ext->pending_dcommit && ext->pending_dcommit_meta != nullptr) {
        cm = *ext->pending_dcommit_meta;
        ext->pending_dcommit = false;
    } else {
        cm = {};
        cm.n_runs = 0;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaMemcpyAsync(ext->d_commit_meta, &cm, sizeof(cm), cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        err = "verify: collapsed commit metadata copy failed";
        return false;
    }
    return true;
}

void verifier_set_sample_want_async_agx(strata::core::Verifier* self, bool want) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).sample_want_async = want;
}

bool verifier_sample_want_async_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->sample_want_async;
}

void verifier_set_sample_pending_agx(strata::core::Verifier* self, bool pending) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).sample_pending = pending;
}

bool verifier_sample_pending_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->sample_pending;
}

bool verifier_record_sample_event_agx(strata::core::Verifier* self, void* stream,
                                      std::string& err) noexcept {
    if (self == nullptr) return false;
    VerifierDecodeExt& ext = verifier_ext(self);
    if (ext.ev_sample == nullptr) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ext.ev_sample = ev;
    }
    const cudaError_t re = cudaEventRecord(static_cast<cudaEvent_t>(ext.ev_sample),
                                           static_cast<cudaStream_t>(stream));
    if (re != cudaSuccess) {
        err = std::string("verify batch: sample event record failed: ") + cudaGetErrorString(re);
        return false;
    }
    ext.sample_pending = true;
    return true;
}

void verifier_set_sampling_agx(strata::core::Verifier* self, bool active) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).b_sampling = active;
}

bool verifier_is_sampling_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->b_sampling;
}

int verifier_poll_sample_event_agx(strata::core::Verifier* self, std::string& err) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || ext->ev_sample == nullptr) {
        if (ext != nullptr) { ext->b_sampling = false; ext->sample_pending = false; }
        return 1;
    }
    const cudaError_t qe = cudaEventQuery(static_cast<cudaEvent_t>(ext->ev_sample));
    if (qe == cudaErrorNotReady) {
        (void) cudaGetLastError();
        return 0;
    }
    ext->b_sampling = false;
    ext->sample_pending = false;
    if (qe != cudaSuccess) {
        err = std::string("verify batch: async sampling failed: ") + cudaGetErrorString(qe);
        return -1;
    }
    return 1;
}

void verifier_set_batch_doorbell_agx(strata::core::Verifier* self, bool active,
                                     uint32_t seq_want) noexcept {
    if (self == nullptr) return;
    VerifierDecodeExt& ext = verifier_ext(self);
    ext.b_doorbell_active = active;
    ext.b_seq_want = seq_want == 0u ? 1u : seq_want;
}

bool verifier_batch_doorbell_active_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->b_doorbell_active;
}

uint32_t verifier_batch_seq_want_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr ? ext->b_seq_want : 1u;
}

namespace {

bool zd_debug_or_sampler_blocked() noexcept {
    auto env_active = [](const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    };
    if (std::getenv("STRATA_LOGITS_DUMP") != nullptr ||
        std::getenv("STRATA_DUMP_FIRST_LOGITS") != nullptr ||
        std::getenv("STRATA_R9700_TEACHER_DUMP") != nullptr ||
        std::getenv("STRATA_DBG_NAN") != nullptr ||
        std::getenv("STRATA_LOGPOS") != nullptr ||
        std::getenv("STRATA_FOLLOW_LOGPOS") != nullptr ||
        std::getenv("STRATA_FORCE_FAULT") != nullptr) {
        return true;
    }
    return env_active("STRATA_OLD_SAMPLER") || env_active("STRATA_SAMPLER_ONE_BLOCK");
}

}  // namespace

bool verifier_zero_dram_topk_rec_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->zero_dram_topk_rec;
}

void verifier_set_zero_dram_topk_rec_agx(strata::core::Verifier* self, bool on) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).zero_dram_topk_rec = on;
}

bool verifier_last_batch_zero_dram_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->last_batch_zero_dram;
}

void verifier_set_last_batch_zero_dram_agx(strata::core::Verifier* self, bool on) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).last_batch_zero_dram = on;
}

bool verifier_last_run_zero_dram_topk_agx(const strata::core::Verifier* self) noexcept {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    return ext != nullptr && ext->last_run_zero_dram_topk;
}

void verifier_set_last_run_zero_dram_topk_agx(strata::core::Verifier* self, bool on) noexcept {
    if (self == nullptr) return;
    verifier_ext(self).last_run_zero_dram_topk = on;
}

bool verifier_can_use_batch_zero_dram_topk_agx(
    const strata::core::Verifier*, const strata::core::NativeHead* head,
    const int* rows, int S, int cap_S,
    const std::vector<strata::kernels::SamplerParams>& slot_sp,
    const std::vector<float*>& slot_bias_dev,
    bool head_sampling, bool need_logits) noexcept {
    if (!strata::agx::decode_env::split_head_zero_dram()) return false;
    if (rows == nullptr || S <= 0 || !head_sampling || need_logits) return false;
    if (head == nullptr || !head->loaded() || !head->is_split() || !native_head_supports_zero_dram_topk(*head)) {
        return false;
    }
    if (S > head->max_split_t() || S > strata::kernels::kTopk64MaxPenRows) return false;
    if (cap_S <= 0 || cap_S > head->max_split_t() || cap_S > strata::kernels::kTopk64MaxPenRows) return false;
    if (zd_debug_or_sampler_blocked()) return false;
    for (int t = 0; t < S; ++t) {
        const int slot = rows[t];
        if (slot < 0 || static_cast<size_t>(slot) >= slot_sp.size()) return false;
        const auto& sp = slot_sp[static_cast<size_t>(slot)];
        const bool pen = sp.penalty_last_n > 0 &&
                         (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if (pen && sp.penalty_last_n > strata::kernels::kTopk64MaxPenEntries) return false;
        if (sp.logit_bias != nullptr) return false;
        if (static_cast<size_t>(slot) < slot_bias_dev.size() && slot_bias_dev[static_cast<size_t>(slot)] != nullptr) {
            return false;
        }
        const bool is_greedy = sp.greedy || sp.temperature <= 0.0f;
        if (!is_greedy && sp.top_k > strata::kernels::kDistSplitMaxK) return false;
    }
    return true;
}

bool verifier_stage_batch_zero_dram_penalties_agx(
    const strata::core::NativeHead* head, const int* rows, int S, const int32_t* tokens,
    size_t n_slots,
    const std::vector<strata::kernels::SamplerParams>& slot_sp,
    const std::vector<std::vector<int32_t>>& slot_tail,
    void* stream0, std::string& err) {
    if (head == nullptr || rows == nullptr || tokens == nullptr || S <= 0 || S > strata::kernels::kTopk64MaxPenRows) {
        err = "verify batch: invalid zero-dram penalty staging arguments";
        return false;
    }
    int max_hlen = 0;
    strata::kernels::SamplerParams params[strata::kernels::kTopk64MaxPenRows]{};
    for (int t = 0; t < S; ++t) {
        auto sp = slot_sp[static_cast<size_t>(rows[t])];
        const bool pen = sp.penalty_last_n > 0 &&
                         (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if (!pen) {
            sp.penalty_last_n = 0;
        } else {
            if (sp.penalty_last_n > strata::kernels::kTopk64MaxPenEntries) {
                err = "verify batch: zero-dram penalty_last_n exceeds 64";
                return false;
            }
            if (sp.penalty_last_n > max_hlen) max_hlen = sp.penalty_last_n;
        }
        params[t] = sp;
    }
    bool ok = false;
    if (max_hlen == 0) {
        ok = native_head_stage_zero_dram_penalties(*head, nullptr, nullptr, nullptr, S, stream0);
    } else {
        std::vector<const int32_t*> tails(n_slots, nullptr);
        std::vector<int64_t> n_tails(n_slots, 0);
        for (size_t b = 0; b < n_slots && b < slot_tail.size(); ++b) {
            tails[b] = slot_tail[b].data();
            n_tails[b] = static_cast<int64_t>(slot_tail[b].size());
        }
        int32_t hbuf[strata::kernels::kTopk64MaxPenRows * strata::kernels::kTopk64MaxPenEntries];
        strata::kernels::slot_penalty_rows(rows, tokens, S, tails.data(), n_tails.data(), max_hlen, hbuf);
        const int32_t* ptrs[strata::kernels::kTopk64MaxPenRows]{};
        int lens[strata::kernels::kTopk64MaxPenRows]{};
        for (int t = 0; t < S; ++t) {
            if (params[t].penalty_last_n > 0) {
                ptrs[t] = hbuf + static_cast<size_t>(t) * static_cast<size_t>(max_hlen);
                lens[t] = max_hlen;
            }
        }
        ok = native_head_stage_zero_dram_penalties(*head, params, ptrs, lens, S, stream0);
    }
    if (!ok) {
        err = "verify batch: zero-dram penalty staging failed";
        return false;
    }
    return true;
}

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
