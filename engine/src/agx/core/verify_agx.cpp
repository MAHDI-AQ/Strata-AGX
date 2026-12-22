// src/agx/core/verify_agx.cpp - Lane B Verifier sidecar lifecycle, PLE VRAM cache & LoRA stage hook.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/ext_decode.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/graph_collapse.hpp"
#include "strata/agx/core/lora_stage_prepare.hpp"
#include "strata/core/layer.hpp"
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
#include <cstring>

namespace strata::agx::decode {
namespace {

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
    for (float* alt : slot_gdn_state_alt) {
        if (alt != nullptr) gdn_pingpong_unregister_slot_agx(alt);
    }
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
        std::vector<strata::kernels::LoraWeightTargetDesc> descs;
        strata::core::collect_stage_lora_targets(
            [wt](const std::string& name) { return wt->find(name); }, lb, le, descs);
        std::string lerr;
        if (!descs.empty() && !lora_prepare_stage_agx(lb, le, descs.data(), descs.size(), lerr)) {
            err = lerr;
            return;
        }
        ext.lora_stage_prepared = true;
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
    qp.idx_pooled_fp16 = qst.idx_pooled_fp16 ? 1 : 0;
    qp.kv_hybrid = qst.kv_hybrid ? 1 : 0;
    qp.kv_mode = qst.kv_mode;
    qp.idx_pooled_paged = qst.idx_pooled_shared ? 1 : 0;
    qp.idx_pooled_fp8 = qst.idx_pooled_fp8 ? 1 : 0;
    return qp;
}

inline void free_collapse_tables(VerifierDecodeExt& ext) {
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
    for (int si = 0; si < S; ++si) {
        const strata::core::SessionState& sx = *slots[static_cast<size_t>(si)];
        h_ple[static_cast<size_t>(si)] = sx.ple_hist;
        for (int64_t lgi = 0; lgi < n_gdn_stage; ++lgi) {
            float* st = sx.gdn_state + static_cast<size_t>((gdn0 + lgi) - sx.gdn_ord0) * static_cast<size_t>(gdn_floats);
            auto& gp = h_gdn[static_cast<size_t>(lgi) * static_cast<size_t>(S) + static_cast<size_t>(si)];
            gp.state = st;
            gp.conv = st + gdn_conv_off;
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
                q0.idx_pooled_fp8 != r0.idx_pooled_fp8 || q0.idx_pooled_fp16 != r0.idx_pooled_fp16)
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
    if (cudaMemcpyAsync(ext->d_batch_step_meta, &m, sizeof(m), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        err = "verify: batch step metadata copy failed";
        return false;
    }
    return true;
}

bool verifier_upload_commit_meta_agx(strata::core::Verifier* self,
                                     const int* rows, int S, int hbase,
                                     void* stream, std::string& err) {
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
    if (cudaMemcpyAsync(ext->d_commit_meta, &cm, sizeof(cm), cudaMemcpyHostToDevice,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        err = "verify: batch commit metadata copy failed";
        return false;
    }
    return true;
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

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
