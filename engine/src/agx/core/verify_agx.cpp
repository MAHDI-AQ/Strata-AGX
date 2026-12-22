// src/agx/core/verify_agx.cpp - Lane B Verifier sidecar lifecycle, PLE VRAM cache & LoRA stage hook.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/ext_decode.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/lora_stage_prepare.hpp"
#include "strata/core/on_device.hpp"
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
    if (h_step_meta_ring != nullptr) { (void) cudaFreeHost(h_step_meta_ring); h_step_meta_ring = nullptr; }
    if (d_commit_meta_ring != nullptr) { (void) cudaFree(d_commit_meta_ring); d_commit_meta_ring = nullptr; }
    if (h_commit_meta_ring != nullptr) { (void) cudaFreeHost(h_commit_meta_ring); h_commit_meta_ring = nullptr; }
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

}  // namespace strata::agx::decode

#endif  // STRATA_AGX_EXT
