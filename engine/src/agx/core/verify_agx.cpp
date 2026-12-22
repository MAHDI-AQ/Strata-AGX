// src/agx/core/verify_agx.cpp - Lane B Verifier sidecar lifecycle, PLE VRAM cache & LoRA stage hook.
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/ext_decode.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/agx/core/lora_stage_prepare.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <cstdio>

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

bool verifier_try_ple_vram_gather_agx(strata::core::Verifier* self, const uint32_t* row_ids,
                                      int64_t n_total_rows, float* out_fp32, void* stream) {
    VerifierDecodeExt* ext = verifier_ext_if_present(self);
    if (ext == nullptr || !ext->ple_vram_cache || !ext->ple_vram_cache->active()) return false;
    const auto& dev = ext->ple_vram_cache->dev();
    ple_gather_hybrid_vram_uva_raw(
        row_ids, n_total_rows, dev.tag4, dev.vram_pool, dev.host_uva_ple,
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
