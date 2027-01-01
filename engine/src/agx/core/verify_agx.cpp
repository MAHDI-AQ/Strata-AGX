// src/agx/core/verify_agx.cpp - Verifier sidecar (GraphCollapse, ZeroDramTop64, BF16 Handoff,
// Distributed PLE gather/install, Stage Split KL Checksums, Per-Request LoRA Bypass).

#include "strata/agx/ad102_l2_persist.hpp"
#include "strata/agx/canonical_graph_collapse.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/l2_hot_arena.hpp"
#include "strata/agx/l2_policy_arbiter.hpp"
#include "strata/agx/lora_runtime.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/pinned_bounce_ring.hpp"
#include "strata/agx/ple_vram_cache.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/agx/qsa_flashdec_worksteal.hpp"
#include "strata/agx/sm86_l2_policy.hpp"
#include "strata/agx/split_head_tp_agx.hpp"
#include "strata/agx/split_l2_policy.hpp"
#include "strata/agx/qsa_coarse_s4.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdlib>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_set>

namespace strata::agx {

// Defined in native_head_ple_agx.cpp
DistributedPleVramCache* active_ple_vram_cache_ptr() noexcept;

struct VerifierExt {
    int device = 0;
    int cc = 0;
    int64_t lb = 0;
    int64_t le = 0;

    // Overlapped 0-ULP FP32 Direct BAR1-P2P Decode Handoff (`STRATA_DEC_P2P_DIRECT=1`, default 0):
    // Dedicated non-blocking side stream + fork/done events pre-created strictly outside graph capture.
    cudaStream_t p2p_stream = nullptr;
    cudaEvent_t  p2p_fork_ev[2] = {nullptr, nullptr};
    cudaEvent_t  p2p_done_ev[2] = {nullptr, nullptr};
    uint32_t*    d_unpack_sem_ctr = nullptr;
    bool         dec_p2p_r_pushed[2] = {false, false};
    bool         dec_p2p_bo_done[2] = {false, false};
    int          dec_p2p_window_g = 1;
    const void*  cached_hout_ptr = nullptr;
    bool         cached_hout_is_p2p = false;
    const void*  cached_hout_mapped_ptr = nullptr;
    bool         cached_hout_is_mapped_host = false;
    const void*  cached_hin_ptr = nullptr;
    bool         cached_hin_is_local = false;

    bool dec_p2p_all_done() const noexcept {
        if (dec_p2p_window_g == 1) return dec_p2p_bo_done[0];
        if (dec_p2p_window_g == 2) return dec_p2p_bo_done[0] && dec_p2p_bo_done[1];
        return false;
    }

    // PLE History Rewind (`STRATA_PLE_HISTORY_REWIND=1`, default 0):
    // Per-slot pre-window `[n_slots][D][9]` history buffer allocated outside CUDA graph capture.
    float*  d_ple_prev_b = nullptr;
    size_t  ple_prev_slots = 0;
    bool    ple_rewind_dc_ready = false;
    bool    ple_rewind_dc_init_called = false;
    // 2-stage SM-saturated PLE postops tiny scratch (`[kWindowMaxT][HC][2]` floats = 1 KiB, Stage 0 only).
    float*  d_ple_gate_scale = nullptr;

    // Mapped host-pinned PLE row ID staging for Distributed Per-GPU BF16 PLE VRAM gather inside CUDA graphs
    uint32_t* h_ple_ids = nullptr;
    uint32_t* m_ple_ids = nullptr;
    int64_t   ple_ids_cap = 0;

    // Layer-2 VRAM integrity non-finite stage output reduction buffer (128 B mapped pinned; allocated only when canary=1)
    VramStageNfBlockOut* h_stage_nf = nullptr;
    VramStageNfBlockOut* m_stage_nf = nullptr;
    bool                 stage_nf_active = false;

    // Fused Decode Epilogue pre-allocated 0-ULP workspace (allocated strictly outside CUDA graph
    // capture when STRATA_DEC_FUSE_EPILOGUE_Q8=1; part 260 KiB + ssg 1 KiB + mid_lod 1 KiB + mid_loq 8 KiB = 270 KiB; 0 B when off).
    float*    d_epilogue_down_part = nullptr;
    size_t    epilogue_down_part_bytes = 0;
    int64_t   epilogue_r_updated_layer[2] = {-1, -1};  // next layer l+1 whose R_ is already updated for grp
    int64_t   epilogue_prenorm_layer[2]   = {-1, -1};  // next layer l+1 whose (R_, ssg, unscaled xs) are ready for grp
    bool      epilogue_head_prenorm       = false;     // true when output_hc (R_, ssg, xs) are ready for [0..T)
    int       epilogue_window_t           = 0;

    float* epilogue_ssg() const noexcept {
        return d_epilogue_down_part
            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_epilogue_down_part) + kDecodeEpilogueDownPartBytes)
            : nullptr;
    }
    float* epilogue_mid_lod() const noexcept {
        return d_epilogue_down_part
            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_epilogue_down_part) +
                                       kDecodeEpilogueDownPartBytes + kDecodeEpilogueSsgBytes)
            : nullptr;
    }
    int8_t* epilogue_mid_loq() const noexcept {
        return d_epilogue_down_part
            ? reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(d_epilogue_down_part) +
                                        kDecodeEpilogueDownPartBytes + kDecodeEpilogueSsgBytes + kDecodeEpilogueMidLodBytes)
            : nullptr;
    }
    unsigned* epilogue_q8_cnt() const noexcept {
        return d_epilogue_down_part
            ? reinterpret_cast<unsigned*>(reinterpret_cast<uint8_t*>(d_epilogue_down_part) +
                                          kDecodeEpilogueDownPartBytes + kDecodeEpilogueSsgBytes +
                                          kDecodeEpilogueMidLodBytes + kDecodeEpilogueMidLoqBytes)
            : nullptr;
    }

    // Decode Async Barrier Opt (`STRATA_DEC_ASYNC_BARRIER_OPT=1`, default 0):
    // 64-byte mapped host-pinned completion sentinel (0 VRAM) + LRU touch clock for deferred graphs.
    uint32_t* h_done_seq = nullptr;
    uint32_t* m_done_seq = nullptr;
    uint32_t  done_seq_target = 0;
    bool      done_seq_armed = false;
    uint64_t  dcommit_clock = 0;
    std::map<std::vector<int>, uint64_t> dcommit_used;
    std::map<std::vector<int>, uint64_t> save_used;

    // Lazy deferred batch graph capture (`STRATA_GRAPH_LAZY_CAPTURE_HITS=N`, default 0):
    std::map<std::vector<int>, uint32_t> lazy_shape_hits;

    // Separate Flash16 solo/pipeline graph bank (`[2]` flash-step dimension alongside stock TopK64 solo arrays).
    struct SoloFlashGraphBank {
        cudaGraphExec_t exec[2][strata::kernels::kVerifyLongT + 1] = {};
        cudaGraphExec_t exec_nr[2][strata::kernels::kVerifyLongT + 1] = {};
        cudaGraphExec_t exec_tree[2][strata::spec::TreePlan16::kMaxT + 1] = {};
        cudaGraphExec_t exec_tree_nr[2][strata::spec::TreePlan16::kMaxT + 1] = {};
        bool launched[2][strata::kernels::kVerifyLongT + 1] = {};
        bool launched_nr[2][strata::kernels::kVerifyLongT + 1] = {};
        bool launched_tree[2][strata::spec::TreePlan16::kMaxT + 1] = {};
        bool launched_tree_nr[2][strata::spec::TreePlan16::kMaxT + 1] = {};
    };
    SoloFlashGraphBank solo_flash{};
    SoloFlashGraphBank bypass_solo_flash{};
    std::vector<SoloFlashGraphBank> cyc_solo_flash;
    int cyc_solo_flash_loaded = 0;

    static size_t destroy_solo_flash_bank(SoloFlashGraphBank& b, bool include_trees,
                                          int only_sel = -1, int max_t = 0) noexcept {
        size_t n = 0;
        const int s0 = (only_sel >= 0 && only_sel < 2) ? only_sel : 0;
        const int s1 = (only_sel >= 0 && only_sel < 2) ? (only_sel + 1) : 2;
        const int t_lim = (max_t > 0 && max_t <= strata::kernels::kVerifyLongT)
                              ? max_t
                              : strata::kernels::kVerifyLongT;
        for (int s = s0; s < s1; ++s) {
            for (int t = 0; t <= t_lim; ++t) {
                if (b.exec[s][t] != nullptr) { (void) cudaGraphExecDestroy(b.exec[s][t]); b.exec[s][t] = nullptr; ++n; }
                if (b.exec_nr[s][t] != nullptr) { (void) cudaGraphExecDestroy(b.exec_nr[s][t]); b.exec_nr[s][t] = nullptr; ++n; }
                b.launched[s][t] = false;
                b.launched_nr[s][t] = false;
            }
            if (include_trees) {
                for (int t = 0; t <= strata::spec::TreePlan16::kMaxT; ++t) {
                    if (b.exec_tree[s][t] != nullptr) { (void) cudaGraphExecDestroy(b.exec_tree[s][t]); b.exec_tree[s][t] = nullptr; ++n; }
                    if (b.exec_tree_nr[s][t] != nullptr) { (void) cudaGraphExecDestroy(b.exec_tree_nr[s][t]); b.exec_tree_nr[s][t] = nullptr; ++n; }
                    b.launched_tree[s][t] = false;
                    b.launched_tree_nr[s][t] = false;
                }
            }
        }
        return n;
    }
    std::map<std::vector<int>, uint32_t> lazy_eager_dkeys;
    bool lazy_last_staged_eager = false;

    // In-Graph MoE Verify Truncation (`STRATA_VERIFY_MOE_TRUNC_TAU > 0`, 0 B when off)
    cuda::VerifyMoeTruncDesc* h_moe_trunc = nullptr;
    cuda::VerifyMoeTruncDesc* m_moe_trunc = nullptr;

    // Deferred GPU Multi-EOS Check (`STRATA_DEFERRED_GPU_EOS=1`, 0 B when off)
    cuda::DeferredGpuEosState* h_eos = nullptr;
    cuda::DeferredGpuEosState* m_eos = nullptr;
    uint64_t                   eos_expected_seq = 0;
    bool                       eos_configured = false;

    // sm_89-only Contiguous <= 48.0 MiB Hot-Weight L2 Arena (`STRATA_L2_HOT_ARENA=1`, 0 B when off/sm_86)
    const void*                l2_hot_base = nullptr;
    size_t                     l2_hot_bytes = 0;
    bool                       eos_fast_clear_snap = false;

    // Stream-ordered IndirectSlotMapDesc[kIndirectMaxGroups] + double-buffered host staging [gid][0..1]
    // (`STRATA_INDIRECT_KNAPSACK=1`, 0 B when off)
    IndirectSlotMapDesc*           h_indirect_desc = nullptr;
    IndirectSlotMapDesc*           d_indirect_desc = nullptr;
    IndirectSlotTableDev*          d_indirect_slot_tbl = nullptr;
    IndirectSlotTableDev           h_indirect_slot_tbl_shadow{};
    bool                           indirect_slot_tbl_valid = false;
    uint64_t                       indirect_slot_tbl_epoch = 0;
    const void*                    indirect_slot_tbl_stream = nullptr;
    bool                           indirect_slot_tbl_ple_active = false;
    int64_t                        indirect_slot_tbl_gdn_start = -1;
    int64_t                        indirect_slot_tbl_qsa_start = -1;
    const strata::core::SessionState* indirect_slot_ptrs[kIndirectMaxSlots]{};
    const float*                   indirect_slot_gdn_base[kIndirectMaxSlots]{};
    int64_t                        indirect_slot_gdn_ord0[kIndirectMaxSlots]{};
    int64_t                        indirect_slot_gdn_alloc[kIndirectMaxSlots]{};
    strata::kernels::QsaAttnPools* d_indirect_row_pools = nullptr;
    int                            indirect_row_pools_nqsa = 0;
    int                            indirect_hbase_map[kIndirectMaxGroups] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int                            indirect_hbase_count = 0;
    uint8_t                        indirect_next_buf[kIndirectMaxGroups]{};
    uint8_t                        indirect_cur_buf[kIndirectMaxGroups]{};
    uint32_t                       indirect_gen_seq = 0;
    bool                           indirect_active_now = false;
    bool                           indirect_commit_active_now = false;
    int                            indirect_active_gid = 0;
    int                            indirect_active_buf = 0;
    int                            indirect_active_S = 0;
    bool                           indirect_active_keep_rows = false;
    int                            indirect_commit_gid = 0;
    int                            indirect_commit_buf = 0;

    void free_all() noexcept {
        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            stage_nf_active = false;
            h_stage_nf = nullptr;
            m_stage_nf = nullptr;
            p2p_stream = nullptr;
            p2p_fork_ev[0] = p2p_fork_ev[1] = nullptr;
            p2p_done_ev[0] = p2p_done_ev[1] = nullptr;
            d_unpack_sem_ctr = nullptr;
            d_ple_prev_b = nullptr;
            d_ple_gate_scale = nullptr;
            return;
        }
        if (stage_nf_active || h_stage_nf != nullptr) {
            VramIntegrityCanary::instance().unregister_stage_device(device);
            if (h_stage_nf != nullptr) {
                const strata::core::OnDevice on(device);
                (void) cudaFreeHost(h_stage_nf);
                h_stage_nf = nullptr;
                m_stage_nf = nullptr;
            }
            stage_nf_active = false;
        }
        if (p2p_stream != nullptr || p2p_fork_ev[0] != nullptr || p2p_done_ev[0] != nullptr ||
            p2p_fork_ev[1] != nullptr || p2p_done_ev[1] != nullptr || d_unpack_sem_ctr != nullptr) {
            const strata::core::OnDevice on(device);
            for (int i = 0; i < 2; ++i) {
                if (p2p_fork_ev[i] != nullptr) { (void) cudaEventDestroy(p2p_fork_ev[i]); p2p_fork_ev[i] = nullptr; }
                if (p2p_done_ev[i] != nullptr) { (void) cudaEventDestroy(p2p_done_ev[i]); p2p_done_ev[i] = nullptr; }
            }
            if (p2p_stream != nullptr) {
                (void) cudaStreamSynchronize(p2p_stream);
                (void) cudaStreamDestroy(p2p_stream);
                p2p_stream = nullptr;
            }
            if (d_unpack_sem_ctr != nullptr) {
                (void) cudaFree(d_unpack_sem_ctr);
                d_unpack_sem_ctr = nullptr;
            }
        }
        if (d_ple_prev_b != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFree(d_ple_prev_b);
            d_ple_prev_b = nullptr;
        }
        if (d_ple_gate_scale != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFree(d_ple_gate_scale);
            d_ple_gate_scale = nullptr;
        }
        ple_prev_slots = 0;
        ple_rewind_dc_ready = false;
        ple_rewind_dc_init_called = false;
        dec_p2p_r_pushed[0] = dec_p2p_r_pushed[1] = false;
        dec_p2p_bo_done[0] = dec_p2p_bo_done[1] = false;
        dec_p2p_window_g = 1;
        cached_hout_ptr = nullptr;
        cached_hout_is_p2p = false;
        cached_hout_mapped_ptr = nullptr;
        cached_hout_is_mapped_host = false;
        cached_hin_ptr = nullptr;
        cached_hin_is_local = false;
        if (h_ple_ids != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFreeHost(h_ple_ids);
            h_ple_ids = nullptr;
            m_ple_ids = nullptr;
        }
        if (d_epilogue_down_part != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFree(d_epilogue_down_part);
            d_epilogue_down_part = nullptr;
            epilogue_down_part_bytes = 0;
        }
        if (h_done_seq != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFreeHost(h_done_seq);
            h_done_seq = nullptr;
            m_done_seq = nullptr;
        }
        if (h_moe_trunc != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFreeHost(h_moe_trunc);
            h_moe_trunc = nullptr;
            m_moe_trunc = nullptr;
        }
        if (h_eos != nullptr) {
            const strata::core::OnDevice on(device);
            (void) cudaFreeHost(h_eos);
            h_eos = nullptr;
            m_eos = nullptr;
        }
        if (h_indirect_desc != nullptr || d_indirect_desc != nullptr ||
            d_indirect_slot_tbl != nullptr || d_indirect_row_pools != nullptr) {
            const strata::core::OnDevice on(device);
            if (h_indirect_desc != nullptr) {
                (void) cudaFreeHost(h_indirect_desc);
                h_indirect_desc = nullptr;
            }
            if (d_indirect_desc != nullptr) {
                (void) cudaFree(d_indirect_desc);
                d_indirect_desc = nullptr;
            }
            if (d_indirect_slot_tbl != nullptr) {
                (void) cudaFree(d_indirect_slot_tbl);
                d_indirect_slot_tbl = nullptr;
            }
            if (d_indirect_row_pools != nullptr) {
                (void) cudaFree(d_indirect_row_pools);
                d_indirect_row_pools = nullptr;
            }
        }
        indirect_slot_tbl_valid = false;
        indirect_slot_tbl_epoch = 0;
        indirect_slot_tbl_stream = nullptr;
        indirect_slot_tbl_ple_active = false;
        indirect_slot_tbl_gdn_start = -1;
        indirect_slot_tbl_qsa_start = -1;
        for (int i = 0; i < kIndirectMaxSlots; ++i) {
            indirect_slot_ptrs[i] = nullptr;
            indirect_slot_gdn_base[i] = nullptr;
            indirect_slot_gdn_ord0[i] = 0;
            indirect_slot_gdn_alloc[i] = 0;
        }
        indirect_row_pools_nqsa = 0;
        indirect_hbase_count = 0;
        for (int i = 0; i < kIndirectMaxGroups; ++i) {
            indirect_hbase_map[i] = -1;
            indirect_next_buf[i] = 0;
            indirect_cur_buf[i] = 0;
        }
        indirect_active_now = false;
        indirect_commit_active_now = false;
        eos_expected_seq = 0;
        eos_configured = false;
        eos_fast_clear_snap = false;
        done_seq_target = 0;
        done_seq_armed = false;
        dcommit_used.clear();
        save_used.clear();
        dcommit_clock = 0;
        lazy_shape_hits.clear();
        lazy_eager_dkeys.clear();
        lazy_last_staged_eager = false;
        {
            const strata::core::OnDevice on(device);
            (void) destroy_solo_flash_bank(solo_flash, /*include_trees=*/true);
            (void) destroy_solo_flash_bank(bypass_solo_flash, /*include_trees=*/true);
            for (size_t v = 0; v < cyc_solo_flash.size(); ++v) {
                (void) destroy_solo_flash_bank(cyc_solo_flash[v], /*include_trees=*/true);
            }
            cyc_solo_flash.clear();
            cyc_solo_flash_loaded = 0;
        }
        ple_ids_cap = 0;
    }
};

template <>
void ExtDeleter<VerifierExt>::operator()(VerifierExt* p) const noexcept {
    if (p != nullptr) {
        kv_lookahead_release_verifier_agx(p);
        p->free_all();
        delete p;
    }
}

bool validate_stage_boundaries(int64_t n_layers, const std::vector<int>& split_at,
                               const std::vector<int>& stage_devices,
                               std::vector<StageSplitBoundary>& out, std::string& err) {
    out.clear();
    if (n_layers <= 0) {
        err = "stage_split: invalid n_layers <= 0";
        return false;
    }
    const size_t n_stages = split_at.size() + 1u;
    if (stage_devices.size() != n_stages) {
        err = "stage_split: device count mismatch (" + std::to_string(stage_devices.size()) +
              " vs " + std::to_string(n_stages) + " stages)";
        return false;
    }
    int64_t prev = 0;
    out.reserve(n_stages);
    for (size_t s = 0; s < n_stages; ++s) {
        const int64_t hi = (s < split_at.size()) ? static_cast<int64_t>(split_at[s]) : n_layers;
        if (hi <= prev || hi > n_layers) {
            err = "stage_split: non-monotonic or out-of-range boundary at stage " + std::to_string(s) +
                  " ([" + std::to_string(prev) + ", " + std::to_string(hi) + "), n_layers=" +
                  std::to_string(n_layers) + ")";
            return false;
        }
        StageSplitBoundary b{};
        b.stage_idx = static_cast<int>(s);
        b.device = stage_devices[s];
        b.lb = prev;
        b.le = hi;
        b.valid = true;
        out.push_back(b);
        prev = hi;
    }
    if (prev != n_layers) {
        err = "stage_split: boundaries do not cover all layers (" + std::to_string(prev) +
              " != " + std::to_string(n_layers) + ")";
        return false;
    }
    return true;
}

BoundaryFp32Checksum compute_fp32_checksum_host(const float* data, size_t n) noexcept {
    BoundaryFp32Checksum c{};
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        const float v = data[i];
        if (!std::isfinite(v)) {
            ++c.non_finite;
            continue;
        }
        const double dv = static_cast<double>(v);
        c.sum += dv;
        c.sum_sq += dv * dv;
        c.max_abs = std::max(c.max_abs, std::fabs(dv));
        // Quantized 1e-3 hash for cross-split drift fingerprinting
        const int64_t q = static_cast<int64_t>(std::llround(dv * 1000.0));
        h ^= static_cast<uint64_t>(q);
        h *= 1099511628211ull;
    }
    c.hash64 = h;
    return c;
}

LogitKlMetrics compute_logit_kl_fp32(const float* ref_logits, const float* test_logits, size_t vocab) noexcept {
    LogitKlMetrics m{};
    if (ref_logits == nullptr || test_logits == nullptr || vocab == 0) return m;

    double max_ref = -1e300;
    double max_tst = -1e300;
    double dot = 0.0, norm_r = 0.0, norm_t = 0.0;
    int32_t argmax_r = 0, argmax_t = 0;
    for (size_t i = 0; i < vocab; ++i) {
        const double r = static_cast<double>(ref_logits[i]);
        const double t = static_cast<double>(test_logits[i]);
        if (!std::isfinite(r) || !std::isfinite(t)) {
            m.finite = false;
            return m;
        }
        if (r > max_ref) { max_ref = r; argmax_r = static_cast<int32_t>(i); }
        if (t > max_tst) { max_tst = t; argmax_t = static_cast<int32_t>(i); }
        m.max_abs_diff = std::max(m.max_abs_diff, std::fabs(r - t));
        dot += r * t;
        norm_r += r * r;
        norm_t += t * t;
    }

    double z_ref = 0.0, z_tst = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        z_ref += std::exp(static_cast<double>(ref_logits[i]) - max_ref);
        z_tst += std::exp(static_cast<double>(test_logits[i]) - max_tst);
    }
    const double log_z_ref = max_ref + std::log(z_ref);
    const double log_z_tst = max_tst + std::log(z_tst);

    double kl = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        const double log_p = static_cast<double>(ref_logits[i]) - log_z_ref;
        const double log_q = static_cast<double>(test_logits[i]) - log_z_tst;
        const double p = std::exp(log_p);
        if (p > 1e-30) kl += p * (log_p - log_q);
    }

    m.kl_div = std::max(0.0, kl);
    m.cosine_sim = (norm_r > 0.0 && norm_t > 0.0) ? (dot / (std::sqrt(norm_r) * std::sqrt(norm_t))) : 0.0;
    m.top1_ref = argmax_r;
    m.top1_test = argmax_t;
    m.top1_match = (argmax_r == argmax_t);
    m.finite = std::isfinite(m.kl_div);
    return m;
}

namespace {

std::mutex g_registered_stages_mu;
std::vector<int64_t> g_registered_stage_lbs;

void register_stage_lb_agx(int64_t lb) noexcept {
    if (lb < 0) return;
    std::lock_guard<std::mutex> lk(g_registered_stages_mu);
    if (std::find(g_registered_stage_lbs.begin(), g_registered_stage_lbs.end(), lb) ==
        g_registered_stage_lbs.end()) {
        g_registered_stage_lbs.push_back(lb);
    }
}

int registered_stage_count_agx() noexcept {
    std::lock_guard<std::mutex> lk(g_registered_stages_mu);
    return static_cast<int>(g_registered_stage_lbs.size());
}

}  // namespace

void verifier_on_init_agx(ExtPtr<VerifierExt>& ext, int device, int64_t lb, int64_t le,
                          const strata::core::WeightTable& wt, std::string& err) {
    if (!ext) ext.reset(new VerifierExt());
    ext->device = device;
    ext->lb = lb;
    ext->le = le;
    global_stage_hop_registry().register_stage(lb, device);
    register_stage_lb_agx(lb);
    {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess) {
            ext->cc = maj * 10 + min;
        } else {
            (void) cudaGetLastError();
            ext->cc = 0;
        }
    }
    if (ext->cc >= 80) {
        const strata::core::OnDevice on(device);
        strata::agx::cuda::prewarm_t32_dense_2cta_carveout(device);
    }

    // Idempotent per-stage 310/310 LoRA preparation (covers all stages [lb, le) even if Prefill did not init this stage).
    if (LoraRuntime::instance().loaded()) {
        std::string lora_err;
        if (!LoraRuntime::instance().prepare_stage(wt, device, lb, le, lora_err)) {
            err = lora_err;
            return;
        }
    }

    // Allocate small mapped pinned buffer (8 KiB) for GPU-side Distributed BF16 PLE VRAM gather inside graphs.
    if (ext->h_ple_ids == nullptr) {
        const strata::core::OnDevice on(device);
        constexpr int64_t kPleIdsCap = 2048;
        void* hp = nullptr;
        void* dp = nullptr;
        if (cudaHostAlloc(&hp, static_cast<size_t>(kPleIdsCap) * sizeof(uint32_t),
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
            ext->h_ple_ids = static_cast<uint32_t*>(hp);
            ext->m_ple_ids = static_cast<uint32_t*>(dp);
            ext->ple_ids_cap = kPleIdsCap;
        } else {
            if (hp != nullptr) (void) cudaFreeHost(hp);
            (void) cudaGetLastError();
        }
    }
    // Layer-1 & Layer-2 Non-ECC VRAM Integrity Guard (strictly opt-in STRATA_VRAM_INTEGRITY_CANARY=1).
    if (VramIntegrityCanary::instance().enabled()) {
        const int st_idx = global_stage_hop_registry().stage_index_for_lb(lb);
        (void) VramIntegrityCanary::instance().register_stage(st_idx, device, lb, le, &wt);
        if (ext->h_stage_nf == nullptr) {
            const strata::core::OnDevice on(device);
            void* hp = nullptr;
            void* mp = nullptr;
            const size_t nf_bytes = static_cast<size_t>(kVramStageNfBlocks) * sizeof(VramStageNfBlockOut);
            if (cudaHostAlloc(&hp, nf_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&mp, hp, 0) == cudaSuccess) {
                ext->h_stage_nf = static_cast<VramStageNfBlockOut*>(hp);
                ext->m_stage_nf = static_cast<VramStageNfBlockOut*>(mp);
                for (uint32_t b = 0; b < kVramStageNfBlocks; ++b) {
                    ext->h_stage_nf[b].counts_and_flags = 0u;
                    ext->h_stage_nf[b].first_bad_idx = 0xFFFFFFFFu;
                }
                ext->stage_nf_active = true;
                VramIntegrityCanary::instance().register_stage_nf_buffer(st_idx, device, lb, le, "", ext->h_stage_nf);
            } else {
                if (hp != nullptr) (void) cudaFreeHost(hp);
                (void) cudaGetLastError();
            }
        }
    }
    // Pre-allocate fused decode epilogue 0-ULP workspace strictly outside CUDA graph capture (270 KiB).
    if (env().dec_fuse_epilogue_q8 && ext->d_epilogue_down_part == nullptr) {
        const strata::core::OnDevice on(device);
        const size_t bytes = kDecodeEpilogueWorkspaceBytes;
        void* dp = nullptr;
        if (cudaMalloc(&dp, bytes) == cudaSuccess) {
            (void) cudaMemset(dp, 0, bytes);
            ext->d_epilogue_down_part = static_cast<float*>(dp);
            ext->epilogue_down_part_bytes = bytes;
        } else {
            (void) cudaGetLastError();
        }
    }
    // Pre-allocate 1 KiB 2-stage SM-saturated PLE postops gate/scale scratch on Stage 0 outside graph capture.
    if (lb == 0 && (env().ple_postops_fast || env().ple_history_rewind || env().indirect_knapsack) && ext->d_ple_gate_scale == nullptr) {
        const strata::core::OnDevice on(device);
        const size_t gs_bytes = static_cast<size_t>(strata::kernels::kWindowMaxT) *
                                static_cast<size_t>(strata::core::kCompiledGeometry.hc) * 2u * sizeof(float);
        void* gp = nullptr;
        if (cudaMalloc(&gp, gs_bytes) == cudaSuccess) {
            (void) cudaMemset(gp, 0, gs_bytes);
            ext->d_ple_gate_scale = static_cast<float*>(gp);
        } else {
            (void) cudaGetLastError();
        }
    }
    // Pre-create dedicated non-blocking P2P/WC side stream + fork/done events + unpack sem counter strictly
    // outside graph capture when STRATA_DEC_P2P_DIRECT=1, STRATA_DEC_P2P_DIRECT_W32=1, or
    // STRATA_SM86_WDDM_LOCKFREE_DEC=1 (0 resources when default=0 or STRATA_DEC_HANDOFF_BF16=1).
    if ((env().dec_p2p_direct || env().dec_p2p_direct_w32 || prefill_env().sm86_wddm_lockfree_dec) &&
        !env().dec_handoff_bf16 && ext->cc >= 80 && ext->p2p_stream == nullptr) {
        const strata::core::OnDevice on(device);
        void* uctr = nullptr;
        const bool ok =
            cudaStreamCreateWithFlags(&ext->p2p_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&ext->p2p_fork_ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ext->p2p_fork_ev[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ext->p2p_done_ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ext->p2p_done_ev[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaMalloc(&uctr, 16) == cudaSuccess &&
            cudaMemset(uctr, 0, 16) == cudaSuccess &&
            cudaStreamSynchronize(nullptr) == cudaSuccess;
        if (ok) {
            ext->d_unpack_sem_ctr = static_cast<uint32_t*>(uctr);
        } else {
            (void) cudaGetLastError();
            if (uctr != nullptr) (void) cudaFree(uctr);
            for (int i = 0; i < 2; ++i) {
                if (ext->p2p_fork_ev[i]) { (void) cudaEventDestroy(ext->p2p_fork_ev[i]); ext->p2p_fork_ev[i] = nullptr; }
                if (ext->p2p_done_ev[i]) { (void) cudaEventDestroy(ext->p2p_done_ev[i]); ext->p2p_done_ev[i] = nullptr; }
            }
            if (ext->p2p_stream) { (void) cudaStreamDestroy(ext->p2p_stream); ext->p2p_stream = nullptr; }
        }
    }
    // Pre-allocate capture-safe QSA FlashDecoding work-stealing workspace strictly outside graph capture.
    if (env().qsa_splitkv_worksteal || env().qsa_worksteal_t32) {
        (void) qsa_flashdec_worksteal_prepare_agx(device);
    }
    // Note: post-logits Top-64 scan is retired (true zero-DRAM head requires fused LM-head GEMV),
    // so we intentionally do not allocate unused d_top_ids/d_top_vals buffers here.
    // Pre-allocate CUDA-graph-capturable QSA Indexer TC scratch (0 B when STRATA_QSA_INDEXER_TC=0).
    (void) cuda::qsa_indexer_tc_prepare_scratch(device, 32, 65538);
    // Pre-allocate CUDA-graph-capturable Zero-Shadow QSA TC scratch (0 B when default 0 or cc < 80).
    if (env().qsa_indexer_tc_zeroshadow > kQsaZsOff && ext->cc >= 80) {
        (void) cuda::qsa_zs_prepare_scratch(device, kQsaTcMaxQueries, 65538);
    }
    // Unified L2 persistence arbiter (single cudaDeviceSetLimit owner per device; missProp=Normal),
    // sm_89-only contiguous <= 48.0 MiB L2HotArena binding (clean no-op on sm_86/WDDM), and
    // W64_TC L2::evict_first symbol pre-sync strictly outside CUDA Graph capture.
    const void* hot_base = nullptr;
    size_t hot_bytes = 0u;
    size_t hot_count = 0u;
    const DeviceProfile dev_prof = device_profile_agx(device);
    const bool hot_arch_ok =
        dev_prof.is_initialized()
            ? (dev_prof.is_cuda() && dev_prof.cc >= 89 && !dev_prof.is_wddm())
            : (ext->cc >= 89);
    const bool hot_arena_ok =
        hot_arch_ok &&
        l2_hot_arena_query_device_agx(device, hot_base, hot_bytes, &hot_count) &&
        hot_base != nullptr && hot_bytes > 0u && hot_bytes <= kL2HotArenaHardCapBytes;
    const bool split_l2_on = env().l2_persist_split || hot_arena_ok;
    const int64_t hot_ceil_mib =
        static_cast<int64_t>((hot_bytes + (size_t(1) << 20) - 1u) >> 20);
    const int64_t split_l2_mib =
        hot_arena_ok ? hot_ceil_mib : env().l2_persist_split_mib;
    const size_t armed_set_aside = l2_arbiter_init_device_agx(device, split_l2_on, split_l2_mib);
    if (hot_arena_ok && armed_set_aside > 0u) {
        ext->l2_hot_base  = hot_base;
        ext->l2_hot_bytes = hot_bytes;
        std::fprintf(stderr,
                     "[strata-agx] l2_hot_arena: verifier bound dev=%d (sm_%d, slab=%.3f MiB <= 48.000 MiB, "
                     "tensors=%zu, req=%lld MiB, set_aside=%.2f MiB, hitRatio=%.4f, missProp=Normal)\n",
                     device,
                     dev_prof.cc > 0 ? dev_prof.cc : ext->cc,
                     static_cast<double>(hot_bytes) / 1048576.0,
                     hot_count,
                     static_cast<long long>(hot_ceil_mib),
                     static_cast<double>(armed_set_aside) / 1048576.0,
                     (hot_bytes <= armed_set_aside) ? 1.0 : (static_cast<double>(armed_set_aside) / static_cast<double>(hot_bytes)));
    } else {
        ext->l2_hot_base  = nullptr;
        ext->l2_hot_bytes = 0u;
    }
    sm86_sync_w64_l2_ef_dev(device);
    // Pre-allocate CUDA-graph-capturable INT4 s4 coarse QSA scratch (0 B when off or Zero-Shadow active).
    if (env().qsa_coarse_s4 > 0 && env().qsa_indexer_tc_zeroshadow == kQsaZsOff && ext->cc >= 80) {
        (void) cuda::agx_qsa_s4_prepare_scratch(device, kQsaTcMaxQueries, 65538);
    }
    // Pre-allocate mapped host-pinned MoE verify truncation / canonical pad descriptor outside CUDA graph capture (0 B when off).
    if ((env().verify_moe_trunc_tau > 0.0f || env().graph_collapse_mode >= 2) && ext->h_moe_trunc == nullptr) {
        const strata::core::OnDevice on(device);
        void* hp = nullptr;
        void* mp = nullptr;
        if (cudaHostAlloc(&hp, sizeof(cuda::VerifyMoeTruncDesc),
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&mp, hp, 0) == cudaSuccess) {
            std::memset(hp, 0, sizeof(cuda::VerifyMoeTruncDesc));
            ext->h_moe_trunc = static_cast<cuda::VerifyMoeTruncDesc*>(hp);
            ext->m_moe_trunc = static_cast<cuda::VerifyMoeTruncDesc*>(mp);
        } else {
            if (hp != nullptr) (void) cudaFreeHost(hp);
            (void) cudaGetLastError();
        }
    }
    // Pre-allocate mapped host-pinned deferred GPU EOS state outside CUDA graph capture (0 B when off).
    if (env().deferred_gpu_eos && ext->h_eos == nullptr) {
        const strata::core::OnDevice on(device);
        void* hp = nullptr;
        void* mp = nullptr;
        if (cudaHostAlloc(&hp, sizeof(cuda::DeferredGpuEosState),
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&mp, hp, 0) == cudaSuccess) {
            std::memset(hp, 0, sizeof(cuda::DeferredGpuEosState));
            ext->h_eos = static_cast<cuda::DeferredGpuEosState*>(hp);
            ext->m_eos = static_cast<cuda::DeferredGpuEosState*>(mp);
        } else {
            if (hp != nullptr) (void) cudaFreeHost(hp);
            (void) cudaGetLastError();
        }
    }
}

void verifier_on_destroy_agx(ExtPtr<VerifierExt>& ext) noexcept {
    if (ext) {
        cuda::qsa_indexer_tc_release_device(ext->device);
        cuda::qsa_zs_release_device(ext->device);
        cuda::agx_qsa_s4_release_device(ext->device);
        l2_arbiter_teardown_device_agx(ext->device);
        split_l2_teardown_device_agx(ext->device);
    }
    ext.reset();
}

bool verifier_sm86_l2_begin_window_agx(ExtPtr<VerifierExt>& ext, const void* base_ptr,
                                       size_t hot_bytes, void* stream) noexcept {
    if (!ext || stream == nullptr) return false;
    if (ext->l2_hot_base != nullptr && ext->l2_hot_bytes >= kL2ArbiterLineBytes) {
        const int64_t hot_ceil_mib =
            static_cast<int64_t>((ext->l2_hot_bytes + (size_t(1) << 20) - 1u) >> 20);
        return l2_arbiter_apply_window_agx(
            ext->device, stream, ext->l2_hot_base, ext->l2_hot_bytes,
            /*split_l2_enable=*/true, hot_ceil_mib);
    }
    if (base_ptr == nullptr || hot_bytes < kL2ArbiterLineBytes) {
        return false;
    }
    const bool enabled =
        (prefill_env().sm86_l2_persist_kib > 0) || (env().l2_persist_mib > 0ull) || env().l2_persist_split;
    if (!enabled) return false;
    return l2_arbiter_apply_window_agx(
        ext->device, stream, base_ptr, hot_bytes, env().l2_persist_split, env().l2_persist_split_mib);
}

void verifier_sm86_l2_end_window_agx(ExtPtr<VerifierExt>& ext, void* stream) noexcept {
    if (!ext || stream == nullptr) return;
    const bool hot_active = (ext->l2_hot_base != nullptr && ext->l2_hot_bytes >= kL2ArbiterLineBytes);
    const bool enabled =
        hot_active || (prefill_env().sm86_l2_persist_kib > 0) || (env().l2_persist_mib > 0ull) || env().l2_persist_split;
    if (!enabled) return;
    l2_arbiter_reset_window_agx(ext->device, stream);
}

bool verifier_ple_early_stage_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    if (!env().ple_early_stage || !ext || ext->h_ple_ids == nullptr) return false;
    bool active = ple_compact_active_agx();
    if (!active) {
        DistributedPleVramCache* cache = active_ple_vram_cache_ptr();
        active = (cache != nullptr && cache->active());
    }
    if (active) {
        static std::atomic<bool> s_logged_ple_early{false};
        if (!s_logged_ple_early.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] ple_early_stage: active\n");
        }
    }
    return active;
}

bool verifier_stage_ple_ids_agx(const ExtPtr<VerifierExt>& ext, const uint32_t* ple_rows,
                                int64_t n_total_rows) noexcept {
    DistributedPleVramCache* cache = active_ple_vram_cache_ptr();
    const bool any_active = ple_compact_active_agx() || (cache != nullptr && cache->active());
    if (!any_active || !ext || ext->h_ple_ids == nullptr ||
        ple_rows == nullptr || n_total_rows <= 0 || n_total_rows > ext->ple_ids_cap) {
        return false;
    }
    std::memcpy(ext->h_ple_ids, ple_rows, static_cast<size_t>(n_total_rows) * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

bool verifier_try_ple_vram_gather_agx(const ExtPtr<VerifierExt>& ext, const uint32_t* d_row_ids,
                                      int64_t n_total_rows, float* d_ple_out, void* stream) noexcept {
    const bool using_staged = (d_row_ids == nullptr);
    const uint32_t* ids = using_staged ? (ext ? ext->m_ple_ids : nullptr) : d_row_ids;
    if (ids == nullptr || d_ple_out == nullptr || n_total_rows <= 0) return false;
    if (using_staged && (!ext || n_total_rows > ext->ple_ids_cap)) return false;
    if (ple_compact_active_agx()) {
        return ple_compact_gather_agx(ids, n_total_rows, d_ple_out, stream);
    }
    DistributedPleVramCache* cache = active_ple_vram_cache_ptr();
    if (cache == nullptr || !cache->active()) return false;
    cuda::ple_gather_hybrid_vram_uva_agx(ids, n_total_rows, cache->dev_desc(), d_ple_out, stream);
    return true;
}

void verifier_maybe_install_ple_agx(ExtPtr<VerifierExt>& ext, void* stream) noexcept {
    (void) ext;
    if (ple_compact_active_agx()) {
        ple_compact_maybe_install_agx(stream);
        return;
    }
    DistributedPleVramCache* cache = active_ple_vram_cache_ptr();
    if (cache != nullptr && cache->active()) {
        cache->maybe_install_promoted(stream);
    }
}

namespace {

bool ple_rewind_active_for_mode(const ExtPtr<VerifierExt>& ext, bool batch_rec, bool tree_rec) noexcept {
    if (!ext || ext->cc < 80 || tree_rec) return false;
    if (batch_rec && ext->ple_rewind_dc_init_called) {
        return ext->ple_rewind_dc_ready && ext->d_ple_prev_b != nullptr;
    }
    if (!env().ple_history_rewind) return false;
    return !batch_rec || ext->d_ple_prev_b != nullptr;
}

}  // namespace

bool verifier_ensure_ple_prev_b_agx(ExtPtr<VerifierExt>& ext, size_t n_slots, void* stream) noexcept {
    if (!env().ple_history_rewind || !ext || ext->cc < 80 || n_slots == 0) return false;
    if (ext->ple_rewind_dc_init_called && !ext->ple_rewind_dc_ready) return false;
    if (ext->d_ple_prev_b != nullptr && ext->ple_prev_slots >= n_slots) return true;
    const strata::core::OnDevice on(ext->device);
    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
        if (ce != cudaSuccess || st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const size_t hs = static_cast<size_t>(strata::kernels::NG_HIST) *
                      static_cast<size_t>(strata::kernels::NG_HC_DIM);
    const size_t bytes = n_slots * hs * sizeof(float);
    void* dp = nullptr;
    if (cudaMalloc(&dp, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (ext->d_ple_prev_b != nullptr) {
        (void) cudaFree(ext->d_ple_prev_b);
    }
    ext->d_ple_prev_b = static_cast<float*>(dp);
    ext->ple_prev_slots = n_slots;
    ext->indirect_slot_tbl_epoch = 0;
    indirect_slot_table_bump_epoch_agx();
    return true;
}

int64_t verifier_ple_row_floats_agx(const ExtPtr<VerifierExt>& ext, int64_t full_hs) noexcept {
    if (ext && ext->ple_rewind_dc_ready && ext->d_ple_prev_b != nullptr) {
        return static_cast<int64_t>(strata::kernels::NG_HC_DIM);
    }
    return full_hs;
}

bool verifier_try_ple_postops_slot_batch_agx(const ExtPtr<VerifierExt>& ext, const float* projected_key,
                                             float* hidden, const float* value, float* const* histories,
                                             const float* norm_key, const float* norm_query,
                                             const float* norm_conv, const uint16_t* conv1d_f16,
                                             int T, float* snap_base, void* stream,
                                             int tb, const int* brow_tb,
                                             bool keep_rows, bool tree_rec) noexcept {
    if (!ext || T <= 0 || T > strata::kernels::kWindowMaxT) return false;
    const size_t hs = static_cast<size_t>(strata::kernels::NG_HIST) *
                      static_cast<size_t>(strata::kernels::NG_HC_DIM);
    const size_t hcd = static_cast<size_t>(strata::kernels::NG_HC_DIM);
    if (ple_rewind_active_for_mode(ext, /*batch_rec=*/true, tree_rec) &&
        (keep_rows || brow_tb != nullptr)) {
        float* prev_h[strata::kernels::kWindowMaxT] = {};
        if (!keep_rows) {
            for (int i = 0; i < T; ++i) {
                const int b = brow_tb[i];
                if (b < 0 || static_cast<size_t>(b) >= ext->ple_prev_slots) return false;
                prev_h[i] = ext->d_ple_prev_b + static_cast<size_t>(b) * hs;
            }
        }
        float* norm_out = (keep_rows || snap_base == nullptr) ? nullptr : (snap_base + static_cast<size_t>(tb) * hcd);
        return cuda::try_ple_postops_slot_batch_rewind_agx(
            projected_key, hidden, value, histories, keep_rows ? nullptr : prev_h,
            norm_key, norm_query, norm_conv, conv1d_f16, T, norm_out, ext->cc, stream, ext->d_ple_gate_scale);
    }
    if (ext->ple_rewind_dc_ready || !env().ple_postops_fast || ext->cc < 89) return false;
    float* full_snap = (keep_rows || snap_base == nullptr) ? nullptr : (snap_base + static_cast<size_t>(tb) * hs);
    return cuda::try_ple_postops_slot_batch_24cta_sm89(
        projected_key, hidden, value, histories, norm_key, norm_query, norm_conv, conv1d_f16,
        T, full_snap, ext->cc, stream, ext->d_ple_gate_scale);
}

bool verifier_try_ple_postops_solo_agx(const ExtPtr<VerifierExt>& ext, const float* projected_key,
                                       float* hidden, const float* value, float* history,
                                       const float* norm_key, const float* norm_query,
                                       const float* norm_conv, const uint16_t* conv1d_f16,
                                       int T, float* snap_base, void* stream,
                                       int tb, bool tree_rec) noexcept {
    if (!ext || history == nullptr || T <= 0 || T > strata::kernels::kWindowMaxT) return false;
    float* histories[strata::kernels::kWindowMaxT];
    for (int t = 0; t < T; ++t) histories[t] = history;
    const size_t hs = static_cast<size_t>(strata::kernels::NG_HIST) *
                      static_cast<size_t>(strata::kernels::NG_HC_DIM);
    const size_t hcd = static_cast<size_t>(strata::kernels::NG_HC_DIM);
    if (ple_rewind_active_for_mode(ext, /*batch_rec=*/false, tree_rec)) {
        float* norm_out = (snap_base == nullptr) ? nullptr : (snap_base + static_cast<size_t>(tb) * hcd);
        return cuda::try_ple_postops_slot_batch_rewind_agx(
            projected_key, hidden, value, histories, nullptr,
            norm_key, norm_query, norm_conv, conv1d_f16, T, norm_out, ext->cc, stream, ext->d_ple_gate_scale);
    }
    if (!env().ple_postops_fast || ext->cc < 89) return false;
    float* full_snap = (snap_base == nullptr) ? nullptr : (snap_base + static_cast<size_t>(tb) * hs);
    return cuda::try_ple_postops_slot_batch_24cta_sm89(
        projected_key, hidden, value, histories, norm_key, norm_query, norm_conv, conv1d_f16,
        T, full_snap, ext->cc, stream, ext->d_ple_gate_scale);
}

void verifier_ple_rewind_save_prev_row_agx(const ExtPtr<VerifierExt>& ext, bool batch_rec, bool tree_rec,
                                           bool keep_rows, const int* brow, int tb, int t,
                                           const float* hist, void* stream) noexcept {
    if (!batch_rec || keep_rows || brow == nullptr || hist == nullptr || stream == nullptr) return;
    if (!ple_rewind_active_for_mode(ext, /*batch_rec=*/true, tree_rec)) return;
    const int b = brow[t];
    if (b < 0 || static_cast<size_t>(b) >= ext->ple_prev_slots) return;
    // Save pre-window history strictly on the first row owned by slot `b` in `[tb, t]`.
    for (int j = tb; j < t; ++j) {
        if (brow[j] == b) return;
    }
    const size_t hs = static_cast<size_t>(strata::kernels::NG_HIST) *
                      static_cast<size_t>(strata::kernels::NG_HC_DIM);
    (void) cudaMemcpyAsync(ext->d_ple_prev_b + static_cast<size_t>(b) * hs,
                           hist, hs * sizeof(float), cudaMemcpyDeviceToDevice,
                           static_cast<cudaStream_t>(stream));
}

bool verifier_try_ple_rewind_save_row_agx(const ExtPtr<VerifierExt>& ext, bool batch_rec, bool tree_rec,
                                          float* ple_hsnap, int t, const float* normalized,
                                          void* stream) noexcept {
    if (!ple_rewind_active_for_mode(ext, batch_rec, tree_rec)) return false;
    if (ple_hsnap == nullptr || normalized == nullptr || stream == nullptr || t < 0) return false;
    const size_t hcd = static_cast<size_t>(strata::kernels::NG_HC_DIM);
    return cudaMemcpyAsync(ple_hsnap + static_cast<size_t>(t) * hcd,
                           normalized, hcd * sizeof(float), cudaMemcpyDeviceToDevice,
                           static_cast<cudaStream_t>(stream)) == cudaSuccess;
}

bool verifier_try_ple_rewind_commit_solo_agx(const ExtPtr<VerifierExt>& ext, float* dst_hist,
                                             const float* hist_snap, int max_t,
                                             const int32_t* commit_buf, void* stream) noexcept {
    if (!ple_rewind_active_for_mode(ext, /*batch_rec=*/false, /*tree_rec=*/false)) return false;
    if (dst_hist == nullptr || hist_snap == nullptr || commit_buf == nullptr || max_t <= 0) return false;
    const int dim = static_cast<int>(strata::kernels::NG_HC_DIM);
    const size_t hs = static_cast<size_t>(strata::kernels::NG_HIST) * static_cast<size_t>(dim);
    const float* prev_hist = hist_snap + static_cast<size_t>(max_t) * hs;
    // Pass `commit_buf + 0` (`accepted` count), NEVER `commit_buf + 1` (`accepted - 1`)
    const bool ok = cuda::try_ple_history_rewind_commit_solo_agx(
        dst_hist, prev_hist, hist_snap, commit_buf, max_t, dim, stream);
    if (ok) {
        static std::atomic<bool> s_logged_ple_rewind_solo{false};
        if (!s_logged_ple_rewind_solo.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] ple_history_rewind: active (dev=%d, mode=solo, row_floats=%d)\n",
                         ext->device, dim);
        }
    }
    return ok;
}

bool verifier_try_ple_rewind_commit_batch_agx(const ExtPtr<VerifierExt>& ext,
                                              const std::vector<strata::core::SessionState*>& slots,
                                              const int* rows, int S, int hbase,
                                              const float* norm_base, const int32_t* commit_buf,
                                              int64_t CB, void* stream) noexcept {
    if (!ple_rewind_active_for_mode(ext, /*batch_rec=*/true, /*tree_rec=*/false)) return false;
    if (rows == nullptr || S <= 0 || hbase < 0 || norm_base == nullptr || commit_buf == nullptr ||
        CB <= 0 || stream == nullptr) {
        return false;
    }
    const int dim = static_cast<int>(strata::kernels::NG_HC_DIM);
    const size_t hs = static_cast<size_t>(strata::kernels::NG_HIST) * static_cast<size_t>(dim);
    const float* norm_win = norm_base + static_cast<size_t>(hbase) * static_cast<size_t>(dim);
    auto aligned16 = [](const void* p) noexcept -> bool {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
    };
    if (!aligned16(norm_win)) return false;

    // Pre-validate every run in rows[0..S) BEFORE launching any chunk so a late run error
    // never leaves an earlier chunk launched before returning false.
    for (int t = 0; t < S;) {
        const int first = t;
        const int b = rows[first];
        while (t < S && rows[t] == b) ++t;
        const int run_len = t - first;
        if (b < 0 || static_cast<size_t>(b) >= slots.size() || slots[static_cast<size_t>(b)] == nullptr ||
            static_cast<size_t>(b) >= ext->ple_prev_slots || slots[static_cast<size_t>(b)]->ple_hist == nullptr ||
            !aligned16(slots[static_cast<size_t>(b)]->ple_hist) ||
            !aligned16(ext->d_ple_prev_b + static_cast<size_t>(b) * hs) ||
            first > 32767 || run_len <= 0 || run_len > 32767) {
            return false;
        }
    }

    PleRewindGroupsAgx batch{};
    int seen_slots[strata::kernels::kWindowMaxT] = {};
    auto flush_batch = [&]() -> bool {
        if (batch.n_groups <= 0) return true;
        const bool ok = cuda::try_ple_history_rewind_commit_groups_agx(batch, norm_win, dim, stream);
        batch = PleRewindGroupsAgx{};
        return ok;
    };

    for (int t = 0; t < S;) {
        const int first = t;
        const int b = rows[first];
        while (t < S && rows[t] == b) ++t;
        bool dup = false;
        for (int j = 0; j < batch.n_groups; ++j) {
            if (seen_slots[j] == b) { dup = true; break; }
        }
        if (dup || batch.n_groups >= strata::kernels::kWindowMaxT) {
            if (!flush_batch()) return false;
        }
        const int idx = batch.n_groups++;
        seen_slots[idx]       = b;
        batch.dst_hist[idx]   = slots[static_cast<size_t>(b)]->ple_hist;
        batch.prev_hist[idx]  = ext->d_ple_prev_b + static_cast<size_t>(b) * hs;
        // Pass `commit_buf + b*CB + 0` (`accepted` count), NEVER `+ 1`!
        batch.keep_ptr[idx]   = commit_buf + static_cast<size_t>(b) * static_cast<size_t>(CB);
        batch.first_row[idx]  = static_cast<int16_t>(first);
        batch.run_len[idx]    = static_cast<int16_t>(t - first);
    }
    const bool ok = flush_batch();
    if (ok) {
        static std::atomic<bool> s_logged_ple_rewind_batch{false};
        if (!s_logged_ple_rewind_batch.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] ple_history_rewind: active (dev=%d, mode=batch, S=%d, row_floats=%d)\n",
                         ext->device, S, dim);
        }
    }
    return ok;
}

void verifier_dc_stage_counts_agx(const strata::core::ModelGeometry& g, int64_t lb, int64_t le,
                                  bool has_ple, int rows,
                                  uint64_t& nG_local, uint64_t& nQ_local, uint64_t& nH_floats) noexcept {
    int64_t gdn = 0, qsa = 0;
    const int64_t lo = std::max<int64_t>(0, lb);
    const int64_t hi = std::min<int64_t>(g.n_layers, le);
    for (int64_t l = lo; l < hi; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++qsa;
        else ++gdn;
    }
    nG_local = static_cast<uint64_t>(std::max<int64_t>(gdn, 1));
    nQ_local = static_cast<uint64_t>(std::max<int64_t>(qsa, 1));
    const uint64_t hs = static_cast<uint64_t>(strata::kernels::NG_HIST) * static_cast<uint64_t>(strata::kernels::NG_HC_DIM);
    nH_floats = has_ple ? (static_cast<uint64_t>(std::max(1, rows)) * hs) : 1ull;
}

void verifier_dc_stage_counts_agx(ExtPtr<VerifierExt>& ext, const strata::core::ModelGeometry& g,
                                  int64_t lb, int64_t le, bool has_ple, int rows, size_t n_slots,
                                  uint64_t& nG_local, uint64_t& nQ_local, uint64_t& nH_floats) noexcept {
    verifier_dc_stage_counts_agx(g, lb, le, has_ple, rows, nG_local, nQ_local, nH_floats);
    if (!ext || !has_ple) return;
    ext->ple_rewind_dc_ready = false;
    ext->ple_rewind_dc_init_called = false;
    if (env().ple_history_rewind && ext->cc >= 80 && n_slots > 0) {
        if (verifier_ensure_ple_prev_b_agx(ext, n_slots)) {
            ext->ple_rewind_dc_ready = true;
            nH_floats = static_cast<uint64_t>(std::max(1, rows)) *
                        static_cast<uint64_t>(strata::kernels::NG_HC_DIM);
            static std::atomic<bool> s_logged_ple_rewind_dc{false};
            if (!s_logged_ple_rewind_dc.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] ple_history_rewind: active (dev=%d, mode=deferred, slots=%zu, dc_rows=%d, row_floats=%d)\n",
                             ext->device, n_slots, std::max(1, rows),
                             static_cast<int>(strata::kernels::NG_HC_DIM));
            }
        }
    }
    ext->ple_rewind_dc_init_called = true;
}

VerifierStageArenaPlan verifier_compute_stage_arena_agx(
    const strata::core::ModelGeometry& g, int64_t lb, int64_t le,
    uint64_t global_nG, uint64_t global_nQ, bool force_loop_loaded) noexcept {
    VerifierStageArenaPlan plan{};
    bool loop_loaded = force_loop_loaded;
#ifdef STRATA_WITH_LOOP
    loop_loaded = loop_loaded || strata::kernels::loop_adapter().loaded();
#endif
    const int64_t lo = std::max<int64_t>(0, lb);
    const int64_t hi = (le < 0) ? g.n_layers : std::min<int64_t>(g.n_layers, le);
    if (loop_loaded || (lo <= 0 && hi >= g.n_layers)) {
        plan.nG_alloc = std::max<uint64_t>(global_nG, 1ull);
        plan.nQ_alloc = std::max<uint64_t>(global_nQ, 1ull);
        plan.g0 = 0;
        plan.q0 = 0;
        return plan;
    }
    int64_t g0 = 0, q0 = 0, nG_loc = 0, nQ_loc = 0;
    for (int64_t l = 0; l < lo; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++q0;
        else ++g0;
    }
    for (int64_t l = lo; l < hi; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++nQ_loc;
        else ++nG_loc;
    }
    plan.nG_alloc = static_cast<uint64_t>(std::max<int64_t>(nG_loc, 1));
    plan.nQ_alloc = static_cast<uint64_t>(std::max<int64_t>(nQ_loc, 1));
    plan.g0 = g0;
    plan.q0 = q0;
    return plan;
}

int verifier_wide_attn_rows_limit_agx(int upstream_lim, int max_t) noexcept {
    if (env().spec_row_budget > 0 || env().qsa_worksteal_t32) return std::max(upstream_lim, max_t);
    if (env().piped_mtp_wide) {
        const int cap = (env().piped_mtp_wide_cap > 0) ? env().piped_mtp_wide_cap : max_t;
        return std::min(max_t, std::max(upstream_lim, cap));
    }
    return upstream_lim;
}

bool verifier_try_qsa_fused_q_norm_rope_fwht_agx(const float* qfull, int src_stride, const float* w_norm,
                                                 float* qout, int n_rows, int head_dim, int n_rot, float eps,
                                                 const strata::kernels::RopeScaling& rs, const int32_t* pos,
                                                 bool kv_rot, void* stream) noexcept {
    return cuda::try_qsa_fused_q_norm_rope_fwht_agx(qfull, src_stride, w_norm, qout, n_rows, head_dim, n_rot,
                                                    eps, rs, pos, kv_rot, stream);
}

bool verifier_try_qsa_fused_kv_norm_rope_fwht_agx(float* kcur, float* vcur, const float* w_knorm,
                                                  int n_rows, int head_dim, int n_rot, float eps,
                                                  const strata::kernels::RopeScaling& rs, const int32_t* pos_k,
                                                  bool kv_rot, bool kv_hybrid, void* stream) noexcept {
    return cuda::try_qsa_fused_kv_norm_rope_fwht_agx(kcur, vcur, w_knorm, n_rows, head_dim, n_rot,
                                                     eps, rs, pos_k, kv_rot, kv_hybrid, stream);
}

namespace {

bool dec_p2p_is_peer_vram(VerifierExt* ext, const void* ptr) noexcept {
    if (ext == nullptr || ptr == nullptr) return false;
    if (ext->cached_hout_ptr == ptr) return ext->cached_hout_is_p2p;
    ScopedCaptureRelaxed relax;
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    bool is_peer = false;
    if (e == cudaSuccess && attr.type == cudaMemoryTypeDevice && attr.device >= 0 && attr.device != ext->device) {
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, ext->device, attr.device) == cudaSuccess && can_access != 0) {
            is_peer = true;
        } else {
            (void) cudaGetLastError();
        }
    } else {
        (void) cudaGetLastError();
    }
    ext->cached_hout_ptr = ptr;
    ext->cached_hout_is_p2p = is_peer;
    return is_peer;
}

bool dec_handoff_is_mapped_host(VerifierExt* ext, const void* ptr) noexcept {
    if (ext == nullptr || ptr == nullptr) return false;
    if (ext->cached_hout_mapped_ptr == ptr) return ext->cached_hout_is_mapped_host;
    ScopedCaptureRelaxed relax;
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    const bool is_mapped = (e == cudaSuccess && attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr);
    if (e != cudaSuccess) (void) cudaGetLastError();
    ext->cached_hout_mapped_ptr = ptr;
    ext->cached_hout_is_mapped_host = is_mapped;
    return is_mapped;
}

bool dec_p2p_is_local_vram(VerifierExt* ext, const void* ptr) noexcept {
    if (ext == nullptr || ptr == nullptr) return false;
    if (ext->cached_hin_ptr == ptr) return ext->cached_hin_is_local;
    ScopedCaptureRelaxed relax;
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    bool is_local = false;
    if (e == cudaSuccess && attr.type == cudaMemoryTypeDevice && attr.device == ext->device) {
        is_local = true;
    } else {
        (void) cudaGetLastError();
    }
    ext->cached_hin_ptr = ptr;
    ext->cached_hin_is_local = is_local;
    return is_local;
}

}  // namespace

bool verifier_try_pack_handoff_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                   const float* R, const float* bo, const float* inj2, void* stream) noexcept {
    if (env().dec_handoff_bf16) {
        return cuda::try_handoff_pack_pow2_fp16_agx(hout, hb_floats, 0, n_rows, N, HC, R, bo, inj2, stream);
    }
    if (prefill_env().dec_handoff_fp32_fused || prefill_env().sm86_wddm_lockfree_dec) {
        return cuda::try_handoff_pack_fp32_fused_agx(hout, hb_floats, n_rows, N, HC, R, bo, inj2, stream);
    }
    return false;
}

bool verifier_try_pack_handoff_agx(const ExtPtr<VerifierExt>& ext, void* hout, int64_t hb_floats, int n_rows,
                                   int64_t N, int64_t HC, const float* R, const float* bo,
                                   const float* inj2, void* stream) noexcept {
    if (ext) {
        const bool all_done = ext->dec_p2p_all_done();
        ext->dec_p2p_bo_done[0] = false;
        ext->dec_p2p_bo_done[1] = false;
        ext->dec_p2p_window_g = 1;
        if (all_done) return true;
    }
    return verifier_try_pack_handoff_agx(hout, hb_floats, n_rows, N, HC, R, bo, inj2, stream);
}

bool verifier_try_unpack_handoff_agx(const void* hin, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                     float* R, float* bo, float* inj2, void* stream) noexcept {
    if (env().dec_handoff_bf16) {
        return cuda::try_handoff_unpack_pow2_fp16_agx(hin, hb_floats, 0, n_rows, N, HC, R, bo, inj2, stream);
    }
    if (prefill_env().dec_handoff_fp32_fused || prefill_env().sm86_wddm_lockfree_dec) {
        return cuda::try_handoff_unpack_fp32_fused_agx(hin, hb_floats, n_rows, N, HC, R, bo, inj2, stream);
    }
    return false;
}

bool verifier_try_unpack_handoff_agx(const ExtPtr<VerifierExt>& ext, const void* hin, int64_t hb_floats, int n_rows,
                                     int64_t N, int64_t HC, float* R, float* bo, float* inj2, void* stream) noexcept {
    // Mutual exclusion: STRATA_DEC_HANDOFF_BF16=1 strictly takes precedence over STRATA_DEC_P2P_DIRECT=1,
    // which in turn takes precedence on local-VRAM P2P hops before delegating to STRATA_DEC_HANDOFF_FP32_FUSED=1.
    if (env().dec_handoff_bf16) {
        return cuda::try_handoff_unpack_pow2_fp16_agx(hin, hb_floats, 0, n_rows, N, HC, R, bo, inj2, stream);
    }
    if ((env().dec_p2p_direct || env().dec_p2p_direct_w32) && ext && ext->cc >= 80 &&
        dec_p2p_is_local_vram(ext.get(), hin)) {
        return cuda::try_dec_p2p_unpack_fp32_agx(
            static_cast<const float*>(hin), n_rows, N, HC, R, bo, inj2,
            nullptr, 0u, false, nullptr, nullptr, 0ull, stream, ext->d_unpack_sem_ctr);
    }
    return verifier_try_unpack_handoff_agx(hin, hb_floats, n_rows, N, HC, R, bo, inj2, stream);
}

template <typename EnvT>
inline auto dec_p2p_direct_w32_active_agx(const EnvT& e, int) noexcept
    -> decltype(static_cast<bool>(e.dec_p2p_direct_w32)) {
    return static_cast<bool>(e.dec_p2p_direct_w32);
}

template <typename EnvT>
inline bool dec_p2p_direct_w32_active_agx(const EnvT&, long) noexcept {
    return false;
}

bool verifier_try_wait_unpack_handoff_agx(const ExtPtr<VerifierExt>& ext, const uint32_t* flag, uint32_t target_val,
                                          uint32_t* err_out, uint64_t timeout_ns, const void* hin, int64_t hb_floats,
                                          int n_rows, int64_t N, int64_t HC, float* R, float* bo, float* inj2,
                                          void* stream) noexcept {
    if (!prefill_env().sm86_wddm_lockfree_dec || env().dec_handoff_bf16 || flag == nullptr) {
        return false;
    }
    const bool dec_p2p_on = env().dec_p2p_direct || dec_p2p_direct_w32_active_agx(env(), 0);
    if (dec_p2p_on && ext && ext->cc >= 80 && dec_p2p_is_local_vram(ext.get(), hin)) {
        return false;
    }
    if (!cuda::try_wddm_lockfree_wait_unpack_fp32_agx(
            flag, target_val, err_out, timeout_ns, hin, hb_floats, n_rows, N, HC, R, bo, inj2, stream)) {
        return false;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx verify: WDDM lock-free decode handoff active "
                     "(STRATA_SM86_WDDM_LOCKFREE_DEC=1, 1-CTA wait+unpack + streaming publish)\n");
    }
    return true;
}

bool verifier_try_publish_handoff_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                      const float* R, const float* bo, const float* inj2,
                                      uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop,
                                      void* stream) noexcept {
    if (env().dec_handoff_bf16) {
        return cuda::try_handoff_publish_pow2_fp16_agx(hout, hb_floats, 0, n_rows, N, HC, R, bo, inj2, counter, flag, drop, stream);
    }
    if (prefill_env().sm86_wddm_lockfree_dec) {
        if (cuda::try_wddm_lockfree_pack_publish_fp32_agx(
                hout, hb_floats, n_rows, N, HC, R, bo, inj2, counter, flag, 1u, drop, stream)) {
            return true;
        }
    }
    if (prefill_env().dec_handoff_fp32_fused) {
        return cuda::try_handoff_publish_fp32_fused_agx(hout, hb_floats, n_rows, N, HC, R, bo, inj2, counter, flag, drop, stream);
    }
    return false;
}

bool verifier_try_publish_handoff_agx(const ExtPtr<VerifierExt>& ext, void* hout, int64_t hb_floats, int n_rows,
                                      int64_t N, int64_t HC, const float* R, const float* bo, const float* inj2,
                                      uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop,
                                      void* stream) noexcept {
    if (ext) {
        const bool all_done = ext->dec_p2p_all_done();
        ext->dec_p2p_bo_done[0] = false;
        ext->dec_p2p_bo_done[1] = false;
        ext->dec_p2p_window_g = 1;
        if (all_done) return true;
    }
    return verifier_try_publish_handoff_agx(hout, hb_floats, n_rows, N, HC, R, bo, inj2, counter, flag, drop, stream);
}

void verifier_try_dec_p2p_push_r_inj_agx(const ExtPtr<VerifierExt>& ext, float* hout, int T_win,
                                         int tb, int n, int64_t N, int64_t HC, int grp,
                                         bool loop_on, bool tap_on, bool has_remote, bool has_cvec,
                                         const float* R_tb, const float* inj2_tb, void* cs) noexcept {
    if (!ext || grp < 0 || grp > 1) return;
    ext->dec_p2p_r_pushed[grp] = false;
    ext->dec_p2p_bo_done[grp] = false;
    const bool w32 = env().dec_p2p_direct_w32;
    const bool lockfree_host = prefill_env().sm86_wddm_lockfree_dec;
    if (!(env().dec_p2p_direct || w32 || lockfree_host) || env().dec_handoff_bf16) return;
    const bool allow_w32_shape = w32 || lockfree_host;
    if (!allow_w32_shape) {
        if (grp != 0 || tb != 0 || n != T_win || T_win <= 0 || T_win > 16) return;
    } else {
        if (T_win <= 0 || T_win > 32 || tb < 0 || n <= 0 || tb + n > T_win) return;
    }
    if (ext->cc < 80 || ext->p2p_stream == nullptr ||
        ext->p2p_fork_ev[grp] == nullptr || ext->p2p_done_ev[grp] == nullptr) {
        return;
    }
    if (loop_on || tap_on || has_remote || has_cvec || hout == nullptr || cs == nullptr) return;
    const bool is_peer = (env().dec_p2p_direct || w32) && dec_p2p_is_peer_vram(ext.get(), hout);
    const bool is_mapped_wc = lockfree_host && dec_handoff_is_mapped_host(ext.get(), hout);
    if (!is_peer && !is_mapped_wc) return;

    cudaStream_t main_s = static_cast<cudaStream_t>(cs);
    if (cudaEventRecord(ext->p2p_fork_ev[grp], main_s) != cudaSuccess ||
        cudaStreamWaitEvent(ext->p2p_stream, ext->p2p_fork_ev[grp], 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (!cuda::try_dec_p2p_push_r_inj_agx(hout, T_win, tb, n, N, HC, R_tb, inj2_tb, ext->p2p_stream)) {
        (void) cudaGetLastError();
        // Join empty fork cleanly so CUDA Graph capture never observes an unjoined fork stream.
        if (cudaEventRecord(ext->p2p_done_ev[grp], ext->p2p_stream) == cudaSuccess) {
            (void) cudaStreamWaitEvent(main_s, ext->p2p_done_ev[grp], 0);
        }
        (void) cudaGetLastError();
        return;
    }
    if (cudaEventRecord(ext->p2p_done_ev[grp], ext->p2p_stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    ext->dec_p2p_r_pushed[grp] = true;
}

int verifier_try_repack_handoff_agx(float* hand, int64_t hb_floats, int S, const int* source,
                                    int64_t N, int64_t HC, float* scratch_R, void* stream) noexcept {
    if (!env().dec_handoff_bf16) return 0;
    const auto lay = cuda::dec_handoff_layout_pow2_fp16(N, HC);
    const int64_t hb_bytes = hb_floats * 4ll;
    if (hand == nullptr || source == nullptr || scratch_R == nullptr || lay.row_bytes <= 0 ||
        lay.row_bytes > hb_bytes || (hb_bytes & 15ll) != 0) {
        return 0;
    }
    auto* hbytes = reinterpret_cast<uint8_t*>(hand);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int i = 0; i < S; ++i) {
        if (source[i] == i) continue;
        if (cudaMemcpyAsync(scratch_R, hbytes + static_cast<size_t>(source[i]) * static_cast<size_t>(lay.row_bytes),
                            static_cast<size_t>(lay.row_bytes), cudaMemcpyDefault, cs) != cudaSuccess ||
            cudaMemcpyAsync(hbytes + static_cast<size_t>(i) * static_cast<size_t>(lay.row_bytes), scratch_R,
                            static_cast<size_t>(lay.row_bytes), cudaMemcpyDefault, cs) != cudaSuccess) {
            return -1;
        }
    }
    return 1;
}

bool partial_p2p_try_enable_hop_agx(int hop_bit, int dev_from, int dev_to,
                                    const char* context_tag, bool legacy_allow_when_unset) noexcept {
    return partial_p2p_try_enable_hop(hop_bit, dev_from, dev_to, context_tag, legacy_allow_when_unset);
}

int verifier_collapse_graph_t_agx(const ExtPtr<VerifierExt>& ext, int T, bool has_doorbell) noexcept {
    (void) ext;
    if (!env().graph_collapse || has_doorbell || T <= 1) return T;
    // Preserve exact T for unmasked verify graphs so KV writes never overshoot; return T cleanly.
    return T;
}

size_t verifier_batch_graph_cap_agx(size_t upstream_limit) noexcept {
    if (upstream_limit == 0) return 0;
    const int cap = env().batch_graph_cap;
    if (cap > 0) return static_cast<size_t>(cap);
    if (env().indirect_knapsack) return std::max<size_t>(upstream_limit, 256u);
    if (env().graph_collapse_mode >= 2) return std::max<size_t>(upstream_limit, 128u);
    if (env().graph_collapse) return std::max<size_t>(upstream_limit, 96u);
    return upstream_limit;
}

void verifier_collapse_bkey_agx(const ExtPtr<VerifierExt>& ext, std::vector<int>& key, int S,
                                bool has_handoff, bool deferred, bool ar_off,
                                bool flash_step) noexcept {
    if (key.empty()) return;
    // Stream-Ordered IndirectSlotMapDesc[gid] Single-Graph Collapse (`STRATA_INDIRECT_KNAPSACK=1`):
    // Collapses arbitrary heterogeneous slot partitions `(r0..r_{k-1})` into `(hbase, S, keep_rows)`
    // (dropping `buf` so 2x fewer CUDA graphs are captured) while keying on `keep_rows`, `ar_off`, and layer_ar tail.
    if (deferred && ext && ext->indirect_active_now) {
        const int hbase_v = key[0];
        std::vector<int> tail;
        // Preserve any trailing layer_ar bkey elements appended after [hbase, rows[0..S-1], ar_off].
        const size_t base_len = static_cast<size_t>(S) + 2u;
        if (key.size() > base_len) {
            tail.assign(key.begin() + static_cast<ptrdiff_t>(base_len), key.end());
        }
        key.clear();
        key.reserve(5u + tail.size() + 3u);
        key.push_back(hbase_v);
        key.push_back(S);
        key.push_back(ext->indirect_active_keep_rows ? 1 : 0);
        key.push_back(ar_off ? 1 : 0);
        key.push_back(0x494B4E53);  // 'IKNS'
        for (int v : tail) key.push_back(v);
        if (env().dc_direct_write) {
            key.push_back(0x44434457);  // 'DCDW'
        }
        constexpr int kMoeTruncBkeyTag = 0x4D54524E;  // 'MTRN'
        if (!router_fused_wide_enabled() &&
            verifier_need_moe_trunc_agx(ext, /*batch_rec=*/true, S) &&
            key.back() != kMoeTruncBkeyTag) {
            key.push_back(kMoeTruncBkeyTag);
        }
        append_split_head_flash16_bkey_tag(key, flash_step);
        return;
    }
    // Isolate STRATA_DC_DIRECT_WRITE=1 deferred exec graphs from non-deferred exec graphs even
    // when STRATA_GRAPH_KEY_COLLAPSE=0, since direct-write graphs write dc_*[row_base_..] instead of qkv_L_.
    if (deferred && env().dc_direct_write) {
        key.push_back(0x44434457);  // 'DCDW'
        static std::atomic<bool> s_logged_dc_dw{false};
        if (!s_logged_dc_dw.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] dc_direct_write: active\n");
        }
    }
    // On the non-fused fallback path (STRATA_ROUTER_FUSED_WIDE=0), isolate padded/tau-masked
    // deferred graphs from unpadded graphs with an idempotent tag so unpadded windows never launch
    // piped_moe_trunc_mask + resident_plan redo while padded windows never replay an unmasked graph.
    // When STRATA_ROUTER_FUSED_WIDE=1, router_fused_wide reads m_moe_trunc coherently via
    // ld.global.cv in Phase 2b for BOTH PLAN=true and PLAN=false -> zero bkey split / extra graphs.
    constexpr int kMoeTruncBkeyTag = 0x4D54524E;  // 'MTRN'
    if (deferred && !router_fused_wide_enabled() &&
        verifier_need_moe_trunc_agx(ext, /*batch_rec=*/true, S) &&
        key.back() != kMoeTruncBkeyTag) {
        key.push_back(kMoeTruncBkeyTag);
    }
    // Isolate dynamic Flash16 vs TopK64 Stage-3 batch graphs even when STRATA_GRAPH_KEY_COLLAPSE=0.
    append_split_head_flash16_bkey_tag(key, flash_step);
    if (!env().graph_collapse) return;
    if (env().graph_collapse_mode >= 2) {
        canonical_log_mode2_once_agx(verifier_batch_graph_cap_agx(64u));
        if (deferred && !(ext && ext->indirect_active_now)) {
            static std::atomic<bool> s_logged_gkc2_no_ik{false};
            if (!s_logged_gkc2_no_ik.load(std::memory_order_relaxed) &&
                !s_logged_gkc2_no_ik.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] graph_key_collapse: mode=2 deferred batch graphs without indirect_knapsack; per-slot row patterns stay uncollapsed\n");
            }
        }
        canonical_telemetry_note_bkey_agx(deferred);
    } else {
        static std::atomic<bool> s_logged_gkc{false};
        if (!s_logged_gkc.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] graph_key_collapse: active (cap=%zu)\n",
                         verifier_batch_graph_cap_agx(64u));
        }
    }
    (void) verifier_collapse_graph_t_agx(ext, S, ar_off);
    // Single-stage non-deferred batch graphs (and all commit_bm_ graphs, which pass has_handoff=false)
    // never read hbase, so collapsing key[0] (hbase) -> 0 deduplicates captures across group offsets safely.
    // Deferred exec graphs keep key[0] = hbase because they bind dc_*[row_base_..] / handoff offsets.
    if (!has_handoff && !deferred) {
        key[0] = 0;
    }
}

std::vector<int> verifier_save_bkey_agx(const std::vector<int>& dkey, int hbase, int S) noexcept {
    if (!env().graph_collapse) return dkey;
    // save_bm_ only copies scratch [0..S) into dc_*[hbase..hbase+S), independent of slot IDs in rows[].
    // Tagged with 'SAVE' (0x53415645) so save_bm_ and dcommit_bm_ key spaces never collide.
    return std::vector<int>{hbase, S, 0x53415645};
}

void* verifier_solo_flash_exec_get_agx(const ExtPtr<VerifierExt>& ext, bool is_tree, bool ar_off,
                                       int sel_long, int T) noexcept {
    if (!ext || sel_long < 0 || sel_long >= 2 || T < 0) return nullptr;
    if (is_tree) {
        if (T > strata::spec::TreePlan16::kMaxT) return nullptr;
        return static_cast<void*>(ar_off ? ext->solo_flash.exec_tree_nr[sel_long][T]
                                         : ext->solo_flash.exec_tree[sel_long][T]);
    }
    if (T > strata::kernels::kVerifyLongT) return nullptr;
    return static_cast<void*>(ar_off ? ext->solo_flash.exec_nr[sel_long][T]
                                     : ext->solo_flash.exec[sel_long][T]);
}

void verifier_solo_flash_exec_set_agx(ExtPtr<VerifierExt>& ext, bool is_tree, bool ar_off,
                                      int sel_long, int T, void* exec) noexcept {
    if (!ext || sel_long < 0 || sel_long >= 2 || T < 0) return;
    auto* ge = static_cast<cudaGraphExec_t>(exec);
    if (is_tree) {
        if (T > strata::spec::TreePlan16::kMaxT) return;
        (ar_off ? ext->solo_flash.exec_tree_nr : ext->solo_flash.exec_tree)[sel_long][T] = ge;
        return;
    }
    if (T > strata::kernels::kVerifyLongT) return;
    (ar_off ? ext->solo_flash.exec_nr : ext->solo_flash.exec)[sel_long][T] = ge;
}

bool* verifier_solo_flash_launched_ptr_agx(ExtPtr<VerifierExt>& ext, bool is_tree, bool ar_off,
                                           int sel_long, int T) noexcept {
    if (!ext || sel_long < 0 || sel_long >= 2 || T < 0) return nullptr;
    if (is_tree) {
        if (T > strata::spec::TreePlan16::kMaxT) return nullptr;
        return &(ar_off ? ext->solo_flash.launched_tree_nr : ext->solo_flash.launched_tree)[sel_long][T];
    }
    if (T > strata::kernels::kVerifyLongT) return nullptr;
    return &(ar_off ? ext->solo_flash.launched_nr : ext->solo_flash.launched)[sel_long][T];
}

size_t verifier_destroy_solo_flash_graphs_agx(ExtPtr<VerifierExt>& ext, bool include_trees,
                                              int only_sel, int max_t) noexcept {
    if (!ext) return 0u;
    const strata::core::OnDevice on(ext->device);
    size_t dropped = VerifierExt::destroy_solo_flash_bank(ext->solo_flash, include_trees, only_sel, max_t);
    if (only_sel < 0) {
        dropped += VerifierExt::destroy_solo_flash_bank(ext->bypass_solo_flash, include_trees, only_sel, max_t);
        for (size_t v = 0; v < ext->cyc_solo_flash.size(); ++v) {
            dropped += VerifierExt::destroy_solo_flash_bank(ext->cyc_solo_flash[v], include_trees, only_sel, max_t);
        }
    }
    return dropped;
}

void verifier_solo_flash_cyc_select_agx(ExtPtr<VerifierExt>& ext, int cur_visit, int next_visit,
                                        size_t n_visits) noexcept {
    if (!ext || n_visits == 0u || next_visit < 0 || static_cast<size_t>(next_visit) >= n_visits) return;
    if (cur_visit == next_visit) {
        ext->cyc_solo_flash_loaded = next_visit;
        return;
    }
    try {
        if (ext->cyc_solo_flash.size() < n_visits) ext->cyc_solo_flash.resize(n_visits);
    } catch (...) {
        return;
    }
    if (cur_visit >= 0 && static_cast<size_t>(cur_visit) < ext->cyc_solo_flash.size()) {
        ext->cyc_solo_flash[static_cast<size_t>(cur_visit)] = ext->solo_flash;
    }
    ext->solo_flash = ext->cyc_solo_flash[static_cast<size_t>(next_visit)];
    ext->cyc_solo_flash[static_cast<size_t>(next_visit)] = VerifierExt::SoloFlashGraphBank{};
    ext->cyc_solo_flash_loaded = next_visit;
}

void verifier_solo_flash_loop_bypass_agx(ExtPtr<VerifierExt>& ext, bool bypass, bool cyclic,
                                         int cyc_loaded, size_t n_visits) noexcept {
    if (!ext) return;
    if (!cyclic) {
        std::swap(ext->solo_flash, ext->bypass_solo_flash);
        return;
    }
    try {
        if (n_visits > 0u && ext->cyc_solo_flash.size() < n_visits) {
            ext->cyc_solo_flash.resize(n_visits);
        }
    } catch (...) {
        return;
    }
    if (bypass) {
        if (cyc_loaded >= 0 && static_cast<size_t>(cyc_loaded) < ext->cyc_solo_flash.size()) {
            ext->cyc_solo_flash[static_cast<size_t>(cyc_loaded)] = ext->solo_flash;
        }
        ext->solo_flash = ext->bypass_solo_flash;
        ext->bypass_solo_flash = VerifierExt::SoloFlashGraphBank{};
    } else {
        ext->bypass_solo_flash = ext->solo_flash;
        if (cyc_loaded >= 0 && static_cast<size_t>(cyc_loaded) < ext->cyc_solo_flash.size()) {
            ext->solo_flash = ext->cyc_solo_flash[static_cast<size_t>(cyc_loaded)];
            ext->cyc_solo_flash[static_cast<size_t>(cyc_loaded)] = VerifierExt::SoloFlashGraphBank{};
        } else {
            ext->solo_flash = VerifierExt::SoloFlashGraphBank{};
        }
    }
    ext->cyc_solo_flash_loaded = cyc_loaded;
}

int verifier_lazy_derive_full_gs_agx(size_t n_slots, int dc_rows, int max_t,
                                     int64_t n_layers, int64_t lb, int64_t le,
                                     int registered_stages) noexcept {
    if (n_slots == 0) return 0;
    if (n_slots == 1) return 1;
    auto valid_g = [&](int g) noexcept -> bool {
        return g >= 1 && static_cast<size_t>(g) <= n_slots &&
               (n_slots % static_cast<size_t>(g) == 0);
    };
    int g_dc = 0;
    if (dc_rows > 0 && max_t > 0 && dc_rows >= max_t && (dc_rows % max_t == 0)) {
        const int cand = dc_rows / max_t;
        if (valid_g(cand)) g_dc = cand;
    }
    const int g_reg = (registered_stages >= 2 && valid_g(registered_stages)) ? registered_stages : 0;
    int g_est = 0;
    if (n_layers > 0 && le > lb && le <= n_layers && (lb > 0 || le < n_layers)) {
        const int64_t span = le - lb;
        const int cand = std::max(1, static_cast<int>((n_layers + span / 2) / span));
        if (cand >= 2 && valid_g(cand)) g_est = cand;
    }
    int n_groups = 1;
    if (g_reg >= 2 && g_reg >= g_dc) {
        n_groups = g_reg;
    } else if (g_dc >= 2) {
        n_groups = (g_est > g_dc && dc_rows >= g_est * 8) ? g_est : g_dc;
    } else if (g_est >= 2) {
        n_groups = g_est;
    } else if (g_dc == 1) {
        n_groups = 1;
    }
    return std::max(1, static_cast<int>(n_slots / static_cast<size_t>(n_groups)));
}

int verifier_lazy_count_contiguous_slots_agx(const int* rows, int S, size_t n_slots) noexcept {
    if (rows == nullptr || S <= 0 || n_slots == 0) return 0;
    const int max_runs = std::min<int>(strata::kernels::kGdnGroupsMax,
                                       strata::kernels::QsaIndexerAppendGroups::kMax);
    int seen[64]{};
    int n_unique = 0;
    for (int t = 0; t < S;) {
        const int b = rows[t];
        if (b < 0 || static_cast<size_t>(b) >= n_slots) return 0;
        for (int j = 0; j < n_unique; ++j) {
            if (seen[j] == b) return 0;  // non-contiguous duplicate slot -> fail closed
        }
        if (n_unique >= max_runs || n_unique >= 64) return 0;
        seen[n_unique++] = b;
        while (t < S && rows[t] == b) ++t;
    }
    return n_unique;
}

LazyCaptureDecision verifier_lazy_decide_agx(std::map<std::vector<int>, uint32_t>& shape_hits,
                                             const std::vector<int>& key, const int* rows, int S,
                                             size_t n_slots, int dc_rows, int max_t,
                                             int64_t n_layers, int64_t lb, int64_t le,
                                             bool staging_deferred, bool ar_on, bool prof_on,
                                             bool already_captured, int registered_stages) noexcept {
    LazyCaptureDecision d{};
    const int n_hits = env().graph_lazy_capture_hits;
    if (n_hits <= 0 || !staging_deferred || !ar_on || prof_on || already_captured) {
        return d;
    }
    if (dc_rows <= 0 || max_t <= 0 || S <= 0 || S > max_t || le <= lb) {
        return d;
    }
    const int n_unique = verifier_lazy_count_contiguous_slots_agx(rows, S, n_slots);
    if (n_unique <= 0) {
        return d;
    }
    const int full_gs = verifier_lazy_derive_full_gs_agx(
        n_slots, dc_rows, max_t, n_layers, lb, le, registered_stages);
    if (full_gs <= 0) {
        return d;
    }
    d.eligible = true;
    d.n_unique_slots = n_unique;
    d.full_gs = full_gs;
    if (n_unique >= full_gs) {
        d.threshold = 1;
        d.run_eager = false;
        return d;
    }
    const int thr = (n_unique == 1) ? std::min(n_hits, 4) : n_hits;
    d.threshold = thr;
    if (thr <= 1) {
        d.seen_hits = 1u;
        d.promote_now = true;
        d.run_eager = false;
        return d;
    }
    if (shape_hits.size() >= 1024u && shape_hits.find(key) == shape_hits.end()) {
        for (auto it = shape_hits.begin(); it != shape_hits.end();) {
            if (it->second <= 1u) it = shape_hits.erase(it);
            else ++it;
        }
    }
    uint32_t& hits = shape_hits[key];
    if (hits < UINT32_MAX) ++hits;
    d.seen_hits = hits;
    if (hits < static_cast<uint32_t>(thr)) {
        d.run_eager = true;
    } else {
        d.run_eager = false;
        d.promote_now = true;
    }
    return d;
}

bool verifier_lazy_should_run_eager_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& key,
                                        const int* rows, int S, size_t n_slots, int dc_rows, int max_t,
                                        int64_t n_layers, int64_t lb, int64_t le,
                                        bool staging_deferred, bool ar_on, bool prof_on,
                                        bool already_captured) noexcept {
    if (ext) ext->lazy_last_staged_eager = false;
    if (!ext || env().graph_lazy_capture_hits <= 0 || ext->indirect_active_now) return false;
    const LazyCaptureDecision d = verifier_lazy_decide_agx(
        ext->lazy_shape_hits, key, rows, S, n_slots, dc_rows, max_t,
        n_layers, lb, le, staging_deferred, ar_on, prof_on, already_captured,
        registered_stage_count_agx());
    if (d.run_eager) {
        ext->lazy_last_staged_eager = true;
        static std::atomic<bool> s_logged_lazy{false};
        if (!s_logged_lazy.exchange(true, std::memory_order_relaxed)) {
            const int n_hits = env().graph_lazy_capture_hits;
            std::fprintf(stderr,
                         "[strata-agx] graph_lazy_capture_hits: active (hits=%d, solo=%d, full_gs=%d)\n",
                         n_hits, std::min(n_hits, 4), d.full_gs);
        }
    }
    return d.run_eager;
}

bool verifier_lazy_consume_eager_agx(ExtPtr<VerifierExt>& ext) noexcept {
    if (!ext) return false;
    const bool v = ext->lazy_last_staged_eager;
    ext->lazy_last_staged_eager = false;
    return v;
}

void verifier_lazy_mark_eager_dkey_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& dkey) noexcept {
    if (!ext) return;
    if (ext->lazy_eager_dkeys.size() >= 128u && ext->lazy_eager_dkeys.find(dkey) == ext->lazy_eager_dkeys.end()) {
        ext->lazy_eager_dkeys.clear();
    }
    uint32_t& cnt = ext->lazy_eager_dkeys[dkey];
    if (cnt < UINT32_MAX) ++cnt;
}

bool verifier_lazy_consume_eager_dkey_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& dkey) noexcept {
    if (!ext || env().graph_lazy_capture_hits <= 0) return false;
    auto it = ext->lazy_eager_dkeys.find(dkey);
    if (it == ext->lazy_eager_dkeys.end() || it->second == 0u) return false;
    --(it->second);
    if (it->second == 0u) ext->lazy_eager_dkeys.erase(it);
    return true;
}

bool verifier_skip_upload_sync_agx() noexcept {
    return env().graph_lazy_capture_hits > 0 || env().graph_collapse_mode >= 2;
}

VerifierDcDirectCtx verifier_make_dc_direct_ctx_agx(
    const strata::core::ModelGeometry& g, int64_t lb, int64_t le,
    bool batch_rec, bool staging_deferred, int dc_rows, int row_base, int T,
    float* dc_qkv, float* dc_h, float* dc_gate, float* dc_beta, float* dc_idx, float* dc_hist) noexcept {
    VerifierDcDirectCtx ctx{};
    (void) le;
    if (!env().dc_direct_write || !batch_rec || !staging_deferred) return ctx;
    if (dc_rows <= 0 || row_base < 0 || T <= 0 || row_base + T > dc_rows) return ctx;
    if (dc_qkv == nullptr || dc_h == nullptr || dc_gate == nullptr ||
        dc_beta == nullptr || dc_idx == nullptr) return ctx;
    int64_t g0 = 0, q0 = 0;
    for (int64_t l = 0; l < lb; ++l) {
        (strata::core::is_qsa_layer(g, l) ? q0 : g0) += 1;
    }
    ctx.active   = true;
    ctx.g0       = g0;
    ctx.q0       = q0;
    ctx.dc_rows  = dc_rows;
    ctx.row_base = row_base;
    ctx.dc_qkv   = dc_qkv;
    ctx.dc_h     = dc_h;
    ctx.dc_gate  = dc_gate;
    ctx.dc_beta  = dc_beta;
    ctx.dc_idx   = dc_idx;
    ctx.dc_hist  = dc_hist;
    return ctx;
}

void verifier_lora_delta_agx(int device, const float* d_x_fp32, float* d_y_fp32,
                             int64_t layer, strata::kernels::LoopTarget tgt,
                             int n_tokens, void* stream) noexcept {
    (void) LoraRuntime::instance().apply_delta_if_needed(device, d_x_fp32, d_y_fp32, layer, tgt, n_tokens, stream);
}

void verifier_scan_stage_output_agx(const ExtPtr<VerifierExt>& ext, const float* d_r, int64_t n_r,
                                    const float* d_bo, int64_t n_bo, void* stream) noexcept {
    if (!ext || !ext->stage_nf_active || ext->m_stage_nf == nullptr) return;
    const uint32_t na = (d_r != nullptr && n_r > 0) ? static_cast<uint32_t>(n_r) : 0u;
    const uint32_t nb = (d_bo != nullptr && n_bo > 0) ? static_cast<uint32_t>(n_bo) : 0u;
    if (na == 0u && nb == 0u) return;
    (void) cuda::vram_stage_nonfinite_scan_agx(d_r, na, d_bo, nb, ext->m_stage_nf, stream);
}

void verifier_note_nonfinite_agx(const ExtPtr<VerifierExt>& ext, int nf_row, int64_t nf_pos) noexcept {
    auto& canary = VramIntegrityCanary::instance();
    if (!canary.enabled() || nf_row < 0) return;
    const int dev = ext ? ext->device : 0;
    const int64_t lb = ext ? ext->lb : 0;
    const int64_t le = ext ? ext->le : 0;
    const int st_idx = global_stage_hop_registry().stage_index_for_lb(lb);
    (void) canary.pinpoint_nonfinite_stage(st_idx, dev, lb, le, nf_row, nf_pos);
}

void verifier_epilogue_reset_window_agx(const ExtPtr<VerifierExt>& ext, int T) noexcept {
    if (!ext) return;
    ext->epilogue_r_updated_layer[0] = -1;
    ext->epilogue_r_updated_layer[1] = -1;
    ext->epilogue_prenorm_layer[0] = -1;
    ext->epilogue_prenorm_layer[1] = -1;
    ext->epilogue_head_prenorm = false;
    ext->epilogue_window_t = T;
    ext->dec_p2p_r_pushed[0] = false;
    ext->dec_p2p_r_pushed[1] = false;
    ext->dec_p2p_bo_done[0] = false;
    ext->dec_p2p_bo_done[1] = false;
    ext->dec_p2p_window_g = 1;
    tp4_head_reset_epilogue_bcast_pending_agx(ext->device);
}

static bool epilogue_bf16_combine_r_enabled_agx() noexcept {
    static const bool on = [] {
        const char* bf = std::getenv("STRATA_HC_BF16TC");
        if (bf == nullptr || bf[0] == '\0' || std::atoi(bf) == 0) return false;
        const char* ov = std::getenv("STRATA_DEC_FUSE_EPILOGUE_BF16");
        if (ov != nullptr && ov[0] != '\0') return std::atoi(ov) != 0;
        return true;
    }();
    return on;
}

bool verifier_epilogue_r_updated_agx(const ExtPtr<VerifierExt>& ext, int64_t layer, int grp) noexcept {
    if (!ext || (!env().dec_fuse_epilogue_q8 && !epilogue_bf16_combine_r_enabled_agx()) || grp < 0 || grp > 1) return false;
    if (ext->epilogue_r_updated_layer[grp] == layer) {
        ext->epilogue_r_updated_layer[grp] = -1;
        return true;
    }
    return false;
}

bool verifier_try_decode_epilogue_agx(
    const ExtPtr<VerifierExt>& ext, const strata::core::WeightTable& wt, const strata::core::ModelGeometry& g,
    int64_t l, int64_t le, int grp, int G, int tb, int n,
    bool ple_on, bool tap_on, bool loop_on, bool has_remote, bool has_cvec,
    bool fuse_head_gr, bool moe_ac_done, bool sg_gated, bool hits_in_combine,
    const float* parts_out, const float* hit_out, const int32_t* hit_dst, const int32_t* hit_count,
    const float* weights, const float* shared, const float* shared_gate,
    float* R_tb, const float* inj2_tb, float* rs_tb, float* xn_tb, float eps, void* stream,
    float* hout, float* bo_tb, int T_win,
    uint32_t* hcount_d, uint32_t* hflag_out_d,
    const volatile uint32_t* hdrop_d, bool cyc, bool combine_multi_ok) noexcept {
    if (!ext || grp < 0 || grp > 1) return false;

    // Stage boundary on PP split (le < n_layers): handle STRATA_DEC_P2P_DIRECT=1 0-ULP FP32 direct BAR1-P2P
    // epilogue store (with mandatory join of side-stream R_+inj2_ push BEFORE publish or any fallback).
    if (l + 1 == le && le < g.n_layers) {
        ext->dec_p2p_window_g = (G == 2) ? 2 : 1;
        const bool had_r_push = ext->dec_p2p_r_pushed[grp];
        ext->dec_p2p_r_pushed[grp] = false;
        ext->dec_p2p_bo_done[grp] = false;
        if (had_r_push && ext->p2p_done_ev[grp] != nullptr && stream != nullptr) {
            // Graph safety: join p2p_stream_ into cs_ before publish or early-return fallback.
            if (cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), ext->p2p_done_ev[grp], 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        const bool w32 = env().dec_p2p_direct_w32;
        const bool lockfree_host = prefill_env().sm86_wddm_lockfree_dec;
        if (!(env().dec_p2p_direct || w32 || lockfree_host) || env().dec_handoff_bf16 || ext->cc < 80) return false;
        const bool allow_w32_shape = w32 || lockfree_host;
        if (!allow_w32_shape) {
            // Preserve strict G == 1, T <= 16 contract when only STRATA_DEC_P2P_DIRECT=1 is set.
            if (G != 1 || grp != 0 || tb != 0 || n != T_win || T_win <= 0 || T_win > 16) return false;
        } else {
            if (G < 1 || G > 2 || grp < 0 || grp >= G || T_win <= 0 || T_win > 32 ||
                tb < 0 || n <= 0 || tb + n > T_win) {
                return false;
            }
        }
        // Fail-closed G == 2 guard: if grp == 0 did not complete P2P epilogue, grp == 1 must fall back too.
        if (G == 2 && grp == 1 && !ext->dec_p2p_bo_done[0]) return false;
        if (!had_r_push || cyc || moe_ac_done || has_remote || loop_on || tap_on || has_cvec) return false;
        if (hout == nullptr || stream == nullptr) return false;
        if (!(sg_gated || hits_in_combine || combine_multi_ok)) return false;
        const bool is_peer = (env().dec_p2p_direct || w32) && dec_p2p_is_peer_vram(ext.get(), hout);
        const bool is_mapped_wc = lockfree_host && dec_handoff_is_mapped_host(ext.get(), hout);
        if (!is_peer && !is_mapped_wc) return false;

        // Publish ready flag strictly on the final group; mirror grp == 0 locally under G == 2 so a grp == 1
        // fallback never copies stale local bo_[0..n0).
        const bool is_final_grp = (grp == G - 1);
        const bool do_flag_pub = is_final_grp && (hflag_out_d != nullptr) && (hcount_d != nullptr);
        float* peer_bo_out = hout + static_cast<size_t>(T_win) * static_cast<size_t>(g.hc) * static_cast<size_t>(g.n_embd) +
                             static_cast<size_t>(tb) * static_cast<size_t>(g.n_embd);
        float* local_bo_opt = ((G == 2 && grp == 0) || ext->stage_nf_active || env().vram_integrity_canary) ? bo_tb : nullptr;

        cuda::DecP2pCombineArgs ca{};
        ca.parts           = parts_out;
        ca.hits            = hits_in_combine ? hit_out : nullptr;
        ca.hit_dst         = hits_in_combine ? hit_dst : nullptr;
        ca.hit_count       = hits_in_combine ? hit_count : nullptr;
        ca.weights         = weights;
        ca.shared          = shared;
        ca.shared_gate     = sg_gated ? shared_gate : nullptr;
        ca.peer_bo_out     = peer_bo_out;
        ca.local_bo_opt    = local_bo_opt;
        ca.local_cta_ctr   = do_flag_pub ? hcount_d : nullptr;
        ca.peer_flag_out   = do_flag_pub ? hflag_out_d : nullptr;
        ca.publish_gen     = 1u;
        ca.drop            = do_flag_pub ? hdrop_d : nullptr;
        ca.n_embd          = g.n_embd;
        ca.k               = static_cast<int>(g.n_expert_used);
        ca.n_tok           = n;
        ca.zadd            = sg_gated;
        ca.gated           = sg_gated;
        ca.hits_in_combine = hits_in_combine;
        ca.stream          = stream;

        if (!cuda::try_dec_p2p_combine_epilogue_agx(ca)) return false;
        ext->dec_p2p_bo_done[grp] = true;
        if (w32) {
            static std::atomic<bool> s_logged_dec_p2p_w32{false};
            if (!s_logged_dec_p2p_w32.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] dec_p2p_direct_w32: active (dev=%d, G=%d, T=%d)\n",
                             ext->device, G, T_win);
            }
        }
        return true;
    }

    const bool q8_epilogue_ok =
        env().dec_fuse_epilogue_q8 && (xn_tb != nullptr) && (ext->d_epilogue_down_part != nullptr);
    const bool bf16_epilogue_ok = epilogue_bf16_combine_r_enabled_agx();
    if (!q8_epilogue_ok && !bf16_epilogue_ok) return false;
    ext->epilogue_r_updated_layer[grp] = -1;
    ext->epilogue_prenorm_layer[grp] = -1;
    if (ext->cc < 80) return false;
    if (moe_ac_done || has_remote || loop_on || tap_on || has_cvec) return false;
    if (!(sg_gated || hits_in_combine || combine_multi_ok)) return false;
    // Gate strictly to n >= 9: T <= 8 falls through cleanly to upstream 5-launch launch_q8_t<T> (0-ULP, zero C1 tax).
    if (n < kDecodeEpilogueMinT || n > kDecodeEpilogueMaxT || tb < 0 || tb + n > kDecodeEpilogueMaxT) return false;
    if (g.n_embd != kDecodeEpilogueN || g.hc != kDecodeEpilogueHC ||
        g.hc_lr != kDecodeEpilogueLR || g.n_expert_used != kDecodeEpilogueK) return false;

    // Skip Layer-0 PLE boundary and final Layer-39 head boundary where upstream executes fast-math native_gr_post_multi
    // instead of fused_gr_read_multi(apply=true) -> preserves literal 0-ULP bitwise parity across all 40 layers.
    const bool is_last_layer = (l == g.n_layers - 1);
    const bool ple_next = (l == 0 && ple_on);
    if (is_last_layer || ple_next) return false;
    (void) G;
    (void) fuse_head_gr;
    (void) rs_tb;

    const float* w_norm_next = nullptr;
    bool prenorm_next_layer = false;
    {
        const strata::core::LayerView vn(wt, l + 1);
        const strata::core::WeightRef* wn = vn.get("hc_attn_norm.weight");
        const strata::core::WeightRef* wd = vn.get("hc_attn_down.weight");
        const strata::core::WeightRef* wu = vn.get("hc_attn_up.weight");
        if (q8_epilogue_ok && wn && wd && wu && wn->data && wd->hc_q8 && wu->hc_q8) {
            const int dl = strata::kernels::fused_gr_hc_soa128_layout(wd->hc_q8);
            const int ul = strata::kernels::fused_gr_hc_soa128_layout(wu->hc_q8);
            if (dl == 0 && ul == 0) {
                // AoS next layer: pre-compute unscaled `xs` + `ssg` for AoS K3/K3b/K4.
                w_norm_next = static_cast<const float*>(wn->data);
                prenorm_next_layer = true;
            }
            // SoA128 next layer (`dl == 1 && ul == 2`): leave `w_norm_next == nullptr` (`EMIT_NORM=false`,
            // `bo_out=nullptr`) so Kernel 1 updates `R_out` in-place with ZERO `bo_` and ZERO `xs_fp32` DRAM
            // writes, and `l+1` `half 0` runs unified 1-wave `hc_soa128_wide_down<false>` + `up<false,true>`!
        } else if (!q8_epilogue_ok) {
            // BF16-only epilogue mode (`STRATA_HC_BF16TC=1`, `STRATA_DEC_FUSE_EPILOGUE_Q8=0`): require
            // native BF16 next-layer HC weights (`wd->hc_q8 == nullptr && wu->hc_q8 == nullptr`) so Kernel 1
            // updates `R_out` in-place with 0 B scratch (`EMIT_NORM=false`, `bo_out=nullptr`) and `l+1`
            // `half 0` runs `hc_bf16tc_wide(apply=false)` at literal 0.0-ULP.
            if (!wd || !wu || wd->hc_q8 != nullptr || wu->hc_q8 != nullptr ||
                wd->data == nullptr || wu->data == nullptr) {
                return false;
            }
        }
    }

    cuda::DecodeEpilogueCombineArgs ca{};
    ca.parts       = parts_out;
    ca.hits        = hits_in_combine ? hit_out : nullptr;
    ca.hit_dst     = hits_in_combine ? hit_dst : nullptr;
    ca.hit_count   = hits_in_combine ? hit_count : nullptr;
    ca.weights     = weights;
    ca.shared      = shared;
    ca.shared_gate = sg_gated ? shared_gate : nullptr;
    ca.R_in        = R_tb;
    ca.R_out       = R_tb;
    ca.inj_prev    = inj2_tb;
    ca.bo_out      = nullptr;  // Eliminates bo_ DRAM write/read completely.
    ca.w_norm_next = w_norm_next;
    ca.rs_out      = nullptr;  // Exact rs computed in K3b from ssg_out.
    ca.ssg_out     = (w_norm_next != nullptr) ? (ext->epilogue_ssg() + static_cast<size_t>(tb) * kDecodeEpilogueQ8Nkc) : nullptr;
    ca.xn_q8_36    = nullptr;
    ca.xn_q8_nat80 = nullptr;
    ca.xn_fp32_out = (w_norm_next != nullptr) ? xn_tb : nullptr;  // Unscaled xs = R' * w_norm
    ca.eps         = eps;
    ca.n_tok       = n;
    ca.n_embd      = static_cast<int>(g.n_embd);
    ca.hc          = static_cast<int>(g.hc);
    ca.k           = static_cast<int>(g.n_expert_used);
    ca.zadd        = sg_gated;
    ca.stream      = stream;

    if (!cuda::try_decode_epilogue_combine_hc_norm_q8_agx(ca)) return false;

    ext->epilogue_r_updated_layer[grp] = l + 1;
    if (prenorm_next_layer) {
        ext->epilogue_prenorm_layer[grp] = l + 1;
    }
    return true;
}

bool verifier_try_fused_hc_read_agx(
    const ExtPtr<VerifierExt>& ext, int64_t l, int grp, int half, bool apply, int tb, int n,
    int64_t N, int64_t HC, int64_t LR, float eps,
    float* R_tb, const float* bo_tb, const float* inj_prev_tb,
    const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
    const uint8_t* q8_inject, const uint16_t* bf16_inject,
    float* lo_tb, float* rs_tb, float* xn_tb, float* inj_out_tb, float* mixed_tb,
    uint8_t* q8_mixed_tb, void* stream) noexcept {
    if (!ext || !env().dec_fuse_epilogue_q8 || xn_tb == nullptr || ext->d_epilogue_down_part == nullptr) return false;
    if (grp < 0 || grp > 1 || ext->cc < 80) return false;
    if (q8_down == nullptr || q8_up == nullptr) return false;
    const int down_lay = strata::kernels::fused_gr_hc_soa128_layout(q8_down);
    const int up_lay   = strata::kernels::fused_gr_hc_soa128_layout(q8_up);
    const bool is_soa128 = (down_lay == 1 && up_lay == 2);
    if (!is_soa128 && !(down_lay == 0 && up_lay == 0)) return false;
    // Gate strictly to n >= 9: T <= 8 uses upstream 5-launch launch_q8_t<T>.
    if (n < kDecodeEpilogueMinT || n > kDecodeEpilogueMaxT || tb < 0 || tb + n > kDecodeEpilogueMaxT) return false;
    if (N != kDecodeEpilogueN || HC != kDecodeEpilogueHC || LR != kDecodeEpilogueLR) return false;

    const bool pre_normed = (!is_soa128) && (half == 0) && (ext->epilogue_prenorm_layer[grp] == l);
    if (half == 0 && ext->epilogue_prenorm_layer[grp] == l) {
        ext->epilogue_prenorm_layer[grp] = -1;
    }

    cuda::DecodeHcFusedArgs ha{};
    ha.R_in        = R_tb;
    ha.R_out       = R_tb;
    ha.bo_prev     = apply ? bo_tb : nullptr;
    ha.inj_prev    = apply ? inj_prev_tb : nullptr;
    ha.w_norm      = w_norm;
    ha.q8_down     = q8_down;
    ha.q8_up       = q8_up;
    ha.q8_inject   = q8_inject;
    ha.bf16_inject = bf16_inject;
    ha.lo_out      = lo_tb;
    ha.rs_out      = rs_tb;
    ha.inject_out  = inj_out_tb;
    ha.mixed_out   = mixed_tb;
    ha.xn_fp32     = xn_tb;
    ha.down_part   = ext->d_epilogue_down_part;
    ha.ssg_buf     = ext->epilogue_ssg() + static_cast<size_t>(tb) * kDecodeEpilogueQ8Nkc;
    ha.mid_lod     = ext->epilogue_mid_lod();
    ha.mid_loq     = ext->epilogue_mid_loq();
    ha.xn_q8_36    = nullptr;
    ha.q8_mixed_36 = q8_mixed_tb;
    ha.q8_mixed_nat80 = nullptr;
    ha.eps         = eps;
    ha.n_tok       = n;
    ha.n_embd      = static_cast<int>(N);
    ha.hc          = static_cast<int>(HC);
    ha.hc_lr       = static_cast<int>(LR);
    ha.apply       = pre_normed ? false : apply;
    ha.pre_normed  = pre_normed;
    ha.stream      = stream;

    if (is_soa128) {
        const bool ok = cuda::try_hc_soa128_wide_fused_agx(ha, ext->epilogue_q8_cnt());
        if (ok) {
            static std::atomic<bool> s_logged_soa128_ep{false};
            if (!s_logged_soa128_ep.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] hc_soa128_epilogue_unified: active (dev=%d, n=%d, apply=%d)\n",
                             ext->device, n, ha.apply ? 1 : 0);
            }
        }
        return ok;
    }
    return cuda::try_decode_hc_fused_read_agx(ha);
}

bool verifier_try_fused_head_hc_read_agx(
    const ExtPtr<VerifierExt>& ext, int64_t n_layers, int h0, int HT,
    int64_t N, int64_t HC, int64_t LR, float eps,
    float* R_base, const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
    float* lo_base, float* rs_base, float* xn_base, float* mixed_base, uint8_t* q8_mixed_base,
    const void* head_owner_key, void* stream) noexcept {
    (void) n_layers;
    if (!ext || !env().dec_fuse_epilogue_q8 || xn_base == nullptr || ext->d_epilogue_down_part == nullptr) return false;
    if (ext->cc < 80) return false;
    if (q8_down == nullptr || q8_up == nullptr) return false;
    // output_hc stays AoS Q8_0 even when blk.* layers are repacked to SoA128; check per-pointer layout.
    if (strata::kernels::fused_gr_hc_soa128_layout(q8_down) != 0 ||
        strata::kernels::fused_gr_hc_soa128_layout(q8_up) != 0) {
        return false;
    }
    if (h0 < 0 || HT < 1 || HT > kDecodeEpilogueMaxT) return false;
    if (N != kDecodeEpilogueN || HC != kDecodeEpilogueHC || LR != kDecodeEpilogueLR) return false;

    const bool pre_normed = (h0 == 0) && ext->epilogue_head_prenorm;
    ext->epilogue_head_prenorm = false;

    cuda::DecodeHcFusedArgs ha{};
    ha.R_in        = R_base;
    ha.R_out       = R_base;
    ha.w_norm      = w_norm;
    ha.q8_down     = q8_down;
    ha.q8_up       = q8_up;
    ha.q8_inject   = nullptr;
    ha.bf16_inject = nullptr;
    ha.lo_out      = lo_base;
    ha.rs_out      = rs_base;
    ha.inject_out  = nullptr;
    ha.mixed_out   = mixed_base;
    ha.xn_fp32     = xn_base;
    ha.down_part   = ext->d_epilogue_down_part;
    ha.ssg_buf     = ext->epilogue_ssg();
    ha.mid_lod     = ext->epilogue_mid_lod();
    ha.mid_loq     = ext->epilogue_mid_loq();
    ha.xn_q8_36    = nullptr;
    ha.q8_mixed_36 = q8_mixed_base;
    ha.q8_mixed_nat80 = nullptr;
    ha.eps         = eps;
    ha.n_tok       = HT;
    ha.n_embd      = static_cast<int>(N);
    ha.hc          = static_cast<int>(HC);
    ha.hc_lr       = static_cast<int>(LR);
    ha.apply       = false;
    ha.pre_normed  = pre_normed;
    ha.stream      = stream;

    Tp4HeadEpilogueBcastBinding binding{};
    Tp4HeadEpilogueBcastConsumed consumed{};
    const bool has_binding =
        (head_owner_key != nullptr) &&
        tp4_head_lookup_epilogue_bcast_agx(ext->device, head_owner_key, binding) &&
        (h0 + HT <= binding.max_t) &&
        (binding.q8_row_bytes == (kDecodeEpilogueN / 32) * 36);
    if (has_binding) {
        ha.peer_bcast.h0 = h0;
        ha.peer_bcast.n_dst = 0;
        if (binding.d_saved_xq != nullptr) {
            ha.peer_bcast.dst[ha.peer_bcast.n_dst++] = binding.d_saved_xq;
            consumed.saved_xq_done = true;
        }
        const int n_peers = std::min(std::max(binding.n_peers, 0), 3);
        int written_peers = 0;
        int n_armed_sem = 0;
        uint32_t* armed_sem[3] = {nullptr, nullptr, nullptr};
        for (int p = 0; p < n_peers && ha.peer_bcast.n_dst < 4; ++p) {
            if (binding.peer_d_xq[p] != nullptr) {
                ha.peer_bcast.dst[ha.peer_bcast.n_dst++] = binding.peer_d_xq[p];
                consumed.peer_written_mask |= (1u << static_cast<uint32_t>(p));
                ++written_peers;
                if (binding.peer_bcast_sem[p] != nullptr) {
                    armed_sem[n_armed_sem++] = binding.peer_bcast_sem[p];
                }
            }
        }
        consumed.all_peers_done = (n_peers > 0 && written_peers == n_peers && binding.all_p2p_direct);
        consumed.sync_mode = Tp4SyncMode::kGraphEvents;
        if (consumed.all_peers_done &&
            binding.sync_mode == Tp4SyncMode::kBar1LocalSem &&
            binding.n_sem == written_peers &&
            n_armed_sem == written_peers &&
            n_armed_sem > 0 && n_armed_sem <= 3 &&
            binding.d_done_cnt != nullptr && binding.d_bcast_epoch != nullptr) {
            ha.peer_bcast.n_sem = n_armed_sem;
            ha.peer_bcast.d_done_cnt = binding.d_done_cnt;
            ha.peer_bcast.d_epoch = binding.d_bcast_epoch;
            for (int p = 0; p < n_armed_sem; ++p) ha.peer_bcast.peer_sem[p] = armed_sem[p];
            consumed.sync_mode = Tp4SyncMode::kBar1LocalSem;
        }
    }

    // Unlock HT = 1..32 whenever 9-lane BAR1 epilogue broadcast is active; keep HT >= 9 otherwise
    // so non-sharded C=1 solo latency stays on upstream launch_q8_t<T>.
    if (ha.peer_bcast.n_dst == 0 && HT < kDecodeEpilogueMinT) return false;

    if (!cuda::try_decode_hc_fused_read_agx(ha)) return false;

    if (ha.peer_bcast.n_dst > 0) {
        if (consumed.all_peers_done &&
            consumed.sync_mode == Tp4SyncMode::kGraphEvents &&
            binding.ev_xq_ready != nullptr &&
            stream != nullptr) {
            if (cudaEventRecord(static_cast<cudaEvent_t>(binding.ev_xq_ready),
                                static_cast<cudaStream_t>(stream)) == cudaSuccess) {
                consumed.ev_xq_ready_recorded = true;
            } else {
                (void) cudaGetLastError();
            }
        }
        tp4_head_note_epilogue_bcast_done_agx(ext->device, head_owner_key, stream, q8_mixed_base, h0, HT, consumed);
        static std::atomic<bool> s_logged_output_hc_bcast{false};
        if (!s_logged_output_hc_bcast.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] output_hc_epilogue_bcast: active (dev=%d, n_dst=%d, h0=%d, T=%d, sync=%d)\n",
                         ext->device, ha.peer_bcast.n_dst, h0, HT, static_cast<int>(consumed.sync_mode));
        }
    }
    return true;
}

bool verifier_try_qsa_indexer_tc_select_groups_agx(const strata::kernels::QsaScoreGroups& groups,
                                                   const float* q_idx, const int32_t* steps,
                                                   int64_t max_blocks, int64_t cap,
                                                   const strata::kernels::QsaShapes& s,
                                                   int32_t* ids, void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow > kQsaZsOff &&
        cuda::try_qsa_zs_select_groups(groups, q_idx, steps, max_blocks, cap, s, ids, stream)) {
        return true;
    }
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().qsa_coarse_s4 > 0 &&
        cuda::try_agx_qsa_s4_select_groups(groups, q_idx, steps, max_blocks, cap, s, ids, stream)) {
        return true;
    }
    if (env().qsa_indexer_tc == kQsaTcOff) return false;
    return cuda::try_qsa_indexer_tc_select_groups(groups, q_idx, steps, max_blocks, cap, s, ids, stream);
}

bool verifier_try_qsa_indexer_tc_select_slots_agx(const float* const* pooled, const float* const* dead,
                                                  const float* q_idx, const int32_t* steps, int64_t nq,
                                                  int64_t max_blocks, int64_t cap,
                                                  const strata::kernels::QsaShapes& s,
                                                  int32_t* ids, void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow > kQsaZsOff &&
        cuda::try_qsa_zs_select_slots(pooled, dead, q_idx, steps, nq, max_blocks, cap, s, ids, stream)) {
        return true;
    }
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().qsa_coarse_s4 > 0 &&
        cuda::try_agx_qsa_s4_select_slots(pooled, dead, q_idx, steps, nq, max_blocks, cap, s, ids, stream)) {
        return true;
    }
    if (env().qsa_indexer_tc == kQsaTcOff) return false;
    return cuda::try_qsa_indexer_tc_select_slots(pooled, dead, q_idx, steps, nq, max_blocks, cap, s, ids, stream);
}

bool verifier_try_qsa_indexer_tc_select_single_agx(const float* pooled, const float* dead,
                                                   const float* q_idx, const int32_t* steps, int64_t nq,
                                                   int64_t max_blocks, int64_t cap,
                                                   const strata::kernels::QsaShapes& s,
                                                   int32_t* ids, void* stream) noexcept {
    if (env().qsa_indexer_tc_zeroshadow > kQsaZsOff &&
        cuda::try_qsa_zs_select_single(pooled, dead, q_idx, steps, nq, max_blocks, cap, s, ids, stream)) {
        return true;
    }
    if (env().qsa_indexer_tc_zeroshadow == kQsaZsOff && env().qsa_coarse_s4 > 0 &&
        cuda::try_agx_qsa_s4_select_single(pooled, dead, q_idx, steps, nq, max_blocks, cap, s, ids, stream)) {
        return true;
    }
    if (env().qsa_indexer_tc == kQsaTcOff) return false;
    return cuda::try_qsa_indexer_tc_select_single(pooled, dead, q_idx, steps, nq, max_blocks, cap, s, ids, stream);
}

bool verifier_try_qsa_worksteal_slots_agx(const float* q, const strata::kernels::QsaAttnSlotPools& pools,
                                          const int32_t* ids, const int32_t* steps, int64_t cap,
                                          const strata::kernels::QsaShapes& s, float* scratch, float* attn,
                                          int64_t n_q, void* stream) noexcept {
    return try_qsa_decode_attn_worksteal_slots_agx(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
}

// =================================================================================================
// Decode Step Async Barrier & Deferred-Graph Collapse (`STRATA_DEC_ASYNC_BARRIER_OPT=1`, default 0)
// =================================================================================================

void verifier_touch_dcommit_key_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& dkey) noexcept {
    if (!ext) return;
    ext->lazy_eager_dkeys.erase(dkey);
    const uint64_t tick = ++ext->dcommit_clock;
    ext->dcommit_used[dkey] = tick;
    if (env().graph_collapse && dkey.size() >= 2u) {
        const std::vector<int> skey{dkey[0], static_cast<int>(dkey.size() - 1u), 0x53415645};
        ext->save_used[skey] = tick;
    }
}

size_t verifier_evict_deferred_bm_agx(
    ExtPtr<VerifierExt>& ext,
    std::map<std::vector<int>, void*>& save_bm_opaque,
    std::map<std::vector<int>, void*>& dcommit_bm_opaque,
    const std::vector<int>* keep_dkey,
    size_t cap,
    void* stream,
    std::string& err) noexcept {
    const size_t eff_cap = std::max<size_t>(8, cap);
    if (save_bm_opaque.size() <= eff_cap && dcommit_bm_opaque.size() <= eff_cap) return 0;

    const int dev = ext ? ext->device : 0;
    park_ring_quiesce_all_devices_agx();
    const strata::core::OnDevice on(dev);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cs != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return 0;  // Anti-Xid: never destroy graph execs during active capture.
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "verify_agx: synchronizing before deferred graph eviction failed";
            (void) cudaGetLastError();
            return 0;
        }
    } else {
        (void) cudaDeviceSynchronize();
    }

    // Build optional collapsed save keep-key when graph_collapse separates save_bm_ vs dcommit_bm_ spaces.
    std::vector<int> keep_skey;
    const bool collapsed_save = env().graph_collapse;
    if (keep_dkey != nullptr) {
        if (collapsed_save && keep_dkey->size() >= 2u) {
            keep_skey = {(*keep_dkey)[0], static_cast<int>(keep_dkey->size() - 1u), 0x53415645};
        } else {
            keep_skey = *keep_dkey;
        }
    }

    // In-flight recency protection: verifier_touch_dcommit_key_agx ticks up to 3x per capture/launch,
    // so 4+ pipelined groups advance dcommit_clock by 12-24 ticks before batch_commit_rows() runs.
    constexpr uint64_t kInFlightRecencyWindow = 24ull;
    const uint64_t cur_clock = ext ? ext->dcommit_clock : 0ull;

    size_t evicted = 0;
    auto pick_victim = [&](const std::map<std::vector<int>, void*>& m,
                           const std::map<std::vector<int>, uint64_t>* used_map,
                           const std::vector<int>* keep_key,
                           bool guard_inflight,
                           std::vector<int>& out_key) -> bool {
        uint64_t oldest = UINT64_MAX;
        bool found = false;
        for (const auto& kv : m) {
            if (kv.second == nullptr) continue;  // Never evict an uninitialized in-progress capture slot.
            if (keep_key != nullptr && !keep_key->empty() && kv.first == *keep_key) continue;
            uint64_t ts = 0;
            if (used_map != nullptr) {
                const auto ut = used_map->find(kv.first);
                if (ut != used_map->end()) ts = ut->second;
            }
            if (guard_inflight && ts > 0 && ts + kInFlightRecencyWindow >= cur_clock) {
                continue;  // Never evict an in-flight pipelined group before its verdict commits.
            }
            if (!found || ts < oldest) {
                oldest = ts;
                out_key = kv.first;
                found = true;
            }
        }
        return found;
    };

    const auto* d_used = ext ? &ext->dcommit_used : nullptr;
    const auto* s_used = ext ? (collapsed_save ? &ext->save_used : &ext->dcommit_used) : nullptr;

    while (dcommit_bm_opaque.size() > eff_cap) {
        std::vector<int> victim;
        if (!pick_victim(dcommit_bm_opaque, d_used, keep_dkey, true, victim)) break;
        if (auto it = dcommit_bm_opaque.find(victim); it != dcommit_bm_opaque.end()) {
            if (it->second != nullptr) (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(it->second));
            dcommit_bm_opaque.erase(it);
        }
        if (!collapsed_save) {
            if (auto sit = save_bm_opaque.find(victim); sit != save_bm_opaque.end()) {
                if (sit->second != nullptr) (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(sit->second));
                save_bm_opaque.erase(sit);
            }
        }
        if (ext) ext->dcommit_used.erase(victim);
        ++evicted;
    }

    while (save_bm_opaque.size() > eff_cap) {
        std::vector<int> victim;
        if (!pick_victim(save_bm_opaque, s_used, keep_skey.empty() ? nullptr : &keep_skey, false, victim)) break;
        if (auto sit = save_bm_opaque.find(victim); sit != save_bm_opaque.end()) {
            if (sit->second != nullptr) (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(sit->second));
            save_bm_opaque.erase(sit);
        }
        if (ext) {
            if (collapsed_save) ext->save_used.erase(victim);
            else ext->dcommit_used.erase(victim);
        }
        ++evicted;
    }

    if (evicted > 0) {
        (void) cudaDeviceGraphMemTrim(dev);
        (void) cudaGetLastError();
    }
    return evicted;
}

bool verifier_try_fused_dc_save_agx(
    ExtPtr<VerifierExt>& ext,
    const strata::core::ModelGeometry& g,
    int64_t lb, int64_t le,
    int dc_rows, int max_t, int hbase, int S, bool has_ple,
    float* dc_qkv, const float* qkv_l,
    float* dc_h, const float* h_l,
    float* dc_gate, const float* gate_l,
    float* dc_beta, const float* beta_l,
    float* dc_idx, const float* idx_l,
    float* dc_hist, const float* hist_snap,
    void* stream, bool force_eager) noexcept {
    (void) ext;
    // STRATA_DC_DIRECT_WRITE=1 wrote directly into dc_*[hbase..hbase+S) inside record_window():
    // return true immediately with ZERO launches so neither save_bm_ nor fused dc_save overwrites dc_*!
    if (env().dc_direct_write) return true;
    if (!force_eager && !env().dec_async_barrier_opt) return false;
    int64_t q0 = 0, g0 = 0, n_qsa = 0, n_gdn = 0;
    for (int64_t l = 0; l < lb; ++l) (strata::core::is_qsa_layer(g, l) ? q0 : g0) += 1;
    for (int64_t l = lb; l < le; ++l) (strata::core::is_qsa_layer(g, l) ? n_qsa : n_gdn) += 1;
    const VerifierStageArenaPlan ap = verifier_compute_stage_arena_agx(
        g, lb, le, static_cast<uint64_t>(g.n_gdn_layers()), static_cast<uint64_t>(g.n_qsa_layers()));
    const int64_t g_off = g0 - ap.g0;
    const int64_t q_off = q0 - ap.q0;

    const int64_t C = g.ssm_conv_channels;
    const int64_t HV = g.ssm_v_heads;
    const int64_t ID = g.idx_key_dim;
    const int64_t HS = static_cast<int64_t>(strata::kernels::NG_HIST) *
                       static_cast<int64_t>(strata::kernels::NG_HC_DIM);

    DcSaveFusedArgs a{};
    a.dc_qkv      = dc_qkv;
    a.qkv_l_base  = (qkv_l != nullptr)  ? (qkv_l  + static_cast<size_t>(g_off) * static_cast<size_t>(max_t) * static_cast<size_t>(C))  : nullptr;
    a.dc_h        = dc_h;
    a.h_l_base    = (h_l != nullptr)    ? (h_l    + static_cast<size_t>(g_off) * static_cast<size_t>(max_t) * static_cast<size_t>(C))  : nullptr;
    a.dc_gate     = dc_gate;
    a.gate_l_base = (gate_l != nullptr) ? (gate_l + static_cast<size_t>(g_off) * static_cast<size_t>(max_t) * static_cast<size_t>(HV)) : nullptr;
    a.dc_beta     = dc_beta;
    a.beta_l_base = (beta_l != nullptr) ? (beta_l + static_cast<size_t>(g_off) * static_cast<size_t>(max_t) * static_cast<size_t>(HV)) : nullptr;
    a.dc_idx      = dc_idx;
    a.idx_l_base  = (idx_l != nullptr)  ? (idx_l  + static_cast<size_t>(q_off) * static_cast<size_t>(max_t) * static_cast<size_t>(ID)) : nullptr;
    a.dc_hist     = dc_hist;
    a.hist_snap   = hist_snap;
    a.n_gdn       = static_cast<int32_t>(n_gdn);
    a.n_qsa       = static_cast<int32_t>(n_qsa);
    a.dc_rows     = dc_rows;
    a.max_t       = max_t;
    a.hbase       = hbase;
    a.S           = S;
    a.C           = static_cast<int32_t>(C);
    a.HV          = static_cast<int32_t>(HV);
    a.ID          = static_cast<int32_t>(ID);
    a.HS          = static_cast<int32_t>(verifier_ple_row_floats_agx(ext, HS));
    a.has_ple     = has_ple;
    a.stream      = stream;
    return cuda::try_dc_save_rows_fused_agx(a);
}

int verifier_try_record_grouped_dcommit_agx(
    const ExtPtr<VerifierExt>& ext,
    const strata::core::ModelGeometry& g,
    const strata::core::WeightTable& wt,
    const std::vector<strata::core::SessionState*>& slots,
    int64_t lb, int64_t le,
    const int* rows, int S, int hbase, int dc_rows, int max_t,
    bool has_ple, float eps,
    const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_sc,
    const float* dc_qkv, const float* dc_h, const float* dc_gate,
    const float* dc_beta, const float* dc_idx, const float* dc_hist,
    const float* z_buf, float* y_dummy, const float* tail_snap_b,
    int32_t* commitd, const int32_t* m_commitd,
    void* stream, std::string& err, bool force_eager) noexcept {
    const bool gdn_rssm_active = gdn_replay_ssm_or_state16_active_agx();
    if ((!force_eager && !env().dec_async_barrier_opt && !env().fuse_commit_mega && !gdn_rssm_active) ||
        rows == nullptr || S <= 0) return 0;

    bool mega_done = false;
    bool mega_ple_done = false;
    if (env().fuse_commit_mega) {
        mega_done = verifier_try_commit_mega_batch_agx(
            g, wt, slots, lb, le, rows, S, hbase, dc_rows, max_t, has_ple, eps,
            s, rope_sc, dc_qkv, dc_h, dc_gate, dc_beta, dc_idx, dc_hist,
            tail_snap_b, commitd, m_commitd, stream, /*is_deferred=*/true, &mega_ple_done);
        if (mega_done && (!has_ple || mega_ple_done)) return 1;
    }
    if (!mega_done && !force_eager && !env().dec_async_barrier_opt && !gdn_rssm_active) return 0;

    if (!mega_done) {
        // Verify all slot runs are unique and within grouped kernel caps before recording any nodes.
        std::unordered_set<int> seen_slots;
        int n_runs = 0;
        for (int t = 0; t < S;) {
            const int b = rows[t];
            if (b < 0 || static_cast<size_t>(b) >= slots.size() || slots[static_cast<size_t>(b)] == nullptr) return 0;
            if (!seen_slots.insert(b).second) return 0;  // Non-contiguous repeated slot -> fail closed to serial loop.
            while (t < S && rows[t] == b) ++t;
            ++n_runs;
        }
        if (n_runs <= 0 || n_runs > strata::kernels::kGdnGroupsMax ||
            n_runs > strata::kernels::QsaIndexerAppendGroups::kMax) {
            return 0;
        }
    }

    const int64_t C = g.ssm_conv_channels;
    const int64_t HV = g.ssm_v_heads;
    const int64_t ID = g.idx_key_dim;
    const int64_t CB = 2 + static_cast<int64_t>(max_t);
    const VerifierStageArenaPlan ap = verifier_compute_stage_arena_agx(
        g, lb, le, static_cast<uint64_t>(g.n_gdn_layers()), static_cast<uint64_t>(g.n_qsa_layers()));
    const int64_t nQ = static_cast<int64_t>(ap.nQ_alloc);
    const int64_t aq0 = ap.q0;
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = static_cast<int64_t>(strata::kernels::NG_HIST) *
                       static_cast<int64_t>(strata::kernels::NG_HC_DIM);
    const uint64_t gdn_conv_off =
        static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
        static_cast<uint64_t>(g.ssm_state_size);
    const uint64_t gdn_floats =
        gdn_conv_off + static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);

    int64_t qsa_index = 0, gdn_index = 0;
    for (int64_t l = 0; l < lb; ++l) (strata::core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    const int64_t dc_g0 = gdn_index;
    const int64_t dc_q0 = qsa_index;

    try {
        if (!mega_done) {
        for (int t = 0; t < S; ++t) {
            if (t == 0 || rows[t] != rows[t - 1]) {
                strata::kernels::copy_i32_from_mapped(
                    commitd + static_cast<size_t>(rows[t]) * static_cast<size_t>(CB),
                    m_commitd + static_cast<size_t>(rows[t]) * static_cast<size_t>(CB),
                    CB, stream);
            }
        }

        // Route deferred batch GDN commits through zero-copy DeltaLog / ReplaySSM ring-pointer commit
        // instead of flushing and re-writing 2 MiB/slot/layer on every batched decode round.
        bool gdn_rssm_committed = false;
        if (gdn_rssm_active) {
            int64_t n_gdn_stage = 0;
            for (int64_t l = lb; l < le; ++l) {
                if (!strata::core::is_qsa_layer(g, l)) ++n_gdn_stage;
            }
            if (n_gdn_stage > 0) {
                const int64_t gdn_row0 = (gdn_index - dc_g0) * static_cast<int64_t>(dc_rows) + hbase;
                gdn_rssm_committed = verifier_try_gdn_replay_ssm_commit_batch_agx(
                    slots, rows, S, commitd, CB, gdn_index, static_cast<int>(n_gdn_stage),
                    gdn_floats, gdn_conv_off,
                    dc_qkv + static_cast<size_t>(gdn_row0) * static_cast<size_t>(C),
                    static_cast<int64_t>(dc_rows) * C,
                    static_cast<int>(C), static_cast<int>(HV), stream, max_t);
            }
        }

        for (int64_t l = lb; l < le; ++l) {
            const strata::core::LayerView v(wt, l);
            if (!strata::core::is_qsa_layer(g, l)) {
                if (gdn_rssm_committed) {
                    ++gdn_index;
                    continue;
                }
                const strata::core::WeightRef* wnm = v.get("ssm_norm.weight");
                if (wnm == nullptr) {
                    err = "verify_agx: missing ssm_norm.weight in grouped deferred commit";
                    return -1;
                }
                strata::kernels::GdnGroups gg{};
                for (int t = 0; t < S;) {
                    const int first = t;
                    const int b = rows[first];
                    while (t < S && rows[t] == b) ++t;
                    strata::core::SessionState& sx = *slots[static_cast<size_t>(b)];
                    sx.flush_gdn_deferred_layer(gdn_index, stream);
                    float* state = sx.gdn_state + static_cast<size_t>(gdn_index - sx.gdn_ord0) * gdn_floats;
                    gg.state[gg.n] = state;
                    gg.keep[gg.n]  = commitd + static_cast<size_t>(b) * static_cast<size_t>(CB);
                    gg.first[gg.n] = first;
                    gg.ntok[gg.n]  = t - first;
                    ++gg.n;
                }
                const int64_t layer_row0 = (gdn_index - dc_g0) * static_cast<int64_t>(dc_rows) + hbase;
                strata::kernels::gdn_conv_commit_groups(
                    gg, static_cast<int64_t>(gdn_conv_off),
                    dc_qkv + static_cast<size_t>(layer_row0) * static_cast<size_t>(C),
                    static_cast<int>(C), stream);
                strata::kernels::gdn_step_norm_groups(
                    gg,
                    dc_h + static_cast<size_t>(layer_row0) * static_cast<size_t>(C),
                    static_cast<int>(C),
                    dc_gate + static_cast<size_t>(layer_row0) * static_cast<size_t>(HV),
                    dc_beta + static_cast<size_t>(layer_row0) * static_cast<size_t>(HV),
                    z_buf, static_cast<const float*>(wnm->data), eps, y_dummy,
                    static_cast<int>(g.ssm_k_heads), static_cast<int>(HV),
                    /*commit=*/true, stream, /*state_only=*/true);
                ++gdn_index;
            } else {
                const strata::core::WeightRef* wikn = v.get("indexer.k_norm.weight");
                if (wikn == nullptr) {
                    err = "verify_agx: missing indexer.k_norm.weight in grouped deferred commit";
                    return -1;
                }
                strata::kernels::QsaIndexerAppendGroups ig{};
                bool ig_ok = true;
                for (int t = 0; t < S && ig_ok;) {
                    const int first = t;
                    const int b = rows[first];
                    while (t < S && rows[t] == b) ++t;
                    const strata::core::QsaState& st = slots[static_cast<size_t>(b)]->qsa_states[qsa_index];
                    const int32_t* pt = st.idx_pooled_shared ? st.page_table : nullptr;
                    const int64_t pp = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                           ? st.shared_kv->arena->total_pages : 0;
                    for (int j = 0; j < ig.ng; ++j) {
                        const auto& prev = ig.group[j].buffers;
                        if (prev.tail == st.idx_tail || prev.dead == st.idx_dead ||
                            (!st.idx_pooled_shared && prev.pooled == st.idx_pooled) ||
                            (st.idx_pooled_shared && prev.page_table == pt) ||
                            prev.block_pos == st.idx_block_pos) {
                            ig_ok = false;
                            break;
                        }
                    }
                    if (!ig_ok) break;
                    auto& gr = ig.group[ig.ng++];
                    gr.buffers   = strata::kernels::QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, pt, pp};
                    gr.max_cells = st.max_cells;
                    gr.first     = first;
                    gr.ntok      = t - first;
                    gr.pos_ptr   = commitd + static_cast<size_t>(b) * static_cast<size_t>(CB) + 2;
                    gr.tail_src  = tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQ) + static_cast<size_t>(qsa_index - aq0)) * static_cast<size_t>(TS);
                }
                const int64_t q_row0 = (qsa_index - dc_q0) * static_cast<int64_t>(dc_rows) + hbase;
                if (ig_ok && ig.ng > 0) {
                    strata::kernels::native_qsa_indexer_append_groups(
                        dc_idx + static_cast<size_t>(q_row0) * static_cast<size_t>(ID),
                        nullptr, 1, static_cast<const float*>(wikn->data), eps, ig, s, rope_sc, stream);
                } else {
                    for (int t = 0; t < S;) {
                        const int first = t;
                        const int b = rows[first];
                        while (t < S && rows[t] == b) ++t;
                        const strata::core::QsaState& st = slots[static_cast<size_t>(b)]->qsa_states[qsa_index];
                        strata::kernels::copy_from_mapped(
                            st.idx_tail,
                            tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQ) + static_cast<size_t>(qsa_index - aq0)) * static_cast<size_t>(TS),
                            TS, stream);
                        const strata::kernels::QsaIndexerBuffers ib{
                            st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                            st.idx_pooled_shared ? st.page_table : nullptr,
                            (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                ? st.shared_kv->arena->total_pages : 0};
                        for (int u = first; u < t; ++u) {
                            strata::kernels::native_qsa_indexer_append(
                                dc_idx + static_cast<size_t>(q_row0 + u) * static_cast<size_t>(ID),
                                commitd + static_cast<size_t>(b) * static_cast<size_t>(CB) + 2 + (u - first),
                                0, static_cast<const float*>(wikn->data), eps, ib, s, st.max_cells, rope_sc, stream);
                        }
                    }
                }
                ++qsa_index;
            }
        }
        }

        // Split-PLE handoff when commit_mega defers Stage-0 PLE (e.g. PLE history rewind owns dc_hist).
        if (has_ple && !mega_ple_done &&
            !verifier_try_ple_rewind_commit_batch_agx(ext, slots, rows, S, hbase, dc_hist, commitd, CB, stream)) {
            for (int t = 0; t < S;) {
                const int first = t;
                const int b = rows[first];
                while (t < S && rows[t] == b) ++t;
                strata::kernels::copy_indexed(
                    slots[static_cast<size_t>(b)]->ple_hist,
                    dc_hist + static_cast<size_t>(hbase + first) * static_cast<size_t>(HS),
                    HS, commitd + static_cast<size_t>(b) * static_cast<size_t>(CB) + 1, HS, stream);
            }
        }
        return 1;
    } catch (const std::exception& e) {
        err = std::string("verify_agx grouped deferred commit: ") + e.what();
        return -1;
    }
}

void verifier_arm_done_seq_agx(ExtPtr<VerifierExt>& ext, bool ar_on, void* stream) noexcept {
    if (!ext || !env().dec_async_barrier_opt || !ar_on || stream == nullptr) {
        if (ext) ext->done_seq_armed = false;
        return;
    }
    if (ext->h_done_seq == nullptr) {
        const strata::core::OnDevice on(ext->device);
        void* h = nullptr;
        void* m = nullptr;
        if (cudaHostAlloc(&h, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&m, h, 0) != cudaSuccess) {
            if (h != nullptr) (void) cudaFreeHost(h);
            (void) cudaGetLastError();
            ext->done_seq_armed = false;
            return;
        }
        std::memset(h, 0, 64);
        ext->h_done_seq = static_cast<uint32_t*>(h);
        ext->m_done_seq = static_cast<uint32_t*>(m);
    }
    uint32_t next_seq = ext->done_seq_target + 1u;
    if (next_seq == 0u) {
        *ext->h_done_seq = 0u;
        next_seq = 1u;
    }
    if (cuda::try_dec_done_seq_signal_agx(ext->m_done_seq, next_seq, stream)) {
        ext->done_seq_target = next_seq;
        ext->done_seq_armed = true;
    } else {
        ext->done_seq_armed = false;
    }
}

bool verifier_fast_poll_pending_agx(
    const ExtPtr<VerifierExt>& ext,
    bool ar_on,
    std::chrono::steady_clock::time_point last_ring) noexcept {
    if (!ext || !env().dec_async_barrier_opt || !ar_on || !ext->done_seq_armed || ext->h_done_seq == nullptr) {
        return false;
    }
    const uint32_t cur = *static_cast<const volatile uint32_t*>(ext->h_done_seq);
    if (cur >= ext->done_seq_target) {
        return false;  // GPU signaled completion; fall through to finish batch_poll().
    }
    // Keep the 2 ms watchdog fallback intact so any async GPU error is still caught deterministically.
    const auto elapsed = std::chrono::steady_clock::now() - last_ring;
    return elapsed < std::chrono::milliseconds(2);
}

bool verifier_finish_fast_poll_agx(ExtPtr<VerifierExt>& ext, bool ar_on) noexcept {
    if (ext) ext->done_seq_armed = false;
    return env().dec_async_barrier_opt && ar_on;
}

// =================================================================================================
// Verifier Launch-Reduction Helpers (`STRATA_COMMIT_QSA_CHUNK16` & `STRATA_DEC_QSA_BATCH_APPEND`)
// =================================================================================================

bool verifier_try_qsa_commit_chunk16_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* rows, int S,
    int64_t qsa_index, int64_t nQ, int64_t MT, int64_t ID, int64_t TS, int64_t CB,
    const float* idx_raw_L, const float* tail_snap_b, const int32_t* commitb,
    const float* wikn_data, float eps, const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_scaling, void* stream,
    int64_t qi_local) noexcept {
    if (!env().commit_qsa_chunk16 || rows == nullptr || S <= 0 || idx_raw_L == nullptr ||
        tail_snap_b == nullptr || commitb == nullptr || wikn_data == nullptr) {
        return false;
    }
    const int64_t ql = (qi_local >= 0) ? qi_local : qsa_index;
    if (ql < 0 || ql >= nQ) return false;
    constexpr int kCommitMaxRuns = 128;
    int run_first[kCommitMaxRuns];
    int run_ntok[kCommitMaxRuns];
    int n_runs = 0;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        if (n_runs >= kCommitMaxRuns) return false;
        const int slot_id = rows[first];
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size() || slots[static_cast<size_t>(slot_id)] == nullptr) {
            return false;
        }
        const auto& st = slots[static_cast<size_t>(slot_id)]->qsa_states[qsa_index];
        const int32_t* pt = st.idx_pooled_shared ? st.page_table : nullptr;
        for (int j = 0; j < n_runs; ++j) {
            if (rows[run_first[j]] == slot_id) return false;
            const auto& prev = slots[static_cast<size_t>(rows[run_first[j]])]->qsa_states[qsa_index];
            const int32_t* prev_pt = prev.idx_pooled_shared ? prev.page_table : nullptr;
            if (prev.idx_tail == st.idx_tail || prev.idx_dead == st.idx_dead ||
                (!st.idx_pooled_shared && prev.idx_pooled == st.idx_pooled) ||
                (st.idx_pooled_shared && prev_pt == pt) ||
                prev.idx_block_pos == st.idx_block_pos) {
                return false;
            }
        }
        run_first[n_runs] = first;
        run_ntok[n_runs]  = t - first;
        ++n_runs;
    }
    if (n_runs <= 0) return false;

    for (int r0 = 0; r0 < n_runs; r0 += strata::kernels::QsaIndexerAppendGroups::kMax) {
        strata::kernels::QsaIndexerAppendGroups ig{};
        const int r1 = std::min(n_runs, r0 + strata::kernels::QsaIndexerAppendGroups::kMax);
        for (int r = r0; r < r1; ++r) {
            const int first = run_first[r];
            const int slot_id = rows[first];
            const auto& st = slots[static_cast<size_t>(slot_id)]->qsa_states[qsa_index];
            const int32_t* pt = st.idx_pooled_shared ? st.page_table : nullptr;
            const int64_t pp = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                   ? st.shared_kv->arena->total_pages : 0;
            auto& gr = ig.group[ig.ng++];
            gr.buffers   = strata::kernels::QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, pt, pp};
            gr.max_cells = st.max_cells;
            gr.first     = first;
            gr.ntok      = run_ntok[r];
            gr.pos_ptr   = commitb + static_cast<size_t>(slot_id) * CB + 2;
            gr.tail_src  = tail_snap_b + (static_cast<size_t>(slot_id) * nQ + ql) * TS;
        }
        strata::kernels::native_qsa_indexer_append_groups(
            idx_raw_L + static_cast<size_t>(ql * MT) * ID,
            nullptr, 1, wikn_data, eps, ig, s, rope_scaling, stream);
    }
    static std::atomic<bool> s_logged_commit_chunk16{false};
    if (!s_logged_commit_chunk16.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] commit_qsa_chunk16: active\n");
    }
    return true;
}

bool verifier_try_qsa_idx_snap_multi_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* brow, int tb, int te,
    int64_t nQall, int64_t qi, int64_t TS, float* tail_snap_b, void* stream,
    int64_t qi_local) noexcept {
    if (!env().dec_qsa_batch_append || brow == nullptr || tail_snap_b == nullptr || tb >= te || TS <= 0) {
        return false;
    }
    const int64_t ql = (qi_local >= 0) ? qi_local : qi;
    if (ql < 0 || ql >= nQall) return false;
    strata::kernels::MappedCopy batch[8];
    int cnt = 0;
    for (int t = tb; t < te; ++t) {
        if (t > tb && brow[t] == brow[t - 1]) continue;
        const int slot_id = brow[t];
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size() || slots[static_cast<size_t>(slot_id)] == nullptr) {
            return false;
        }
        batch[cnt++] = strata::kernels::MappedCopy{
            tail_snap_b + (static_cast<size_t>(slot_id) * nQall + ql) * TS,
            slots[static_cast<size_t>(slot_id)]->qsa_states[qi].idx_tail,
            TS};
        if (cnt == 8) {
            strata::kernels::copy_from_mapped_multi(batch, cnt, stream);
            cnt = 0;
        }
    }
    if (cnt > 0) {
        strata::kernels::copy_from_mapped_multi(batch, cnt, stream);
    }
    static std::atomic<bool> s_logged_qsa_batch_append{false};
    if (!s_logged_qsa_batch_append.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] dec_qsa_batch_append: active\n");
    }
    return true;
}

bool verifier_try_kv_append_q4_batch_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* brow, int tb, int te,
    int64_t qi, const int32_t* step, int step_stride, const float* kcur, const float* vcur,
    int cur_stride, const strata::kernels::QsaShapes& s, void* stream) noexcept {
    if (!env().dec_qsa_batch_append || brow == nullptr || step == nullptr || kcur == nullptr || vcur == nullptr) {
        return false;
    }
    const int n = te - tb;
    if (n <= 1) return false;
    // Validate all tokens are pure VRAM Q4_0 (no host mirror, no hybrid, no INT8/FP16).
    for (int t = tb; t < te; ++t) {
        const int slot_id = brow[t];
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size() || slots[static_cast<size_t>(slot_id)] == nullptr) {
            return false;
        }
        const auto& st = slots[static_cast<size_t>(slot_id)]->qsa_states[qi];
        if (!st.kv_q4 || st.kv_hybrid || st.kv_int8 || st.host.present() ||
            st.k_q4 == nullptr || st.v_q4 == nullptr || st.page_table == nullptr) {
            return false;
        }
    }
    // Launch in CUDA-Graph-safe by-value slices of up to kQsaQ4AppendBatchMax (32) tokens.
    for (int t0 = tb; t0 < te; t0 += cuda::kQsaQ4AppendBatchMax) {
        const int m = std::min(te - t0, cuda::kQsaQ4AppendBatchMax);
        cuda::QsaQ4AppendBatchAgx desc{};
        desc.n_tokens = m;
        for (int i = 0; i < m; ++i) {
            const auto& st = slots[static_cast<size_t>(brow[t0 + i])]->qsa_states[qi];
            desc.k_q4[i]       = st.k_q4;
            desc.v_q4[i]       = st.v_q4;
            desc.page_table[i] = st.page_table;
        }
        if (!cuda::try_kv_append_q4_groups_agx(
                desc, step + static_cast<size_t>(t0) * step_stride, step_stride,
                kcur + static_cast<size_t>(t0) * cur_stride,
                vcur + static_cast<size_t>(t0) * cur_stride,
                cur_stride, static_cast<int>(s.n_head_kv), static_cast<int>(s.head_dim),
                static_cast<int>(s.page_size), stream)) {
            return false;
        }
    }
    return true;
}

bool verifier_try_gdn_step_norm_groups_q8_agx(
    const strata::kernels::GdnGroups& gg, int tb, const float* hb, int C,
    const float* gate, const float* beta, const float* z, const float* gamma,
    float eps, float* y, int HK, int HV, void* xq, void* stream) noexcept {
    if (!env().dec_qsa_batch_append || tb <= 0 || gg.n <= 0 || xq == nullptr) return false;
    strata::kernels::GdnGroups rel = gg;
    for (int i = 0; i < rel.n; ++i) {
        if (rel.first[i] < tb) return false;
        rel.first[i] -= tb;
    }
    const size_t ZV = static_cast<size_t>(HV) * 128u;
    strata::kernels::gdn_step_norm_groups_q8(
        rel, hb + static_cast<size_t>(tb) * C, C,
        gate + static_cast<size_t>(tb) * HV,
        beta + static_cast<size_t>(tb) * HV,
        z + static_cast<size_t>(tb) * ZV,
        gamma, eps, y + static_cast<size_t>(tb) * ZV,
        HK, HV, false, stream, false, xq);
    return true;
}

// =================================================================================================
// In-Graph Adaptive Verify Truncation (`STRATA_VERIFY_MOE_TRUNC_TAU > 0`) & Deferred GPU EOS
// =================================================================================================

void verifier_stage_moe_trunc_agx(const ExtPtr<VerifierExt>& ext, const int* rows, int S,
                                  const float* draft_probs, float tau_override,
                                  const int* slot_real_lens) noexcept {
    if (!ext || ext->h_moe_trunc == nullptr) return;
    const float tau = (tau_override >= 0.0f) ? tau_override : env().verify_moe_trunc_tau;
    const bool pad_mode = (env().graph_collapse_mode >= 2) || (slot_real_lens != nullptr);
    cuda::VerifyMoeTruncDesc& d = *ext->h_moe_trunc;
    if ((!(tau > 0.0f) && !pad_mode) || rows == nullptr || S <= 1) {
        d.tau = 0.0f;
        d.n_slots = 0;
        d.total_rows = 0;
        d.has_pad_rows = 0;
        std::atomic_thread_fence(std::memory_order_release);
        return;
    }
    const int n_clamped = std::min(S, cuda::kMoeTruncMaxRows);
    d.tau = (tau > 0.0f) ? tau : 0.0f;
    d.total_rows = n_clamped;
    int ns = 0;
    int32_t any_pad = 0;
    for (int t = 0; t < n_clamped;) {
        const int b = rows[t];
        const int f = t;
        while (t < n_clamped && rows[t] == b) ++t;
        const int slen = t - f;
        if (ns < cuda::kMoeTruncMaxSlots) {
            d.slot_first[ns] = static_cast<int16_t>(f);
            d.slot_len[ns] = static_cast<int16_t>(slen);
            int rlen = (slot_real_lens != nullptr) ? slot_real_lens[ns] : slen;
            if (rlen <= 0 || rlen > slen) rlen = slen;
            d.slot_real_len[ns] = static_cast<int16_t>(rlen);
            if (rlen < slen) any_pad = 1;
            ++ns;
        }
        d.draft_prob[f] = 1.0f;  // Anchor row 0 is ALWAYS kept (p=1.0).
        for (int u = f + 1; u < t; ++u) {
            const float raw = (draft_probs != nullptr) ? draft_probs[u] : 1.0f;
            d.draft_prob[u] = (raw > 0.0f && raw <= 1.0f) ? raw : 1.0f;
        }
    }
    d.has_pad_rows = any_pad;
    if (!(d.tau > 0.0f) && any_pad == 0) {
        d.n_slots = 0;
        d.total_rows = 0;
    } else {
        d.n_slots = ns;
    }
    std::atomic_thread_fence(std::memory_order_release);
}

void verifier_disarm_moe_trunc_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    if (!ext || ext->h_moe_trunc == nullptr) return;
    ext->h_moe_trunc->tau = 0.0f;
    ext->h_moe_trunc->n_slots = 0;
    ext->h_moe_trunc->total_rows = 0;
    ext->h_moe_trunc->has_pad_rows = 0;
    std::atomic_thread_fence(std::memory_order_release);
}

bool verifier_need_moe_trunc_agx(const ExtPtr<VerifierExt>& ext, bool batch_rec, int n_rows) noexcept {
    if (!ext || ext->h_moe_trunc == nullptr || ext->m_moe_trunc == nullptr || n_rows <= 1) {
        return false;
    }
    const float tau = env().verify_moe_trunc_tau;
    const bool pad_mode = batch_rec && (env().graph_collapse_mode >= 2);
    if (!(tau > 0.0f) && !pad_mode) return false;
    // Solo C1 capture (batch_rec == false) runs before requests when h_moe_trunc->n_slots == 0:
    // allow capture for n_rows > 2 when tau > 0 so standalone fallback mask also executes on replay.
    if (!batch_rec) return (tau > 0.0f) && (n_rows > 2);
    const cuda::VerifyMoeTruncDesc& d = *ext->h_moe_trunc;
    if (d.n_slots <= 0) return false;
    if (pad_mode && d.has_pad_rows != 0 && d.n_slots >= 2) return true;
    if (tau > 0.0f) {
        const int ns = std::min(d.n_slots, cuda::kMoeTruncMaxSlots);
        for (int i = 0; i < ns; ++i) {
            if (d.slot_len[i] > 2) return true;
        }
    }
    return false;
}

const cuda::VerifyMoeTruncDesc* verifier_moe_trunc_desc_agx(const ExtPtr<VerifierExt>& ext,
                                                            bool batch_rec, int n_rows) noexcept {
    if (!ext || ext->m_moe_trunc == nullptr || n_rows <= 1) return nullptr;
    const bool tau_on = (env().verify_moe_trunc_tau > 0.0f);
    const bool pad_on = batch_rec && (env().graph_collapse_mode >= 2);
    if (!tau_on && !pad_on) return nullptr;
    if (tau_on) {
        static std::atomic<bool> s_logged_moe_trunc_fused{false};
        if (!s_logged_moe_trunc_fused.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] verify_moe_trunc: active (fused router+plan, tau=%.3f)\n",
                         static_cast<double>(env().verify_moe_trunc_tau));
        }
    }
    return ext->m_moe_trunc;
}

bool verifier_try_moe_trunc_mask_agx(const ExtPtr<VerifierExt>& ext, int32_t* expert_ids_base,
                                     int tb, int n_rows, int k_experts, void* stream,
                                     bool batch_rec) noexcept {
    if (!verifier_need_moe_trunc_agx(ext, batch_rec, n_rows) ||
        expert_ids_base == nullptr || k_experts <= 0) {
        return false;
    }
    if (env().verify_moe_trunc_tau > 0.0f) {
        static std::atomic<bool> s_logged_moe_trunc{false};
        if (!s_logged_moe_trunc.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] verify_moe_trunc: active (tau=%.3f)\n",
                         static_cast<double>(env().verify_moe_trunc_tau));
        }
    }
    return cuda::try_piped_moe_trunc_mask_agx(ext->m_moe_trunc, expert_ids_base, tb, n_rows, k_experts, stream);
}

void verifier_configure_deferred_eos_agx(ExtPtr<VerifierExt>& ext, const int64_t* eos_ids, int n_eos) noexcept {
    if (!env().deferred_gpu_eos || !ext) return;
    if (ext->h_eos == nullptr) {
        const strata::core::OnDevice on(ext->device);
        void* hp = nullptr;
        void* mp = nullptr;
        if (cudaHostAlloc(&hp, sizeof(cuda::DeferredGpuEosState),
                          cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&mp, hp, 0) == cudaSuccess) {
            std::memset(hp, 0, sizeof(cuda::DeferredGpuEosState));
            ext->h_eos = static_cast<cuda::DeferredGpuEosState*>(hp);
            ext->m_eos = static_cast<cuda::DeferredGpuEosState*>(mp);
        } else {
            if (hp != nullptr) (void) cudaFreeHost(hp);
            (void) cudaGetLastError();
            return;
        }
    }
    cuda::DeferredGpuEosState& st = *ext->h_eos;
    std::memset(&st, 0, sizeof(st));
    bool overflow = (n_eos > cuda::kDeferredEosMaxStopIds) || (n_eos < 0);
    const int lim = (n_eos > 0) ? std::min(n_eos, cuda::kDeferredEosMaxStopIds) : 0;
    for (int i = 0; i < lim; ++i) {
        if (eos_ids == nullptr || eos_ids[i] < INT32_MIN || eos_ids[i] > INT32_MAX) {
            overflow = true;
            break;
        }
        st.eos_ids[i] = static_cast<int32_t>(eos_ids[i]);
    }
    st.n_eos = overflow ? 0 : lim;
    st.overflow_flag = overflow ? 1u : 0u;
    ext->eos_expected_seq = 0;
    ext->eos_configured = true;
    std::atomic_thread_fence(std::memory_order_release);
}

void verifier_arm_deferred_eos_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    if (!env().deferred_gpu_eos || !ext || ext->h_eos == nullptr || !ext->eos_configured) return;
    uint64_t next_seq = ++ext->eos_expected_seq;
    if (next_seq == 0ull) next_seq = ++ext->eos_expected_seq;
    ext->h_eos->armed_seq = next_seq;
    ext->h_eos->eos_hit_flag = 0u;
    ext->h_eos->eos_row_mask = 0u;
    std::atomic_thread_fence(std::memory_order_release);
}

void verifier_record_deferred_eos_agx(const ExtPtr<VerifierExt>& ext, int32_t* d_out_toks,
                                      int n_rows, void* stream) noexcept {
    if (!env().deferred_gpu_eos || !ext || ext->m_eos == nullptr ||
        d_out_toks == nullptr || n_rows <= 0) {
        return;
    }
    {
        static std::atomic<bool> s_logged_def_eos{false};
        if (!s_logged_def_eos.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] deferred_gpu_eos: active\n");
        }
    }
    (void) cuda::try_deferred_gpu_eos_check_agx(d_out_toks, n_rows, ext->m_eos, stream);
}

void verifier_refresh_deferred_eos_agx(const ExtPtr<VerifierExt>& ext, const int32_t* h_out_toks,
                                       int n_rows) noexcept {
    if (!env().deferred_gpu_eos || !ext || ext->h_eos == nullptr ||
        !ext->eos_configured || ext->eos_expected_seq == 0ull) {
        return;
    }
    cuda::DeferredGpuEosState& st = *ext->h_eos;
    if (st.overflow_flag != 0u || h_out_toks == nullptr || n_rows <= 0) {
        st.eos_hit_flag = 1u;
        st.packed_seq_flag = (ext->eos_expected_seq << 1) | 1ull;
        std::atomic_thread_fence(std::memory_order_release);
        return;
    }
    uint32_t mask = 0u;
    const int lim_rows = std::min(n_rows, 32);
    const int n_eos = std::min(st.n_eos, cuda::kDeferredEosMaxStopIds);
    for (int t = 0; t < lim_rows; ++t) {
        const int32_t tok = h_out_toks[t];
        for (int e = 0; e < n_eos; ++e) {
            if (tok == st.eos_ids[e]) {
                mask |= (1u << static_cast<uint32_t>(t));
                break;
            }
        }
    }
    const uint32_t any = (mask != 0u) ? 1u : 0u;
    st.eos_row_mask = mask;
    st.eos_hit_flag = any;
    st.packed_seq_flag = (ext->eos_expected_seq << 1) | static_cast<uint64_t>(any);
    std::atomic_thread_fence(std::memory_order_release);
}

bool verifier_deferred_eos_fast_clear_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    if (!env().deferred_gpu_eos || !ext || ext->h_eos == nullptr ||
        !ext->eos_configured || ext->eos_expected_seq == 0ull) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t packed = *static_cast<const volatile uint64_t*>(&ext->h_eos->packed_seq_flag);
    return packed == (ext->eos_expected_seq << 1);
}

void verifier_snapshot_deferred_eos_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    if (!ext) return;
    ext->eos_fast_clear_snap = verifier_deferred_eos_fast_clear_agx(ext);
}

bool verifier_consume_deferred_eos_agx(const ExtPtr<VerifierExt>& ext, bool is_live_buf) noexcept {
    if (!ext || !env().deferred_gpu_eos) return false;
    if (is_live_buf) return verifier_deferred_eos_fast_clear_agx(ext);
    const bool v = ext->eos_fast_clear_snap;
    ext->eos_fast_clear_snap = false;
    return v;
}

// =================================================================================================
// Single-Launch Heterogeneous Stage Commit Mega-Kernel (`STRATA_FUSE_COMMIT_MEGA=1`)
// =================================================================================================

namespace {

template <typename EnvT>
auto ple_history_rewind_active_agx(const EnvT& f, int) noexcept -> decltype(static_cast<bool>(f.ple_history_rewind)) {
    return static_cast<bool>(f.ple_history_rewind);
}

template <typename EnvT>
bool ple_history_rewind_active_agx(const EnvT&, long) noexcept {
    return false;
}

}  // namespace

bool verifier_try_commit_mega_batch_agx(
    const strata::core::ModelGeometry& g,
    const strata::core::WeightTable& wt,
    const std::vector<strata::core::SessionState*>& slots,
    int64_t lb, int64_t le,
    const int* rows, int S, int hbase, int layer_rows, int max_t,
    bool has_ple, float eps,
    const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_sc,
    const float* qkv_L, const float* h_L, const float* gate_L,
    const float* beta_L, const float* idx_raw_L, const float* ple_hist_src,
    const float* tail_snap_b,
    int32_t* commit_dst, const int32_t* commit_src,
    void* stream, bool is_deferred, bool* out_ple_handled) noexcept {
    if (out_ple_handled != nullptr) *out_ple_handled = false;
    if (!env().fuse_commit_mega || rows == nullptr || S <= 0 || layer_rows <= 0 || max_t <= 0 ||
        commit_dst == nullptr || commit_src == nullptr || tail_snap_b == nullptr ||
        qkv_L == nullptr || h_L == nullptr || gate_L == nullptr || beta_L == nullptr ||
        idx_raw_L == nullptr || g.ssm_d_conv != 4 || g.ssm_state_size != 128) {
        return false;
    }

    // Never copy 9-row HS from a 1-row STRATA_PLE_HISTORY_REWIND dc_hist_ buffer (prevents 9x OOB / Xid 31).
    const bool defer_ple_to_caller = has_ple && ple_history_rewind_active_agx(env(), 0);
    if (defer_ple_to_caller && out_ple_handled == nullptr) return false;
    const bool run_ple_in_mega = has_ple && (ple_hist_src != nullptr) && !defer_ple_to_caller;

    int64_t qsa_start = 0, gdn_start = 0;
    for (int64_t l = 0; l < lb; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++qsa_start;
        else ++gdn_start;
    }
    int64_t n_qsa_stage = 0, n_gdn_stage = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++n_qsa_stage;
        else ++n_gdn_stage;
    }
    if (n_gdn_stage == 0 && n_qsa_stage == 0) {
        return false;
    }

    const VerifierStageArenaPlan ap = verifier_compute_stage_arena_agx(
        g, lb, le, static_cast<uint64_t>(g.n_gdn_layers()), static_cast<uint64_t>(g.n_qsa_layers()));
    const int64_t nQ_b = static_cast<int64_t>(ap.nQ_alloc);
    const int64_t ag0 = is_deferred ? gdn_start : ap.g0;
    const int64_t aq0 = is_deferred ? qsa_start : ap.q0;
    const int64_t C = g.ssm_conv_channels;
    const int64_t HV = g.ssm_v_heads;
    const int64_t ID = g.idx_key_dim;
    const int64_t CB = 2 + static_cast<int64_t>(max_t);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = static_cast<int64_t>(strata::kernels::NG_HIST) *
                       static_cast<int64_t>(strata::kernels::NG_HC_DIM);
    const uint64_t gdn_conv_off =
        static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
        static_cast<uint64_t>(g.ssm_state_size);
    const uint64_t gdn_floats =
        gdn_conv_off + static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);

    cuda::CommitMegaParamAgx p{};
    p.gdn_floats = gdn_floats;
    p.gdn_conv_off = gdn_conv_off;
    p.gdn_layer_rows = layer_rows;
    p.qsa_layer_rows = layer_rows;
    p.commit_stride = CB;
    p.idx_block = s.idx_block;
    p.idx_key_dim = ID;
    p.idx_rot_dim = s.n_rot;
    p.page_size = s.page_size;
    p.ple_hist_floats = HS;
    p.eps = eps;
    const auto rka = rope_sc.kernel_args(static_cast<int>(s.n_rot));
    p.rope_freq_base = static_cast<float>(rope_sc.freq_base);
    p.rope_freq_scale = rka.freq_scale;
    p.rope_corr_low = rka.corr_low;
    p.rope_corr_high = rka.corr_high;
    p.rope_ext_factor = rka.ext_factor;
    p.rope_attn_factor = rka.attn_factor;
    p.conv_channels = static_cast<int32_t>(C);
    p.h_k = static_cast<int32_t>(g.ssm_k_heads);
    p.h_v = static_cast<int32_t>(HV);
    p.n_gdn = static_cast<int32_t>(n_gdn_stage);
    p.n_qsa = 0;
    p.has_ple = run_ple_in_mega ? 1 : 0;
    p.mirror_commit = 1;

    const int64_t gdn_row0 = (gdn_start - ag0) * static_cast<int64_t>(layer_rows) + hbase;
    const int64_t qsa_row0 = (qsa_start - aq0) * static_cast<int64_t>(layer_rows) + hbase;
    if (gdn_row0 < 0 || qsa_row0 < 0) return false;
    p.qkv_base = qkv_L + static_cast<size_t>(gdn_row0) * static_cast<size_t>(C);
    p.h_base = h_L + static_cast<size_t>(gdn_row0) * static_cast<size_t>(C);
    p.gate_base = gate_L + static_cast<size_t>(gdn_row0) * static_cast<size_t>(HV);
    p.beta_base = beta_L + static_cast<size_t>(gdn_row0) * static_cast<size_t>(HV);
    p.idx_raw_base = idx_raw_L + static_cast<size_t>(qsa_row0) * static_cast<size_t>(ID);
    p.ple_hist_src = run_ple_in_mega ? ple_hist_src : nullptr;

    // Collect unique contiguous slot runs and verify non-aliasing across runs.
    int run_slot[cuda::kCommitMegaMaxRuns];
    for (int t = 0; t < S;) {
        if (p.n_runs >= cuda::kCommitMegaMaxRuns) return false;
        const int first = t;
        const int b = rows[first];
        if (b < 0 || static_cast<size_t>(b) >= slots.size() || slots[static_cast<size_t>(b)] == nullptr) return false;
        for (int j = 0; j < p.n_runs; ++j) {
            if (run_slot[j] == b) return false;
        }
        while (t < S && rows[t] == b) ++t;
        strata::core::SessionState& sx = *slots[static_cast<size_t>(b)];
        if (n_gdn_stage > 0) {
            if (sx.gdn_state == nullptr || gdn_start < sx.gdn_ord0) return false;
        }
        auto& rd = p.runs[p.n_runs];
        rd.gdn_state_base = (n_gdn_stage > 0)
                                ? (sx.gdn_state + static_cast<size_t>(gdn_start - sx.gdn_ord0) * gdn_floats)
                                : nullptr;
        for (int j = 0; j < p.n_runs; ++j) {
            if (rd.gdn_state_base != nullptr && p.runs[j].gdn_state_base == rd.gdn_state_base) return false;
        }
        rd.commit_dst = commit_dst + static_cast<size_t>(b) * static_cast<size_t>(CB);
        rd.commit_src = commit_src + static_cast<size_t>(b) * static_cast<size_t>(CB);
        rd.ple_hist_dst = run_ple_in_mega ? sx.ple_hist : nullptr;
        if (run_ple_in_mega && rd.ple_hist_dst == nullptr) return false;
        rd.first = first;
        rd.ntok = t - first;
        rd.ple_row_off = hbase + first;
        run_slot[p.n_runs] = b;
        ++p.n_runs;
    }
    if (p.n_runs <= 0) return false;

    // Validate all QSA layer weights & decide whether QSA commits run inside commit_mega or split right after
    // (unpaged pools with zero-shadow/indexer_tc/mrope_decoupled, coarse_s4, e12, rope_table, or >cap split cleanly
    // so commit_mega STILL fuses all GDN + mapped-copy + PLE commits into 1 launch in live production).
    bool split_qsa_fallback = false;
    if (n_qsa_stage > 0) {
        if (n_qsa_stage > cuda::kCommitMegaMaxQsaLayers ||
            n_qsa_stage * static_cast<int64_t>(p.n_runs) > cuda::kCommitMegaMaxQsaEntries ||
            env().qsa_coarse_s4 > 0 ||
            strata::kernels::e12_decode::e12_decode_enabled() ||
            strata::kernels::rope_table_opted_in()) {
            split_qsa_fallback = true;
        }
        int64_t qi_local = 0;
        int64_t qi_global = qsa_start;
        for (int64_t l = lb; l < le; ++l) {
            if (!strata::core::is_qsa_layer(g, l)) continue;
            const strata::core::LayerView v(wt, l);
            const strata::core::WeightRef* wikn = v.get("indexer.k_norm.weight");
            if (wikn == nullptr || wikn->data == nullptr) return false;
            const int64_t tail_qi = qi_global - ap.q0;
            if (tail_qi < 0 || tail_qi >= nQ_b) return false;
            for (int r = 0; r < p.n_runs; ++r) {
                const int b = run_slot[r];
                if (slots[static_cast<size_t>(b)]->qsa_states == nullptr) return false;
            }
            if (!split_qsa_fallback) {
                p.qsa_wikn[qi_local] = static_cast<const float*>(wikn->data);
                const int entry_base = p.n_qsa_entries;
                for (int r = 0; r < p.n_runs; ++r) {
                    const int b = run_slot[r];
                    const auto& st = slots[static_cast<size_t>(b)]->qsa_states[qi_global];
                    const int32_t* pt = st.idx_pooled_shared ? st.page_table : nullptr;
                    const int64_t pp = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                           ? st.shared_kv->arena->total_pages : 0;
                    if (st.idx_tail == nullptr || st.idx_dead == nullptr || st.idx_block_pos == nullptr) return false;
                    if (!st.idx_pooled_shared && st.idx_pooled == nullptr) return false;
                    if (st.idx_pooled_shared && (pt == nullptr || pp <= 0 || st.idx_pooled == nullptr)) return false;
                    if (env().mrope_decoupled_prefill ||
                        (pt == nullptr &&
                         (env().qsa_indexer_tc > 0 || env().qsa_indexer_tc_zeroshadow > 0))) {
                        split_qsa_fallback = true;
                        break;
                    }
                    for (int j = entry_base; j < p.n_qsa_entries; ++j) {
                        const auto& prev = p.qsa[j];
                        if (prev.tail == st.idx_tail || prev.dead == st.idx_dead ||
                            (!st.idx_pooled_shared && prev.pooled == st.idx_pooled) ||
                            (st.idx_pooled_shared && prev.page_table == pt) ||
                            prev.block_pos == st.idx_block_pos) {
                            split_qsa_fallback = true;
                            break;
                        }
                    }
                    if (split_qsa_fallback) break;
                    auto& e = p.qsa[p.n_qsa_entries++];
                    e.tail = st.idx_tail;
                    e.dead = st.idx_dead;
                    e.pooled = st.idx_pooled;
                    e.block_pos = st.idx_block_pos;
                    e.page_table = pt;
                    e.tail_src = tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQ_b) + static_cast<size_t>(tail_qi)) * static_cast<size_t>(TS);
                    e.total_pages = static_cast<int32_t>(pp);
                    e.max_cells = static_cast<int32_t>(st.max_cells);
                    e.qsa_layer = static_cast<int16_t>(qi_local);
                    e.run_idx = static_cast<int16_t>(r);
                }
            }
            ++qi_local;
            ++qi_global;
        }
        if (split_qsa_fallback) {
            p.n_qsa = 0;
            p.n_qsa_entries = 0;
        } else {
            p.n_qsa = static_cast<int32_t>(n_qsa_stage);
        }
    }

    // Require at least one fused GDN/QSA/PLE subsystem inside the mega-kernel launch.
    if (p.n_gdn == 0 && p.n_qsa_entries == 0 && p.has_ple == 0) {
        return false;
    }

    if (n_gdn_stage > 0) {
        bool deltalog_ok = gdn_deltalog_split4_enabled_agx() &&
                           gdn_batch_gdn_groups_allowed_agx(S, p.n_runs, max_t);
        if (deltalog_ok) {
            for (int r = 0; r < p.n_runs; ++r) {
                if (p.runs[r].ntok <= 0 || p.runs[r].ntok > kGdnDeltaLogM) {
                    deltalog_ok = false;
                    break;
                }
                strata::core::SessionState& sx = *slots[static_cast<size_t>(run_slot[r])];
                void* ring_base = verifier_resolve_gdn_deltalog_ring_base_agx(
                    sx, gdn_start, static_cast<int>(n_gdn_stage),
                    static_cast<int>(g.ssm_k_heads), static_cast<int>(HV), stream);
                if (ring_base == nullptr) {
                    deltalog_ok = false;
                    break;
                }
                for (int prev = 0; prev < r; ++prev) {
                    if (p.runs[prev].gdn_deltalog_ring_base == ring_base) {
                        deltalog_ok = false;
                        break;
                    }
                }
                if (!deltalog_ok) break;
                p.runs[r].gdn_deltalog_ring_base = ring_base;
            }
        }
        if (deltalog_ok) {
            p.gdn_deltalog_mode = 1;
            p.gdn_deltalog_ring_m = kGdnDeltaLogM;
        } else {
            for (int r = 0; r < p.n_runs; ++r) p.runs[r].gdn_deltalog_ring_base = nullptr;
            p.gdn_deltalog_mode = 0;
            p.gdn_deltalog_ring_m = 0;
            for (int r = 0; r < p.n_runs; ++r) {
                strata::core::SessionState& sx = *slots[static_cast<size_t>(run_slot[r])];
                for (int64_t k = 0; k < n_gdn_stage; ++k) {
                    sx.flush_gdn_deferred_layer(gdn_start + k, stream);
                }
            }
        }
    }

    if (!cuda::try_commit_mega_stage_agx(p, stream)) {
        return false;
    }

    if (split_qsa_fallback && n_qsa_stage > 0) {
        try {
        int64_t qi_global = qsa_start;
        for (int64_t l = lb; l < le; ++l) {
            if (!strata::core::is_qsa_layer(g, l)) continue;
            const strata::core::LayerView v(wt, l);
            const strata::core::WeightRef* wikn = v.get("indexer.k_norm.weight");
            const int64_t tail_qi = qi_global - ap.q0;
            const int64_t q_row0 = (qi_global - aq0) * static_cast<int64_t>(layer_rows) + hbase;

            strata::kernels::QsaIndexerAppendGroups ig{};
            bool ig_ok = (p.n_runs <= strata::kernels::QsaIndexerAppendGroups::kMax);
            for (int r = 0; r < p.n_runs && ig_ok; ++r) {
                const int b = run_slot[r];
                const auto& st = slots[static_cast<size_t>(b)]->qsa_states[qi_global];
                const int32_t* pt = st.idx_pooled_shared ? st.page_table : nullptr;
                const int64_t pp = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                       ? st.shared_kv->arena->total_pages : 0;
                for (int j = 0; j < ig.ng; ++j) {
                    const auto& prev = ig.group[j].buffers;
                    if (prev.tail == st.idx_tail || prev.dead == st.idx_dead ||
                        (!st.idx_pooled_shared && prev.pooled == st.idx_pooled) ||
                        (st.idx_pooled_shared && prev.page_table == pt) ||
                        prev.block_pos == st.idx_block_pos) {
                        ig_ok = false;
                        break;
                    }
                }
                if (!ig_ok) break;
                auto& gr = ig.group[ig.ng++];
                gr.buffers   = strata::kernels::QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, pt, pp};
                gr.max_cells = st.max_cells;
                gr.first     = p.runs[r].first;
                gr.ntok      = p.runs[r].ntok;
                gr.pos_ptr   = commit_dst + static_cast<size_t>(b) * static_cast<size_t>(CB) + 2;
                gr.tail_src  = tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQ_b) + static_cast<size_t>(tail_qi)) * static_cast<size_t>(TS);
            }
            if (ig_ok && ig.ng > 0) {
                strata::kernels::native_qsa_indexer_append_groups(
                    idx_raw_L + static_cast<size_t>(q_row0) * static_cast<size_t>(ID),
                    nullptr, 1, static_cast<const float*>(wikn->data), eps, ig, s, rope_sc, stream);
            } else {
                for (int r = 0; r < p.n_runs; ++r) {
                    const int b = run_slot[r];
                    const int first = p.runs[r].first;
                    const int ntok = p.runs[r].ntok;
                    const auto& st = slots[static_cast<size_t>(b)]->qsa_states[qi_global];
                    strata::kernels::copy_from_mapped(
                        st.idx_tail,
                        tail_snap_b + (static_cast<size_t>(b) * static_cast<size_t>(nQ_b) + static_cast<size_t>(tail_qi)) * static_cast<size_t>(TS),
                        TS, stream);
                    const strata::kernels::QsaIndexerBuffers ib{
                        st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                        st.idx_pooled_shared ? st.page_table : nullptr,
                        (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                            ? st.shared_kv->arena->total_pages : 0};
                    for (int u = 0; u < ntok; ++u) {
                        strata::kernels::native_qsa_indexer_append(
                            idx_raw_L + static_cast<size_t>(q_row0 + first + u) * static_cast<size_t>(ID),
                            commit_dst + static_cast<size_t>(b) * static_cast<size_t>(CB) + 2 + u,
                            0, static_cast<const float*>(wikn->data), eps, ib, s, st.max_cells, rope_sc, stream);
                    }
                }
            }
            ++qi_global;
        }
        } catch (...) {
            return false;
        }
    }

    if (out_ple_handled != nullptr) *out_ple_handled = run_ple_in_mega;
    static std::atomic<bool> s_logged_commit_mega{false};
    if (!s_logged_commit_mega.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] fuse_commit_mega: active (runs=%d, gdn=%d, qsa_in_mega=%d, qsa_split=%lld, ple_in_mega=%d)\n",
                     p.n_runs, p.n_gdn, p.n_qsa,
                     static_cast<long long>(split_qsa_fallback ? n_qsa_stage : 0),
                     run_ple_in_mega ? 1 : 0);
    }
    return true;
}

// =================================================================================================
// Double-Buffered IndirectSlotMapDesc[kIndirectMaxGroups][2] Runtime & All 14 Consumer Dispatchers
// (`STRATA_INDIRECT_KNAPSACK=1`, default 0 -> upstream-identical)
// =================================================================================================

namespace {

int indirect_resolve_gid(VerifierExt& ext, int hbase) noexcept {
    for (int i = 0; i < ext.indirect_hbase_count; ++i) {
        if (ext.indirect_hbase_map[i] == hbase) return i;
    }
    if (ext.indirect_hbase_count >= kIndirectMaxGroups) return -1;
    const int gid = ext.indirect_hbase_count++;
    ext.indirect_hbase_map[gid] = hbase;
    return gid;
}

int indirect_find_gid(const VerifierExt& ext, int hbase) noexcept {
    for (int i = 0; i < ext.indirect_hbase_count; ++i) {
        if (ext.indirect_hbase_map[i] == hbase) return i;
    }
    return -1;
}

bool indirect_ensure_buffers(VerifierExt& ext, int n_qsa_stage) noexcept {
    const int req_nq = std::max(1, n_qsa_stage);
    if (req_nq > kIndirectMaxQsaStage) return false;
    if (ext.h_indirect_desc != nullptr && ext.d_indirect_desc != nullptr &&
        ext.d_indirect_slot_tbl != nullptr &&
        ext.d_indirect_row_pools != nullptr && ext.indirect_row_pools_nqsa >= req_nq) {
        return true;
    }
    const strata::core::OnDevice on(ext.device);
    const size_t hbytes = static_cast<size_t>(kIndirectMaxGroups * kIndirectMaxBufs) * sizeof(IndirectSlotMapDesc);
    const size_t dbytes = static_cast<size_t>(kIndirectMaxGroups) * sizeof(IndirectSlotMapDesc);
    if (ext.h_indirect_desc == nullptr) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, hbytes, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::memset(hp, 0, hbytes);
        ext.h_indirect_desc = static_cast<IndirectSlotMapDesc*>(hp);
    }
    if (ext.d_indirect_desc == nullptr) {
        void* dp = nullptr;
        if (cudaMalloc(&dp, dbytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaMemset(dp, 0, dbytes);
        ext.d_indirect_desc = static_cast<IndirectSlotMapDesc*>(dp);
    }
    if (ext.d_indirect_slot_tbl == nullptr) {
        void* tp = nullptr;
        if (cudaMalloc(&tp, sizeof(IndirectSlotTableDev)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaMemset(tp, 0, sizeof(IndirectSlotTableDev));
        ext.d_indirect_slot_tbl = static_cast<IndirectSlotTableDev*>(tp);
        ext.indirect_slot_tbl_valid = false;
        ext.indirect_slot_tbl_epoch = 0;
    }
    if (ext.d_indirect_row_pools == nullptr || ext.indirect_row_pools_nqsa < req_nq) {
        if (ext.d_indirect_row_pools != nullptr) {
            (void) cudaFree(ext.d_indirect_row_pools);
            ext.d_indirect_row_pools = nullptr;
        }
        const size_t pcount = static_cast<size_t>(kIndirectMaxGroups) *
                              static_cast<size_t>(req_nq) * static_cast<size_t>(kIndirectMaxT);
        void* rp = nullptr;
        if (cudaMalloc(&rp, pcount * sizeof(strata::kernels::QsaAttnPools)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaMemset(rp, 0, pcount * sizeof(strata::kernels::QsaAttnPools));
        ext.d_indirect_row_pools = static_cast<strata::kernels::QsaAttnPools*>(rp);
        ext.indirect_row_pools_nqsa = req_nq;
    }
    return true;
}

const IndirectSlotMapDesc* indirect_cur_d_desc(const VerifierExt& ext) noexcept {
    if (ext.d_indirect_desc == nullptr) return nullptr;
    const int gid = ext.indirect_active_now ? ext.indirect_active_gid : ext.indirect_commit_gid;
    if (gid < 0 || gid >= kIndirectMaxGroups) return nullptr;
    return ext.d_indirect_desc + gid;
}

void indirect_log_skip_streamed_kv_once_agx() noexcept {
    static std::atomic<bool> s_logged_ik_skip_stream{false};
    if (!s_logged_ik_skip_stream.load(std::memory_order_relaxed) &&
        !s_logged_ik_skip_stream.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] indirect_knapsack: skipped (streamed KV active; requires pure VRAM KV)\n");
    }
}

bool indirect_fast_check_slot_table_agx(
    const VerifierExt& ext, const std::vector<strata::core::SessionState*>& slots,
    int64_t gdn_start, int64_t n_gdn_stage, int64_t qsa_start, int64_t n_qsa_stage,
    uint64_t gdn_floats, uint64_t gdn_conv_off, size_t ple_hs,
    bool ple_active, bool ple_rw, bool use_deltalog, const void* stream) noexcept {
    if (!ext.indirect_slot_tbl_valid || ext.indirect_slot_tbl_stream != stream) return false;
    const uint64_t cur_ep = indirect_slot_table_epoch_agx();
    if (cur_ep == 0ull || ext.indirect_slot_tbl_epoch != cur_ep) return false;

    const auto& sh = ext.h_indirect_slot_tbl_shadow;
    if (sh.n_slots != static_cast<int32_t>(slots.size()) ||
        sh.n_qsa_stage != static_cast<int32_t>(n_qsa_stage) ||
        sh.n_gdn_stage != static_cast<int32_t>(n_gdn_stage) ||
        sh.qsa_zs_mode != env().qsa_indexer_tc_zeroshadow ||
        sh.qsa_kv_mode != 2 ||
        sh.ple_rewind_active != (ple_rw ? 1 : 0) ||
        sh.gdn_deltalog_active != ((use_deltalog && n_gdn_stage > 0) ? 1 : 0) ||
        sh.gdn_floats != gdn_floats ||
        sh.gdn_conv_off != gdn_conv_off ||
        ext.indirect_slot_tbl_ple_active != ple_active ||
        ext.indirect_slot_tbl_gdn_start != gdn_start ||
        ext.indirect_slot_tbl_qsa_start != qsa_start) {
        return false;
    }

    for (int b = 0; b < sh.n_slots; ++b) {
        const strata::core::SessionState* sx = slots[static_cast<size_t>(b)];
        if (sx == nullptr || sx != ext.indirect_slot_ptrs[b]) return false;
        if (ple_active) {
            const float* exp_prev =
                (ple_rw && ext.d_ple_prev_b != nullptr && static_cast<size_t>(b) < ext.ple_prev_slots)
                    ? (ext.d_ple_prev_b + static_cast<size_t>(b) * ple_hs) : nullptr;
            if (sx->ple_hist == nullptr || sx->ple_hist != sh.ple_hist[b] || exp_prev != sh.ple_prev[b]) {
                return false;
            }
        }
        if (n_gdn_stage > 0) {
            if (sx->gdn_state == nullptr || sx->gdn_defer != nullptr || gdn_start < sx->gdn_ord0 ||
                sx->gdn_state != ext.indirect_slot_gdn_base[b] ||
                sx->gdn_ord0 != ext.indirect_slot_gdn_ord0[b] ||
                sx->gdn_alloc != ext.indirect_slot_gdn_alloc[b]) {
                return false;
            }
            const float* exp_gdn = sx->gdn_state + static_cast<size_t>(gdn_start - sx->gdn_ord0) * gdn_floats;
            if (exp_gdn != sh.gdn_state_base[b]) return false;
            // Ring pointer identity holds because cur_ep == indirect_slot_tbl_epoch proves zero
            // GdnReplayRingPool alloc/release/rebind occurred since sh.gdn_deltalog_ring[b] was resolved.
            if (use_deltalog && sh.gdn_deltalog_ring[b] == nullptr) return false;
        }
        if (n_qsa_stage > 0) {
            if (sx->qsa_states == nullptr) return false;
            for (int qi_l = 0; qi_l < sh.n_qsa_stage; ++qi_l) {
                const auto& st = sx->qsa_states[qsa_start + qi_l];
                if (st.kv_mode == 1 || st.host.present()) {
                    indirect_log_skip_streamed_kv_once_agx();
                    return false;
                }
                if (!st.kv_q4 || st.kv_hybrid || st.kv_int8) {
                    return false;
                }
                const auto& ql = sh.qsa[qi_l];
                const int32_t* exp_pt = st.idx_pooled_shared ? st.page_table : nullptr;
                const int32_t exp_tp = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                           ? static_cast<int32_t>(st.shared_kv->arena->total_pages) : 0;
                if (st.idx_tail != ql.idx_tail[b] ||
                    st.idx_dead != ql.idx_dead[b] ||
                    st.idx_pooled != ql.idx_pooled[b] ||
                    st.idx_block_pos != ql.idx_block_pos[b] ||
                    exp_pt != ql.page_table[b] ||
                    st.k_q4 != ql.k_q4[b] ||
                    st.v_q4 != ql.v_q4[b] ||
                    st.page_table != ql.kv_page_table[b] ||
                    st.storage != ql.attn_pools[b].storage ||
                    static_cast<int32_t>(st.max_cells) != ql.max_cells[b] ||
                    exp_tp != ql.total_pages[b]) {
                    return false;
                }
            }
        }
    }
    return indirect_slot_table_epoch_agx() == cur_ep;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
bool indirect_rebuild_slot_table_agx(
    VerifierExt& ext, const strata::core::ModelGeometry& g,
    const std::vector<strata::core::SessionState*>& slots,
    int64_t gdn_start, int64_t n_gdn_stage, int64_t qsa_start, int64_t n_qsa_stage,
    uint64_t gdn_floats, uint64_t gdn_conv_off, size_t ple_hs,
    bool ple_active, bool ple_rw, bool use_deltalog, void* stream) noexcept {
    const uint64_t ep_before = indirect_slot_table_epoch_agx();
    IndirectSlotTableDev tbl{};
    tbl.n_slots = static_cast<int32_t>(slots.size());
    tbl.n_qsa_stage = static_cast<int32_t>(n_qsa_stage);
    tbl.n_gdn_stage = static_cast<int32_t>(n_gdn_stage);
    tbl.qsa_zs_mode = env().qsa_indexer_tc_zeroshadow;
    tbl.qsa_kv_mode = 2;
    tbl.ple_rewind_active = ple_rw ? 1 : 0;
    tbl.gdn_deltalog_active = (use_deltalog && n_gdn_stage > 0) ? 1 : 0;
    tbl.gdn_floats = gdn_floats;
    tbl.gdn_conv_off = gdn_conv_off;

    int any_paged = 0;
    int any_unpaged = 0;
    for (int b = 0; b < tbl.n_slots; ++b) {
        const strata::core::SessionState* sx = slots[static_cast<size_t>(b)];
        if (sx == nullptr) return false;
        if (ple_active) {
            if (sx->ple_hist == nullptr) return false;
            tbl.ple_hist[b] = sx->ple_hist;
            tbl.ple_prev[b] = (ple_rw && ext.d_ple_prev_b != nullptr && static_cast<size_t>(b) < ext.ple_prev_slots)
                                  ? (ext.d_ple_prev_b + static_cast<size_t>(b) * ple_hs) : nullptr;
        }
        if (n_gdn_stage > 0) {
            if (sx->gdn_state == nullptr || sx->gdn_defer != nullptr || gdn_start < sx->gdn_ord0) return false;
            tbl.gdn_state_base[b] = sx->gdn_state + static_cast<size_t>(gdn_start - sx->gdn_ord0) * gdn_floats;
            if (use_deltalog) {
                void* rb = verifier_ensure_gdn_deltalog_ring_base_agx(
                    *sx, gdn_start, static_cast<int>(n_gdn_stage), gdn_floats,
                    static_cast<int>(g.ssm_k_heads), static_cast<int>(g.ssm_v_heads),
                    ext.device, stream);
                if (rb == nullptr) return false;
                tbl.gdn_deltalog_ring[b] = rb;
            }
        }
        if (n_qsa_stage > 0) {
            if (sx->qsa_states == nullptr) return false;
            for (int qi_l = 0; qi_l < static_cast<int>(n_qsa_stage); ++qi_l) {
                const auto& st = sx->qsa_states[qsa_start + qi_l];
                // Pure VRAM Q4_0 KV required for indirect KV append & attention.
                if (st.kv_mode == 1 || st.host.present()) {
                    indirect_log_skip_streamed_kv_once_agx();
                    return false;
                }
                if (!st.kv_q4 || st.kv_hybrid || st.kv_int8 ||
                    st.k_q4 == nullptr || st.v_q4 == nullptr || st.page_table == nullptr ||
                    st.idx_tail == nullptr || st.idx_dead == nullptr ||
                    st.idx_pooled == nullptr || st.idx_block_pos == nullptr) {
                    return false;
                }
                if (st.idx_pooled_shared) {
                    any_paged = 1;
                    if (tbl.qsa_zs_mode != 0) return false;
                } else {
                    any_unpaged = 1;
                }
                auto& ql = tbl.qsa[qi_l];
                ql.idx_tail[b]      = st.idx_tail;
                ql.idx_dead[b]      = st.idx_dead;
                ql.idx_pooled[b]    = st.idx_pooled;
                ql.idx_block_pos[b] = st.idx_block_pos;
                ql.page_table[b]    = st.idx_pooled_shared ? st.page_table : nullptr;
                ql.k_q4[b]          = st.k_q4;
                ql.v_q4[b]          = st.v_q4;
                ql.kv_page_table[b] = st.page_table;
                ql.max_cells[b]     = static_cast<int32_t>(st.max_cells);
                ql.total_pages[b]   = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                          ? static_cast<int32_t>(st.shared_kv->arena->total_pages) : 0;
                ql.attn_pools[b]    = strata::core::qsa_attn_pools(st);
            }
        }
    }
    if (any_paged && any_unpaged) return false;
    tbl.qsa_any_paged = any_paged;

    // Upload static per-stage slot pointer table ONLY when first built or a session/ring pointer changes.
    if (!ext.indirect_slot_tbl_valid ||
        std::memcmp(&ext.h_indirect_slot_tbl_shadow, &tbl, sizeof(IndirectSlotTableDev)) != 0) {
        const strata::core::OnDevice on(ext.device);
        if (cudaMemcpyAsync(ext.d_indirect_slot_tbl, &tbl, sizeof(IndirectSlotTableDev),
                            cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ext.h_indirect_slot_tbl_shadow = tbl;
        ext.indirect_slot_tbl_valid = true;
    }

    for (int b = 0; b < tbl.n_slots; ++b) {
        const strata::core::SessionState* sx = slots[static_cast<size_t>(b)];
        ext.indirect_slot_ptrs[b]      = sx;
        ext.indirect_slot_gdn_base[b]  = sx->gdn_state;
        ext.indirect_slot_gdn_ord0[b]  = sx->gdn_ord0;
        ext.indirect_slot_gdn_alloc[b] = sx->gdn_alloc;
    }
    ext.indirect_slot_tbl_stream     = stream;
    ext.indirect_slot_tbl_ple_active = ple_active;
    ext.indirect_slot_tbl_gdn_start  = gdn_start;
    ext.indirect_slot_tbl_qsa_start  = qsa_start;
    const uint64_t ep_after = indirect_slot_table_epoch_agx();
    ext.indirect_slot_tbl_epoch = (ep_before == ep_after) ? ep_before : 0ull;
    return true;
}

}  // namespace

bool verifier_indirect_prepare_launch_agx(
    ExtPtr<VerifierExt>& ext, const strata::core::ModelGeometry& g,
    int64_t lb, int64_t le, const std::vector<strata::core::SessionState*>& slots,
    const int* rows, int S, int hbase, bool keep_rows, bool ple_active,
    bool gdn_deferred_on, void* stream) noexcept {
    if (ext) ext->indirect_active_now = false;
    if (!env().indirect_knapsack || !ext || ext->cc < 80) return false;
    if (rows == nullptr || S <= 0 || S > kIndirectMaxT || slots.empty() ||
        slots.size() > static_cast<size_t>(kIndirectMaxSlots) || gdn_deferred_on) {
        return false;
    }
    // Fail closed for incompatible legacy modes (shadow-TC without Zero-Shadow, coarse INT4 S4, E12, rope_table, GDN ReplaySSM-L16 non-DeltaLog).
    if ((env().qsa_indexer_tc != 0 && env().qsa_indexer_tc_zeroshadow == 0) ||
        env().qsa_coarse_s4 > 0 || strata::kernels::e12_decode::e12_decode_enabled() ||
        strata::kernels::rope_table_opted_in()) {
        return false;
    }
    const bool use_deltalog = gdn_deltalog_split4_enabled_agx();
    if (!use_deltalog && gdn_replay_ssm_or_state16_active_agx()) {
        return false;
    }

    int64_t qsa_start = 0, gdn_start = 0;
    for (int64_t l = 0; l < lb; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++qsa_start;
        else ++gdn_start;
    }
    int64_t n_qsa_stage = 0, n_gdn_stage = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++n_qsa_stage;
        else ++n_gdn_stage;
    }
    if (n_qsa_stage > kIndirectMaxQsaStage) return false;

    const int gid = indirect_resolve_gid(*ext, hbase);
    if (gid < 0) return false;
    if (!indirect_ensure_buffers(*ext, static_cast<int>(n_qsa_stage))) return false;
    if (ple_active && ext->d_ple_gate_scale == nullptr) return false;

    // Ensure PLE rewind pre-window buffer exists if ple_history_rewind is active.
    const bool ple_rw = ple_active && ple_rewind_active_for_mode(ext, /*batch_rec=*/true, /*tree_rec=*/false);
    if (ple_rw && !verifier_ensure_ple_prev_b_agx(ext, slots.size(), stream)) return false;

    const uint64_t gdn_conv_off =
        static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
        static_cast<uint64_t>(g.ssm_state_size);
    const uint64_t gdn_floats =
        gdn_conv_off + static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);
    const size_t ple_hs = static_cast<size_t>(strata::kernels::NG_HIST) *
                          static_cast<size_t>(strata::kernels::NG_HC_DIM);

    if (!indirect_fast_check_slot_table_agx(
            *ext, slots, gdn_start, n_gdn_stage, qsa_start, n_qsa_stage,
            gdn_floats, gdn_conv_off, ple_hs, ple_active, ple_rw, use_deltalog, stream)) {
        if (!indirect_rebuild_slot_table_agx(
                *ext, g, slots, gdn_start, n_gdn_stage, qsa_start, n_qsa_stage,
                gdn_floats, gdn_conv_off, ple_hs, ple_active, ple_rw, use_deltalog, stream)) {
            return false;
        }
    }

    const int buf = static_cast<int>(ext->indirect_next_buf[gid] & 1u);
    IndirectSlotMapDesc* h_dst = ext->h_indirect_desc + (gid * kIndirectMaxBufs + buf);
    IndirectSlotMapDesc* d_dst = ext->d_indirect_desc + gid;
    const uint32_t gseq = ++ext->indirect_gen_seq;
    if (!populate_indirect_slot_map_desc(*h_dst, rows, S, ext->h_indirect_slot_tbl_shadow.n_slots, gseq)) {
        return false;
    }
    if (ext->h_indirect_slot_tbl_shadow.gdn_deltalog_active != 0) {
        for (int r = 0; r < h_dst->n_runs; ++r) {
            if (h_dst->run_ntok[r] <= 0 || h_dst->run_ntok[r] > kGdnDeltaLogM) {
                return false;
            }
        }
    }
    {
        const strata::core::OnDevice on(ext->device);
        if (cudaMemcpyAsync(d_dst, h_dst, sizeof(IndirectSlotMapDesc),
                            cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    ext->indirect_active_now = true;
    ext->indirect_active_gid = gid;
    ext->indirect_active_buf = buf;
    ext->indirect_active_S = S;
    ext->indirect_active_keep_rows = keep_rows;

    static std::atomic<bool> s_logged_indirect{false};
    if (!s_logged_indirect.exchange(true, std::memory_order_relaxed)) {
        const auto& sh = ext->h_indirect_slot_tbl_shadow;
        std::fprintf(stderr,
                     "[strata-agx] indirect_knapsack: active (dev=%d, slots=%d, gdn=%lld, qsa=%lld, deltalog=%d, zs=%d, ple_rw=%d)\n",
                     ext->device, sh.n_slots, static_cast<long long>(n_gdn_stage),
                     static_cast<long long>(n_qsa_stage), sh.gdn_deltalog_active,
                     sh.qsa_zs_mode, sh.ple_rewind_active);
    }
    return true;
}

void verifier_indirect_finish_launch_agx(ExtPtr<VerifierExt>& ext, bool succeeded) noexcept {
    if (!ext || !ext->indirect_active_now) return;
    if (succeeded) {
        const int gid = ext->indirect_active_gid;
        const int buf = ext->indirect_active_buf;
        if (gid >= 0 && gid < kIndirectMaxGroups) {
            ext->indirect_cur_buf[gid]  = static_cast<uint8_t>(buf & 1);
            ext->indirect_next_buf[gid] = static_cast<uint8_t>((buf ^ 1) & 1);
        }
    }
    ext->indirect_active_now = false;
}

bool verifier_indirect_prepare_commit_agx(
    ExtPtr<VerifierExt>& ext, const int* rows, int S, int hbase) noexcept {
    if (ext) ext->indirect_commit_active_now = false;
    if (!env().indirect_knapsack || !ext || !ext->indirect_slot_tbl_valid ||
        rows == nullptr || S <= 0 || S > kIndirectMaxT) {
        return false;
    }
    const int gid = indirect_find_gid(*ext, hbase);
    if (gid < 0) return false;
    const int buf = static_cast<int>(ext->indirect_cur_buf[gid] & 1u);
    // Verify that the committed rows match the staged descriptor in [gid][buf].
    const IndirectSlotMapDesc& d = ext->h_indirect_desc[gid * kIndirectMaxBufs + buf];
    if (d.S != S) return false;
    for (int t = 0; t < S; ++t) {
        if (static_cast<int>(d.row_slot[t]) != rows[t]) return false;
    }
    ext->indirect_commit_active_now = true;
    ext->indirect_commit_gid = gid;
    ext->indirect_commit_buf = buf;
    return true;
}

void verifier_indirect_finish_commit_agx(ExtPtr<VerifierExt>& ext) noexcept {
    if (ext) ext->indirect_commit_active_now = false;
}

bool verifier_indirect_active_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    return ext && ext->indirect_active_now;
}

void verifier_indirect_dkey_agx(
    const ExtPtr<VerifierExt>& ext, std::vector<int>& dkey, int hbase, int S, bool ar_off) noexcept {
    if (!ext) return;
    if (!ext->indirect_active_now && !ext->indirect_commit_active_now) return;
    dkey.clear();
    dkey.reserve(4);
    dkey.push_back(hbase);
    dkey.push_back(S);
    dkey.push_back(ar_off ? 1 : 0);
    dkey.push_back(0x494B4443);  // 'IKDC'
}

bool verifier_indirect_materialize_qsa_pools_agx(const ExtPtr<VerifierExt>& ext, void* stream) noexcept {
    if (!ext || !ext->indirect_active_now) return false;
    const int nq = ext->h_indirect_slot_tbl_shadow.n_qsa_stage;
    if (nq <= 0) return true;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr || ext->d_indirect_row_pools == nullptr) return false;
    const size_t base = static_cast<size_t>(ext->indirect_active_gid) *
                        static_cast<size_t>(ext->indirect_row_pools_nqsa) * static_cast<size_t>(kIndirectMaxT);
    return cuda::materialize_indirect_qsa_pools_agx(
        dd, ext->d_indirect_slot_tbl, ext->d_indirect_row_pools + base, nq, ext->indirect_active_S, stream);
}

const strata::kernels::QsaAttnPools* verifier_indirect_row_pools_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local) noexcept {
    if (!ext || !ext->indirect_active_now || ext->d_indirect_row_pools == nullptr) return nullptr;
    if (qi_local < 0 || qi_local >= ext->indirect_row_pools_nqsa) return nullptr;
    const size_t base = static_cast<size_t>(ext->indirect_active_gid) *
                        static_cast<size_t>(ext->indirect_row_pools_nqsa) * static_cast<size_t>(kIndirectMaxT);
    return ext->d_indirect_row_pools + base + static_cast<size_t>(qi_local) * static_cast<size_t>(kIndirectMaxT);
}

int verifier_indirect_qsa_kv_mode_agx(const ExtPtr<VerifierExt>& ext) noexcept {
    return ext ? ext->h_indirect_slot_tbl_shadow.qsa_kv_mode : 2;
}

bool verifier_try_indirect_ple_postops_agx(
    const ExtPtr<VerifierExt>& ext, const float* projected_key, float* hidden, const float* value,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv1d_f16, int T, float* snap_base, int tb, bool keep_rows,
    bool tree_rec, void* stream) noexcept {
    if (!ext || !ext->indirect_active_now || tree_rec || tb != 0) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    const bool rw = (ext->h_indirect_slot_tbl_shadow.ple_rewind_active != 0);
    return cuda::try_ple_postops_indirect_agx(
        dd, ext->d_indirect_slot_tbl, projected_key, hidden, value,
        norm_key, norm_query, norm_conv, conv1d_f16, T,
        keep_rows ? nullptr : snap_base, keep_rows, rw, ext->cc, stream, ext->d_ple_gate_scale);
}

bool verifier_try_indirect_gdn_prep_agx(
    const ExtPtr<VerifierExt>& ext, int gdn_local_idx, uint64_t gdn_floats, uint64_t conv_off,
    const float* qkv, const float* conv_w, float* hbuf,
    int channels, int h_k, int h_v, int n_embd, float eps,
    int tb, int te, bool keep_rows, bool run_ab,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
    void* stream) noexcept {
    if (!ext || !ext->indirect_active_now || tb != 0) return false;
    if (run_ab && !env().gdn_dec_fuse_prep) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    return cuda::try_gdn_decode_prep_fused_indirect_agx(
        dd, ext->d_indirect_slot_tbl, gdn_local_idx, gdn_floats, conv_off,
        qkv, conv_w, hbuf, channels, 2 * h_k, eps, keep_rows, run_ab,
        x, w_alpha, w_beta, dt, ssm_a, gate_out, beta_out, n_embd, h_v, te - tb, stream);
}

bool verifier_try_indirect_gdn_recurrence_agx(
    const ExtPtr<VerifierExt>& ext, int gdn_local_idx, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int n_tok, bool keep_rows, const int32_t* one_keep_dev,
    void* xq_out, void* stream) noexcept {
    if (!ext || !ext->indirect_active_now) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    if (ext->h_indirect_slot_tbl_shadow.gdn_deltalog_active != 0) {
        return cuda::try_gdn_deltalog_split4_verify_indirect_agx(
            dd, ext->d_indirect_slot_tbl, gdn_local_idx, gdn_floats,
            hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, keep_rows, xq_out, stream);
    }
    return cuda::try_gdn_groups_w64_indirect_agx(
        dd, ext->d_indirect_slot_tbl, gdn_local_idx, gdn_floats,
        hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, keep_rows, one_keep_dev, xq_out, stream);
}

bool verifier_try_indirect_qsa_idx_snap_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local, int64_t nQall, int64_t TS,
    float* tail_snap_b, void* stream) noexcept {
    if (!ext || !ext->indirect_active_now) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    return cuda::qsa_idx_snap_indirect_agx(
        dd, ext->d_indirect_slot_tbl, qi_local, nQall, TS, tail_snap_b, ext->indirect_active_S, stream);
}

bool verifier_try_indirect_qsa_idx_append_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local,
    const float* raw, const int32_t* pos, int pos_stride,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept {
    if (!ext || !ext->indirect_active_now) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    const int zs_mode = ext->h_indirect_slot_tbl_shadow.qsa_zs_mode;
    if (zs_mode > kQsaZsOff) {
        return cuda::try_qsa_zs_append_indirect_agx(
            dd, ext->d_indirect_slot_tbl, qi_local, zs_mode, ext->indirect_active_S,
            raw, pos, pos_stride, gamma, epsilon, s, scaling, stream);
    }
    return cuda::try_qsa_indexer_append_fp32_indirect_agx(
        dd, ext->d_indirect_slot_tbl, qi_local, ext->indirect_active_S,
        raw, pos, pos_stride, gamma, epsilon, s, scaling, stream);
}

bool verifier_try_indirect_qsa_idx_select_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local,
    const float* q_idx, const int32_t* steps, int nq,
    int64_t max_blocks, int64_t cap, const strata::kernels::QsaShapes& s,
    float* scores_buf, int32_t* ids, bool& need_topk_out, void* stream) noexcept {
    need_topk_out = false;
    if (!ext || !ext->indirect_active_now) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    const int zs_mode = ext->h_indirect_slot_tbl_shadow.qsa_zs_mode;
    if (zs_mode > kQsaZsOff) {
        return cuda::try_qsa_zs_select_indirect_agx(
            dd, ext->d_indirect_slot_tbl, qi_local, zs_mode,
            q_idx, steps, nq, max_blocks, cap, s, ids, stream);
    }
    if (!cuda::qsa_block_scores_indirect_tileb_agx(
            dd, ext->d_indirect_slot_tbl, qi_local, q_idx, steps, nq, max_blocks, s, scores_buf, stream)) {
        return false;
    }
    need_topk_out = true;
    return true;
}

bool verifier_try_indirect_kv_append_q4_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local, int n_tokens,
    const int32_t* steps, int step_stride,
    const float* kcur, const float* vcur, int cur_stride,
    const strata::kernels::QsaShapes& s, void* stream) noexcept {
    if (!ext || !ext->indirect_active_now) return false;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr) return false;
    return cuda::try_kv_append_q4_indirect_agx(
        dd, ext->d_indirect_slot_tbl, qi_local, n_tokens,
        steps, step_stride, kcur, vcur, cur_stride,
        static_cast<int>(s.n_head_kv), static_cast<int>(s.head_dim),
        static_cast<int>(s.page_size), stream);
}

int verifier_try_indirect_dcommit_agx(
    const ExtPtr<VerifierExt>& ext,
    const strata::core::ModelGeometry& g,
    const strata::core::WeightTable& wt,
    int64_t lb, int64_t le, int S, int hbase, int dc_rows, int max_t,
    bool has_ple, float eps,
    const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_sc,
    const float* dc_qkv, const float* dc_h, const float* dc_gate,
    const float* dc_beta, const float* dc_idx, const float* dc_hist,
    const float* tail_snap_b, int32_t* commitd, const int32_t* m_commitd,
    void* stream, std::string& err) noexcept {
    if (!ext || (!ext->indirect_active_now && !ext->indirect_commit_active_now)) return 0;
    const IndirectSlotMapDesc* dd = indirect_cur_d_desc(*ext);
    if (dd == nullptr || ext->d_indirect_slot_tbl == nullptr) return 0;

    int64_t qsa_start = 0, gdn_start = 0;
    for (int64_t l = 0; l < lb; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++qsa_start;
        else ++gdn_start;
    }
    int64_t n_qsa_stage = 0, n_gdn_stage = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (strata::core::is_qsa_layer(g, l)) ++n_qsa_stage;
        else ++n_gdn_stage;
    }
    const VerifierStageArenaPlan ap = verifier_compute_stage_arena_agx(
        g, lb, le, static_cast<uint64_t>(g.n_gdn_layers()), static_cast<uint64_t>(g.n_qsa_layers()));
    const int64_t nQ_b = static_cast<int64_t>(ap.nQ_alloc);
    const int64_t C    = g.ssm_conv_channels;
    const int64_t HV   = g.ssm_v_heads;
    const int64_t ID   = g.idx_key_dim;
    const int64_t CB   = 2 + static_cast<int64_t>(max_t);
    const int64_t HS   = static_cast<int64_t>(strata::kernels::NG_HIST) *
                         static_cast<int64_t>(strata::kernels::NG_HC_DIM);
    const auto& sh = ext->h_indirect_slot_tbl_shadow;
    const bool ple_rw = has_ple && (sh.ple_rewind_active != 0);
    const bool zs_qsa = (n_qsa_stage > 0 && sh.qsa_zs_mode > kQsaZsOff);

    IndirectCommitMegaParamAgx p{};
    p.qkv_base        = dc_qkv + static_cast<size_t>(hbase) * static_cast<size_t>(C);
    p.h_base          = dc_h   + static_cast<size_t>(hbase) * static_cast<size_t>(C);
    p.gate_base       = dc_gate + static_cast<size_t>(hbase) * static_cast<size_t>(HV);
    p.beta_base       = dc_beta + static_cast<size_t>(hbase) * static_cast<size_t>(HV);
    p.idx_raw_base    = dc_idx + static_cast<size_t>(hbase) * static_cast<size_t>(ID);
    p.ple_hist_src    = (has_ple && !ple_rw) ? dc_hist : nullptr;
    p.tail_snap_b     = tail_snap_b;
    p.commit_dst_base = commitd;
    p.commit_src_base = m_commitd;
    p.gdn_floats      = sh.gdn_floats;
    p.gdn_conv_off    = sh.gdn_conv_off;
    p.gdn_layer_rows  = dc_rows;
    p.qsa_layer_rows  = dc_rows;
    p.commit_stride   = CB;
    p.nQ_b            = nQ_b;
    p.idx_block       = s.idx_block;
    p.idx_key_dim     = ID;
    p.idx_rot_dim     = s.n_rot;
    p.page_size       = s.page_size;
    p.ple_hist_floats = HS;
    p.hbase           = hbase;
    p.max_runs        = S;
    p.eps             = eps;
    const auto rka = rope_sc.kernel_args(static_cast<int>(s.n_rot));
    p.rope_freq_base   = static_cast<float>(rope_sc.freq_base);
    p.rope_freq_scale  = rka.freq_scale;
    p.rope_corr_low    = rka.corr_low;
    p.rope_corr_high   = rka.corr_high;
    p.rope_ext_factor  = rka.ext_factor;
    p.rope_attn_factor = rka.attn_factor;
    p.conv_channels    = static_cast<int32_t>(C);
    p.h_k              = static_cast<int32_t>(g.ssm_k_heads);
    p.h_v              = static_cast<int32_t>(HV);
    p.n_gdn            = static_cast<int32_t>(n_gdn_stage);
    p.n_qsa            = zs_qsa ? 0 : static_cast<int32_t>(n_qsa_stage);
    p.has_ple          = (has_ple && !ple_rw) ? 1 : 0;
    p.mirror_commit    = 1;
    p.gdn_deltalog_mode   = (n_gdn_stage > 0 && sh.gdn_deltalog_active != 0) ? 1 : 0;
    p.gdn_deltalog_ring_m = (p.gdn_deltalog_mode == 1) ? kGdnDeltaLogM : 0;

    const float* qsa_wikn_all[kIndirectMaxQsaStage]{};
    int ql = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (!strata::core::is_qsa_layer(g, l)) continue;
        const strata::core::LayerView v(wt, l);
        const strata::core::WeightRef* wikn = v.get("indexer.k_norm.weight");
        if (wikn == nullptr || wikn->data == nullptr) {
            err = "verify_agx: missing indexer.k_norm.weight in indirect dcommit";
            return -1;
        }
        qsa_wikn_all[ql] = static_cast<const float*>(wikn->data);
        if (!zs_qsa) p.qsa_wikn[ql] = qsa_wikn_all[ql];
        ++ql;
    }

    if (!cuda::try_commit_mega_indirect_agx(p, dd, ext->d_indirect_slot_tbl, stream)) {
        err = "verify_agx: try_commit_mega_indirect_agx launch failed";
        return -1;
    }
    if (zs_qsa) {
        for (int i = 0; i < static_cast<int>(n_qsa_stage); ++i) {
            const float* raw_win = dc_idx + (static_cast<size_t>(i) * static_cast<size_t>(dc_rows) +
                                             static_cast<size_t>(hbase)) * static_cast<size_t>(ID);
            if (!cuda::try_qsa_zs_commit_indirect_agx(
                    dd, ext->d_indirect_slot_tbl, i, sh.qsa_zs_mode, S, nQ_b, CB,
                    raw_win, tail_snap_b, m_commitd, qsa_wikn_all[i], eps, s, rope_sc, stream)) {
                err = "verify_agx: try_qsa_zs_commit_indirect_agx launch failed";
                return -1;
            }
        }
    }
    if (ple_rw) {
        const int dim = static_cast<int>(strata::kernels::NG_HC_DIM);
        const float* norm_win = dc_hist + static_cast<size_t>(hbase) * static_cast<size_t>(dim);
        if (!cuda::try_ple_history_rewind_commit_indirect_agx(
                dd, ext->d_indirect_slot_tbl, norm_win, commitd, CB, S, dim, stream)) {
            err = "verify_agx: try_ple_history_rewind_commit_indirect_agx launch failed";
            return -1;
        }
    }
    return 1;
}

}  // namespace strata::agx

namespace strata::core {

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
bool Verifier::prepare_spec_ctx_landing_async(float* landing, int landing_device, int rows,
                                              cudaStream_t wait_stream, cudaEvent_t last_taps_ev) {
    if (landing == nullptr || wait_stream == nullptr || last_taps_ev == nullptr || rows <= 0 || g_ == nullptr) {
        return false;
    }
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    const Verifier* last_v = nullptr;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->le_ >= g_->n_layers) {
            last_v = v;
            break;
        }
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const bool eager_ok = v->tap_fwd_landing_ == landing && v->tap_fwd_dev_ == landing_device &&
                                  rows <= v->tap_fwd_rows_ && v->tap_ev_ != nullptr;
            if (!eager_ok) return false;
        }
    }
    if (last_v == nullptr || last_v->device_ != landing_device) return false;

    const OnDevice on_dst(landing_device);
    for (const Verifier* v = this; v != nullptr && v != last_v; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    if (cudaStreamWaitEvent(wait_stream, last_taps_ev, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!last_v->tap_layers_.empty() && last_v->tap_on_) {
        const int slot0 = strata::core::tap_plan::slot0(
            last_v->tap_req_,
            last_v->tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
            static_cast<int>(last_v->lb_), static_cast<int>(g_->n_layers));
        const int64_t nv = static_cast<int64_t>(last_v->tap_layers_.size());
        for (int r = 0; r < rows; ++r) {
            const float* src = last_v->tap_dev_ + static_cast<size_t>(r) * static_cast<size_t>(nv * N);
            float* dst = landing + (static_cast<size_t>(r) * static_cast<size_t>(nt_all) + static_cast<size_t>(slot0)) * static_cast<size_t>(N);
            if (cudaMemcpyAsync(dst, src, static_cast<size_t>(nv * N) * 4, cudaMemcpyDeviceToDevice, wait_stream) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    return true;
}
#endif

}  // namespace strata::core
