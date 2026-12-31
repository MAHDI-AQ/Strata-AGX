// src/agx/core/split_head_bm64_agx.cpp - Zero-DRAM Single-GPU & Split-Head BM=64 Top-64 Sidecar State,
// Per-Row Penalty & Post-</think> XGrammar-2 Bitmask Staging, GPU Top-64 Sampler Dispatch, and
// P2P / Non-P2P Orchestration (`STRATA_SPLIT_HEAD_BM64_TOPK64=1`, `STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1`, default 0).

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/entropy_draft_budget.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_planar_q6k.hpp"
#include "strata/agx/split_head_tp_agx.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::agx {
namespace {

constexpr int kSplitHeadMaxT = 64;   // Supports WT=8, WT=16, WT=32, WT=64 chunked in <= kTopk64MaxT (16) steps
constexpr int kMatChunkT = 8;        // Safe materialize chunk <= kVerifyMaxT on all builds (bounds peer_xq_)

static_assert(cuda::kTopk64NonfiniteBlocks == strata::kernels::kNonfiniteBlocks,
              "kTopk64NonfiniteBlocks must match kNonfiniteBlocks");
static_assert(kSplitHeadMaxT == cuda::kTopk64MaxPenRows && kSplitHeadMaxT == cuda::kTopk64MaxMaskRows,
              "Split-head max T must match Topk64PenaltyTable and Topk64GrammarMaskTable row capacities");

bool probe_split_head_p2p(int dev0, int dev1) noexcept {
    if (dev0 == dev1 || dev1 < 0) return true;
    ScopedCaptureRelaxed relax;
    return partial_p2p_try_enable(dev0, dev1, "split-head-bm64");
}

inline cuda::Topk64SampleRowParams make_gpu_sample_row_params(
    const strata::kernels::SamplerParams& sp, uint64_t counter, bool skip_row) noexcept {
    cuda::Topk64SampleRowParams rp{};
    rp.seed = sp.seed;
    rp.counter = counter;
    rp.temperature = sp.temperature;
    rp.top_p = sp.top_p;
    rp.min_p = sp.min_p;
    rp.top_k = sp.top_k;
    rp.min_keep = sp.min_keep;
    rp.gumbel = sp.gumbel ? 1u : 0u;
    rp.greedy = (sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature)) ? 1u : 0u;
    rp.skip_row = skip_row ? 1u : 0u;
    return rp;
}

inline cuda::Topk64FlashRowParams make_single_flash_row_params(
    const strata::kernels::SamplerParams& sp, uint64_t counter, bool allow_stochastic) noexcept {
    cuda::Topk64FlashRowParams fp{};
    fp.seed = sp.seed;
    fp.counter = counter;
    fp.domain_salt = kSplitHeadFlashDomainSalt;
    const bool is_greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1;
    if (is_greedy || !allow_stochastic) {
        fp.mode = 0u;
        fp.inv_temp = 0.0f;
    } else {
        fp.mode = 1u;
        fp.inv_temp = 1.0f / sp.temperature;
    }
    return fp;
}

struct SplitHeadBm64State {
    bool is_split = false;
    bool is_planar_q6k = false;
    bool planar_attempted = false;
    bool flash_enabled = false;
    bool step_use_flash = false;
    bool step_flash_selected = false;
    bool step_flash_forced_off = false;
    bool step_planar_snapshot = false;
    bool last_flash_active = false;
    const void* planar_weights = nullptr;
    int planar_n_in = 0;
    int planar_n_out = 0;
    int device = -1;
    int peer_device = -1;
    int nb0 = 0;
    int nb1 = 0;
    int cap_t = 0;
    int full_n_vocab = 0;
    int split_rows0_saved = 0;
    uint32_t vocab_words = 0;         // Logical uint32 words = ceil(V / 32) (7,760 for V=248,320)
    uint32_t vocab_stride_words = 0;  // 128B-aligned stride in uint32 words (7,776 for V=248,320)
    bool use_host_bounce = false;
    bool p2p_rechecked = false;
    void* peer_stream_saved = nullptr;

    void* cand0 = nullptr;        // on device: [cap_t, nb0, 64] int2
    void* cand1 = nullptr;        // on device (split only): [cap_t, nb1, 64] int2
    void* peer_cand = nullptr;    // on peer_device (split only): [cap_t, nb1, 64] int2
    void* saved_xq = nullptr;     // on device (split only): [cap_t, q8_row_bytes] for on-demand materialize_logits
    size_t saved_xq_cap = 0;
    bool  last_zero_dram = false; // Sticky across CUDA Graph replays; cleared ONLY when upstream non-zero-DRAM runs
    void* h_xq = nullptr;         // pinned host xq bounce (non-P2P split)
    void* h_cand1 = nullptr;      // pinned host cand1 bounce (non-P2P split)
    void* h_nf1 = nullptr;        // pinned host nf1 bounce (non-P2P split)
    float* h_ent_p1 = nullptr;    // mapped host-pinned [cap_t, 2] (p_top1, H_bits) when STRATA_ENTROPY_DRAFT_BUDGET=1
    float* m_ent_p1 = nullptr;    // device alias of h_ent_p1 (CUDA-Graph capture safe)
    size_t h_xq_cap = 0;

    // ---- Fixed-address CUDA-Graph-safe Top-64 + Penalties + GPU Sampler buffers (TOPK64=1 alone) ----
    bool topk_bufs_ready = false;
    bool gmask_bufs_ready = false;
    bool mask_pen_armed = false;
    bool graph_sample_armed = false;
    bool last_graph_sample_active = false;
    bool last_pen_active = false;
    bool last_gmask_active = false;

    cuda::Topk64PenaltyTable*     d_pen_table0 = nullptr;       // on device
    cuda::Topk64PenaltyTable*     d_pen_table1 = nullptr;       // on peer_device (aliases d_pen_table0 when !diff_peer)
    uint32_t*                     d_pen_overflow0 = nullptr;    // on device: [1] uint32_t
    int32_t*                      d_topk_ids = nullptr;         // on device: [cap_t, 64]
    float*                        d_topk_vals = nullptr;        // on device: [cap_t, 64]
    uint32_t*                     d_all_masked = nullptr;       // on device: [cap_t]
    cuda::Topk64SampleRowParams*  d_sample_params = nullptr;    // on device: [cap_t]
    cuda::Topk64FlashRowParams*   d_flash_params = nullptr;     // on device: [cap_t] (single-GPU FlashSampling)
    cuda::TpHeadFlashPacket16B*   d_pkt16 = nullptr;            // on device: [cap_t]
    cuda::TpHeadTopk64Packet576B* d_planar_pkt576 = nullptr;    // on device: [cap_t] (single-GPU planar Q6_K)
    cuda::SplitHeadPlanarQ6kScratch planar_scratch{};
    cudaEvent_t                   ev_stage_pen = nullptr;       // on device (cs0->peer penalty sync)
    cudaEvent_t                   ev_peer_stage_done = nullptr; // on peer_device (peer->cs0 stage sync)

    cuda::Topk64PenaltyTable*     h_pen_table[2] = {nullptr, nullptr};     // double-buffered pinned host
    int                           pen_buf_idx = 0;
    cuda::Topk64SampleRowParams*  h_sample_params[2] = {nullptr, nullptr}; // double-buffered pinned host
    int                           samp_buf_idx = 0;
    cuda::Topk64FlashRowParams*   h_flash_params[2] = {nullptr, nullptr};  // double-buffered pinned host
    int                           flash_buf_idx = 0;
    uint32_t*                     h_pen_overflow = nullptr;     // pinned host [1]
    uint32_t*                     h_all_masked = nullptr;       // pinned host [cap_t]

    // ---- Opt-in STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1 XGrammar-2 buffers (128B-padded stride) ----
    cuda::Topk64GrammarMaskTable* d_gmask_table0 = nullptr;     // on device
    cuda::Topk64GrammarMaskTable* d_gmask_table1 = nullptr;     // on peer_device (aliases d_gmask_table0 when !diff_peer)
    uint32_t*                     d_gmask_slab0 = nullptr;      // on device: [cap_t, vocab_stride_words]
    uint32_t*                     d_gmask_slab1 = nullptr;      // on peer_device (aliases d_gmask_slab0 when !diff_peer)

    cuda::Topk64GrammarMaskTable* h_gmask_table0[2] = {nullptr, nullptr};  // double-buffered pinned host
    cuda::Topk64GrammarMaskTable* h_gmask_table1[2] = {nullptr, nullptr};  // double-buffered pinned host
    uint32_t*                     h_gmask_slab[2] = {nullptr, nullptr};    // double-buffered pinned host (Default, NOT WriteCombined)
    int                           gmask_buf_idx = 0;

    bool has_diff_peer() const noexcept {
        return is_split && peer_device >= 0 && peer_device != device;
    }

    void destroy_gmask_bufs() noexcept {
        const bool diff_peer = has_diff_peer();
        if (device >= 0) {
            const strata::core::OnDevice on0(device);
            if (d_gmask_table0) { (void) cudaFree(d_gmask_table0); d_gmask_table0 = nullptr; }
            if (d_gmask_slab0)  { (void) cudaFree(d_gmask_slab0);  d_gmask_slab0 = nullptr; }
        }
        if (diff_peer) {
            const strata::core::OnDevice on1(peer_device);
            if (d_gmask_table1) { (void) cudaFree(d_gmask_table1); d_gmask_table1 = nullptr; }
            if (d_gmask_slab1)  { (void) cudaFree(d_gmask_slab1);  d_gmask_slab1 = nullptr; }
        } else {
            d_gmask_table1 = nullptr;
            d_gmask_slab1 = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (h_gmask_table0[i]) { (void) cudaFreeHost(h_gmask_table0[i]); h_gmask_table0[i] = nullptr; }
            if (h_gmask_table1[i]) { (void) cudaFreeHost(h_gmask_table1[i]); h_gmask_table1[i] = nullptr; }
            if (h_gmask_slab[i])   { (void) cudaFreeHost(h_gmask_slab[i]);   h_gmask_slab[i] = nullptr; }
        }
        gmask_buf_idx = 0;
        gmask_bufs_ready = false;
        last_gmask_active = false;
    }

    void destroy_topk_bufs() noexcept {
        destroy_gmask_bufs();
        const bool diff_peer = has_diff_peer();
        if (device >= 0) {
            const strata::core::OnDevice on0(device);
            if (d_pen_table0)    { (void) cudaFree(d_pen_table0);    d_pen_table0 = nullptr; }
            if (d_pen_overflow0) { (void) cudaFree(d_pen_overflow0); d_pen_overflow0 = nullptr; }
            if (d_topk_ids)      { (void) cudaFree(d_topk_ids);      d_topk_ids = nullptr; }
            if (d_topk_vals)     { (void) cudaFree(d_topk_vals);     d_topk_vals = nullptr; }
            if (d_all_masked)    { (void) cudaFree(d_all_masked);    d_all_masked = nullptr; }
            if (d_sample_params) { (void) cudaFree(d_sample_params); d_sample_params = nullptr; }
            if (d_flash_params)  { (void) cudaFree(d_flash_params);  d_flash_params = nullptr; }
            if (d_pkt16)         { (void) cudaFree(d_pkt16);         d_pkt16 = nullptr; }
            if (d_planar_pkt576) { (void) cudaFree(d_planar_pkt576); d_planar_pkt576 = nullptr; }
            if (ev_stage_pen)    { (void) cudaEventDestroy(ev_stage_pen); ev_stage_pen = nullptr; }
        }
        cuda::split_head_planar_q6k_free_scratch(planar_scratch);
        is_planar_q6k = false;
        planar_attempted = false;
        planar_weights = nullptr;
        planar_n_in = planar_n_out = 0;
        if (diff_peer) {
            const strata::core::OnDevice on1(peer_device);
            if (d_pen_table1)       { (void) cudaFree(d_pen_table1); d_pen_table1 = nullptr; }
            if (ev_peer_stage_done) { (void) cudaEventDestroy(ev_peer_stage_done); ev_peer_stage_done = nullptr; }
        } else {
            d_pen_table1 = nullptr;
            ev_peer_stage_done = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (h_pen_table[i])     { (void) cudaFreeHost(h_pen_table[i]);     h_pen_table[i] = nullptr; }
            if (h_sample_params[i]) { (void) cudaFreeHost(h_sample_params[i]); h_sample_params[i] = nullptr; }
            if (h_flash_params[i])  { (void) cudaFreeHost(h_flash_params[i]);  h_flash_params[i] = nullptr; }
        }
        pen_buf_idx = 0;
        samp_buf_idx = 0;
        flash_buf_idx = 0;
        flash_enabled = false;
        step_use_flash = false;
        step_flash_selected = false;
        step_flash_forced_off = false;
        step_planar_snapshot = false;
        last_flash_active = false;
        if (h_pen_overflow) { (void) cudaFreeHost(h_pen_overflow); h_pen_overflow = nullptr; }
        if (h_all_masked)   { (void) cudaFreeHost(h_all_masked);   h_all_masked = nullptr; }
        topk_bufs_ready = false;
        mask_pen_armed = false;
        graph_sample_armed = false;
        last_graph_sample_active = false;
        last_pen_active = false;
    }

    void destroy() noexcept {
        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            cand0 = cand1 = peer_cand = saved_xq = nullptr;
            h_xq = h_cand1 = h_nf1 = nullptr;
            if (h_ent_p1) {
                entropy_draft_bind_head_top64_agx(nullptr, 0);
                h_ent_p1 = nullptr;
                m_ent_p1 = nullptr;
            }
            saved_xq_cap = 0;
            last_zero_dram = false;
            use_host_bounce = false;
            p2p_rechecked = false;
            peer_stream_saved = nullptr;
            h_xq_cap = 0;
            nb0 = nb1 = cap_t = full_n_vocab = split_rows0_saved = 0;
            vocab_words = 0u;
            vocab_stride_words = 0u;
            is_split = false;
            device = peer_device = -1;
            return;
        }
        destroy_topk_bufs();
        if (device >= 0) {
            const strata::core::OnDevice on0(device);
            if (cand0)    { (void) cudaFree(cand0);    cand0 = nullptr; }
            if (cand1)    { (void) cudaFree(cand1);    cand1 = nullptr; }
            if (saved_xq) { (void) cudaFree(saved_xq); saved_xq = nullptr; }
        }
        if (is_split && peer_device >= 0) {
            const strata::core::OnDevice on1(peer_device);
            if (peer_cand) { (void) cudaFree(peer_cand); peer_cand = nullptr; }
        }
        if (h_xq)    { (void) cudaFreeHost(h_xq);    h_xq = nullptr; }
        if (h_cand1) { (void) cudaFreeHost(h_cand1); h_cand1 = nullptr; }
        if (h_nf1)   { (void) cudaFreeHost(h_nf1);   h_nf1 = nullptr; }
        if (h_ent_p1) {
            entropy_draft_bind_head_top64_agx(nullptr, 0);
            (void) cudaFreeHost(h_ent_p1);
            h_ent_p1 = nullptr;
            m_ent_p1 = nullptr;
        }
        saved_xq_cap = 0;
        last_zero_dram = false;
        use_host_bounce = false;
        p2p_rechecked = false;
        peer_stream_saved = nullptr;
        h_xq_cap = 0;
        nb0 = nb1 = cap_t = full_n_vocab = split_rows0_saved = 0;
        vocab_words = 0u;
        vocab_stride_words = 0u;
        is_split = false;
        device = peer_device = -1;
    }

    ~SplitHeadBm64State() { destroy(); }

    bool ensure_gmask_bufs(bool capturing) noexcept {
        if (!env().split_head_bm64_grammar_mask) return true;
        if (gmask_bufs_ready) return true;
        if (capturing || device < 0 || cap_t < 1 || vocab_stride_words == 0u) return false;

        const bool diff_peer = has_diff_peer();
        const size_t slab_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(vocab_stride_words) * sizeof(uint32_t);
        bool ok = true;
        {
            const strata::core::OnDevice on0(device);
            ok = ok && cudaMalloc(&d_gmask_table0, sizeof(cuda::Topk64GrammarMaskTable)) == cudaSuccess;
            ok = ok && cudaMalloc(&d_gmask_slab0, slab_bytes) == cudaSuccess;
            if (ok) ok = ok && cudaMemset(d_gmask_table0, 0, sizeof(cuda::Topk64GrammarMaskTable)) == cudaSuccess;
        }
        if (ok) {
            if (diff_peer) {
                const strata::core::OnDevice on1(peer_device);
                ok = ok && cudaMalloc(&d_gmask_table1, sizeof(cuda::Topk64GrammarMaskTable)) == cudaSuccess;
                ok = ok && cudaMalloc(&d_gmask_slab1, slab_bytes) == cudaSuccess;
                if (ok) ok = ok && cudaMemset(d_gmask_table1, 0, sizeof(cuda::Topk64GrammarMaskTable)) == cudaSuccess;
            } else {
                d_gmask_table1 = d_gmask_table0;
                d_gmask_slab1 = d_gmask_slab0;
            }
        }
        if (ok) {
            // Use cudaHostAllocDefault / Portable (NOT WriteCombined: CPU bitmask fill reads/clears bits).
            for (int i = 0; i < 2; ++i) {
                ok = ok && cudaHostAlloc(&h_gmask_table0[i], sizeof(cuda::Topk64GrammarMaskTable), cudaHostAllocPortable) == cudaSuccess;
                ok = ok && cudaHostAlloc(&h_gmask_table1[i], sizeof(cuda::Topk64GrammarMaskTable), cudaHostAllocPortable) == cudaSuccess;
                ok = ok && cudaHostAlloc(&h_gmask_slab[i], slab_bytes, cudaHostAllocPortable) == cudaSuccess;
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            destroy_gmask_bufs();
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            std::memset(h_gmask_table0[i], 0, sizeof(cuda::Topk64GrammarMaskTable));
            std::memset(h_gmask_table1[i], 0, sizeof(cuda::Topk64GrammarMaskTable));
        }
        gmask_buf_idx = 0;
        gmask_bufs_ready = true;
        last_gmask_active = false;
        return true;
    }

    bool ensure_topk_bufs(bool capturing) noexcept {
        if (topk_bufs_ready) {
            return ensure_gmask_bufs(capturing);
        }
        if (capturing || device < 0 || cap_t < 1) return false;

        const bool diff_peer = has_diff_peer();
        const size_t topk_id_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(int32_t);
        const size_t topk_val_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(float);
        const size_t allm_bytes = static_cast<size_t>(cap_t) * sizeof(uint32_t);
        const size_t samp_bytes = static_cast<size_t>(cap_t) * sizeof(cuda::Topk64SampleRowParams);
        const bool want_flash = !is_split && (env().split_head_planar_q6k || env().split_head_flash_sampling ||
                                              env().split_head_flash_spec_verify);

        bool ok = true;
        {
            const strata::core::OnDevice on0(device);
            ok = ok && cudaMalloc(&d_pen_table0, sizeof(cuda::Topk64PenaltyTable)) == cudaSuccess;
            ok = ok && cudaMalloc(&d_pen_overflow0, sizeof(uint32_t)) == cudaSuccess;
            ok = ok && cudaMalloc(&d_topk_ids, topk_id_bytes) == cudaSuccess;
            ok = ok && cudaMalloc(&d_topk_vals, topk_val_bytes) == cudaSuccess;
            ok = ok && cudaMalloc(&d_all_masked, allm_bytes) == cudaSuccess;
            ok = ok && cudaMalloc(&d_sample_params, samp_bytes) == cudaSuccess;
            if (want_flash) {
                ok = ok && cudaMalloc(&d_flash_params, static_cast<size_t>(cap_t) * sizeof(cuda::Topk64FlashRowParams)) == cudaSuccess;
                ok = ok && cudaMalloc(&d_pkt16, static_cast<size_t>(cap_t) * sizeof(cuda::TpHeadFlashPacket16B)) == cudaSuccess;
                if (ok) ok = ok && cudaMemset(d_flash_params, 0, static_cast<size_t>(cap_t) * sizeof(cuda::Topk64FlashRowParams)) == cudaSuccess;
            }
            ok = ok && cudaEventCreateWithFlags(&ev_stage_pen, cudaEventDisableTiming) == cudaSuccess;
            if (ok) {
                ok = ok && cudaMemset(d_pen_table0, 0, sizeof(cuda::Topk64PenaltyTable)) == cudaSuccess;
                ok = ok && cudaMemset(d_pen_overflow0, 0, sizeof(uint32_t)) == cudaSuccess;
                ok = ok && cudaMemset(d_all_masked, 0, allm_bytes) == cudaSuccess;
            }
        }
        if (ok) {
            if (diff_peer) {
                const strata::core::OnDevice on1(peer_device);
                ok = ok && cudaMalloc(&d_pen_table1, sizeof(cuda::Topk64PenaltyTable)) == cudaSuccess;
                ok = ok && cudaEventCreateWithFlags(&ev_peer_stage_done, cudaEventDisableTiming) == cudaSuccess;
                if (ok) ok = ok && cudaMemset(d_pen_table1, 0, sizeof(cuda::Topk64PenaltyTable)) == cudaSuccess;
            } else {
                d_pen_table1 = d_pen_table0;
                ev_peer_stage_done = nullptr;
            }
        }
        if (ok) {
            for (int i = 0; i < 2; ++i) {
                ok = ok && cudaHostAlloc(&h_pen_table[i], sizeof(cuda::Topk64PenaltyTable), cudaHostAllocPortable) == cudaSuccess;
                ok = ok && cudaHostAlloc(&h_sample_params[i], samp_bytes, cudaHostAllocPortable) == cudaSuccess;
                if (want_flash) {
                    ok = ok && cudaHostAlloc(&h_flash_params[i], static_cast<size_t>(cap_t) * sizeof(cuda::Topk64FlashRowParams), cudaHostAllocPortable) == cudaSuccess;
                }
            }
            ok = ok && cudaHostAlloc(&h_pen_overflow, sizeof(uint32_t), cudaHostAllocPortable) == cudaSuccess;
            ok = ok && cudaHostAlloc(&h_all_masked, allm_bytes, cudaHostAllocPortable) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            destroy_topk_bufs();
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            std::memset(h_pen_table[i], 0, sizeof(cuda::Topk64PenaltyTable));
            std::fill_n(h_sample_params[i], cap_t, bm64_make_skip_sample_row_params());
            if (want_flash) std::fill_n(h_flash_params[i], cap_t, cuda::Topk64FlashRowParams{});
        }
        {
            const strata::core::OnDevice on0(device);
            (void) cudaMemcpy(d_sample_params, h_sample_params[0], samp_bytes, cudaMemcpyHostToDevice);
        }
        pen_buf_idx = 0;
        samp_buf_idx = 0;
        flash_buf_idx = 0;
        flash_enabled = want_flash;
        step_use_flash = false;
        step_flash_selected = false;
        step_flash_forced_off = false;
        step_planar_snapshot = false;
        last_flash_active = false;
        graph_sample_armed = false;
        last_graph_sample_active = false;
        *h_pen_overflow = 0u;
        std::memset(h_all_masked, 0, allm_bytes);
        topk_bufs_ready = true;
        last_pen_active = false;
        return ensure_gmask_bufs(capturing);
    }

    bool ensure_single(int dev0, int ggml_type, int n_in, int n_out, int want_t, bool capturing) noexcept {
        const int need_nb0 = (n_out + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;
        if (need_nb0 < 1 || need_nb0 > cuda::kTopk64MaxBlocks) return false;
        if (want_t < 1 || want_t > kSplitHeadMaxT) return false;
        const int need_t = std::max(want_t, cuda::kTopk64MaxT);
        const uint32_t need_vwords = bm64_bitmask_words_for_vocab(n_out);
        const uint32_t need_stride = bm64_bitmask_stride_words(n_out);
        const bool want_ent = env().entropy_draft_budget;

        const bool have_bufs = (!is_split && device == dev0 && cand0 != nullptr &&
                                nb0 >= need_nb0 && cap_t >= need_t &&
                                (!want_ent || (h_ent_p1 != nullptr && m_ent_p1 != nullptr)) &&
                                vocab_words >= need_vwords && vocab_stride_words >= need_stride &&
                                topk_bufs_ready);
        if (have_bufs) {
            const strata::core::OnDevice on0(dev0);
            if (!cuda::split_head_bm64_topk64_ready(ggml_type, n_in, n_out, cuda::kTopk64MaxT)) {
                if (capturing || !cuda::split_head_bm64_topk64_prepare(ggml_type, n_in, n_out, cuda::kTopk64MaxT)) {
                    return false;
                }
            }
            if (!ensure_gmask_bufs(capturing)) return false;
            return true;
        }
        if (capturing) return false;

        destroy();
        is_split = false;
        device = dev0;
        peer_device = -1;
        nb0 = need_nb0;
        nb1 = 0;
        cap_t = need_t;
        full_n_vocab = n_out;
        split_rows0_saved = n_out;
        vocab_words = need_vwords;
        vocab_stride_words = need_stride;
        use_host_bounce = false;
        p2p_rechecked = true;

        const size_t c0_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(nb0) *
                                static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(int2);
        bool ok = true;
        {
            const strata::core::OnDevice on0(dev0);
            ok = ok && cuda::split_head_bm64_topk64_prepare(ggml_type, n_in, n_out, cuda::kTopk64MaxT);
            ok = ok && cudaMalloc(&cand0, c0_bytes) == cudaSuccess;
        }
        if (ok && want_ent) {
            const strata::core::OnDevice on0(dev0);
            void* hp = nullptr;
            void* dp = nullptr;
            ok = cudaHostAlloc(&hp, static_cast<size_t>(cap_t) * 2u * sizeof(float),
                               cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess;
            if (ok) {
                h_ent_p1 = static_cast<float*>(hp);
                m_ent_p1 = static_cast<float*>(dp);
                entropy_draft_bind_head_top64_agx(h_ent_p1, cap_t);
            } else if (hp != nullptr) {
                (void) cudaFreeHost(hp);
            }
        }
        if (ok) {
            ok = ensure_topk_bufs(/*capturing=*/false);
        }
        if (!ok) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        std::fprintf(stderr, "[strata-agx] split_head_bm64: active (mode=single, dev=%d, vocab=%d, max_t=%d, gmask=%d)\n",
                     device, full_n_vocab, cap_t, env().split_head_bm64_grammar_mask ? 1 : 0);
        return true;
    }

    bool ensure_split(int dev0, int dev1, int ggml_type, int n_in, int split_rows0, int split_rows1,
                      int want_t, void* peer_stream, bool capturing, bool is_prepare) noexcept {
        const int need_nb0 = (split_rows0 + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;
        const int need_nb1 = (split_rows1 + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;
        if (need_nb0 < 1 || need_nb1 < 1 || (need_nb0 + need_nb1) > cuda::kTopk64MaxBlocks) return false;
        if (want_t < 1 || want_t > kSplitHeadMaxT) return false;
        const int need_t = std::max(want_t, cuda::kTopk64MaxT);
        const int need_vocab = split_rows0 + split_rows1;
        const uint32_t need_vwords = bm64_bitmask_words_for_vocab(need_vocab);
        const uint32_t need_stride = bm64_bitmask_stride_words(need_vocab);
        const size_t need_xq = static_cast<size_t>(strata::kernels::native_q8_1_bytes(n_in, need_t));
        const bool alloc_host_bounce = (dev0 != dev1);
        if (peer_stream != nullptr) peer_stream_saved = peer_stream;

        const bool want_ent = env().entropy_draft_budget;
        const bool have_bufs = (is_split && device == dev0 && peer_device == dev1 &&
                                cand0 != nullptr && cand1 != nullptr && peer_cand != nullptr &&
                                saved_xq != nullptr && saved_xq_cap >= need_xq &&
                                nb0 >= need_nb0 && nb1 >= need_nb1 && cap_t >= need_t &&
                                (!want_ent || (h_ent_p1 != nullptr && m_ent_p1 != nullptr)) &&
                                vocab_words >= need_vwords && vocab_stride_words >= need_stride &&
                                topk_bufs_ready &&
                                (!alloc_host_bounce || (h_xq != nullptr && h_xq_cap >= need_xq &&
                                                        h_cand1 != nullptr && h_nf1 != nullptr)));
        if (have_bufs) {
            const strata::core::OnDevice on0(dev0);
            if (!cuda::split_head_bm64_topk64_ready(ggml_type, n_in, split_rows0, cuda::kTopk64MaxT)) {
                if (capturing || !cuda::split_head_bm64_topk64_prepare(ggml_type, n_in, split_rows0, cuda::kTopk64MaxT)) {
                    return false;
                }
            }
            const strata::core::OnDevice on1(dev1);
            if (!cuda::split_head_bm64_topk64_ready(ggml_type, n_in, split_rows1, cuda::kTopk64MaxT)) {
                if (capturing || !cuda::split_head_bm64_topk64_prepare(ggml_type, n_in, split_rows1, cuda::kTopk64MaxT)) {
                    return false;
                }
            }
            if (!is_prepare && !p2p_rechecked) {
                use_host_bounce = !probe_split_head_p2p(dev0, dev1);
                p2p_rechecked = true;
            }
            if (use_host_bounce && (h_xq == nullptr || h_xq_cap < need_xq || h_cand1 == nullptr || h_nf1 == nullptr)) {
                return false;
            }
            if (!ensure_gmask_bufs(capturing)) return false;
            split_rows0_saved = split_rows0;
            return true;
        }
        if (capturing) return false;

        destroy();
        is_split = true;
        device = dev0;
        peer_device = dev1;
        nb0 = need_nb0;
        nb1 = need_nb1;
        cap_t = need_t;
        full_n_vocab = need_vocab;
        split_rows0_saved = split_rows0;
        vocab_words = need_vwords;
        vocab_stride_words = need_stride;
        peer_stream_saved = peer_stream;

        use_host_bounce = !probe_split_head_p2p(dev0, dev1);
        p2p_rechecked = !is_prepare || !env().p2p_hop_mask_set || (dev0 == dev1);

        const size_t c0_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(nb0) *
                                static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(int2);
        const size_t c1_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(nb1) *
                                static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(int2);
        const size_t nf_bytes = static_cast<size_t>(cap_t) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks) *
                                sizeof(uint32_t);

        bool ok = true;
        {
            const strata::core::OnDevice on0(dev0);
            ok = ok && cudaMalloc(&cand0, c0_bytes) == cudaSuccess;
            ok = ok && cudaMalloc(&cand1, c1_bytes) == cudaSuccess;
            ok = ok && cudaMalloc(&saved_xq, need_xq) == cudaSuccess;
            if (ok) saved_xq_cap = need_xq;
            ok = ok && cuda::split_head_bm64_topk64_prepare(ggml_type, n_in, split_rows0, cuda::kTopk64MaxT);
        }
        if (ok) {
            const strata::core::OnDevice on1(dev1);
            ok = ok && cudaMalloc(&peer_cand, c1_bytes) == cudaSuccess;
            ok = ok && cuda::split_head_bm64_topk64_prepare(ggml_type, n_in, split_rows1, cuda::kTopk64MaxT);
        }
        if (ok && alloc_host_bounce) {
            ok = ok && cudaHostAlloc(&h_xq, need_xq, cudaHostAllocPortable) == cudaSuccess;
            ok = ok && cudaHostAlloc(&h_cand1, c1_bytes, cudaHostAllocPortable) == cudaSuccess;
            ok = ok && cudaHostAlloc(&h_nf1, nf_bytes, cudaHostAllocPortable) == cudaSuccess;
            if (ok) h_xq_cap = need_xq;
        }
        if (ok && want_ent) {
            const strata::core::OnDevice on0(dev0);
            void* hp = nullptr;
            void* dp = nullptr;
            ok = cudaHostAlloc(&hp, static_cast<size_t>(cap_t) * 2u * sizeof(float),
                               cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess;
            if (ok) {
                h_ent_p1 = static_cast<float*>(hp);
                m_ent_p1 = static_cast<float*>(dp);
                entropy_draft_bind_head_top64_agx(h_ent_p1, cap_t);
            } else if (hp != nullptr) {
                (void) cudaFreeHost(hp);
            }
        }
        if (ok) {
            ok = ensure_topk_bufs(/*capturing=*/false);
        }
        if (!ok) {
            (void) cudaGetLastError();
            destroy();
            return false;
        }
        std::fprintf(stderr, "[strata-agx] split_head_bm64: active (mode=split, dev=%d, peer=%d, vocab=%d, max_t=%d, gmask=%d)\n",
                     device, peer_device, full_n_vocab, cap_t, env().split_head_bm64_grammar_mask ? 1 : 0);
        return true;
    }
};

std::mutex g_head_mu;
std::unordered_map<const void*, std::unique_ptr<SplitHeadBm64State>> g_head_states;
std::unordered_map<const void*, std::string> g_raw_readers;

std::string find_raw_reader_locked(const void* head_key) {
    auto it = g_raw_readers.find(head_key);
    return (it != g_raw_readers.end()) ? it->second : std::string{};
}

SplitHeadBm64State* get_or_create_head_state(const void* head_key) {
    std::lock_guard<std::mutex> lk(g_head_mu);
    auto& ptr = g_head_states[head_key];
    if (!ptr) ptr = std::make_unique<SplitHeadBm64State>();
    return ptr.get();
}

SplitHeadBm64State* find_head_state(const void* head_key) noexcept {
    if (head_key == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_head_mu);
    auto it = g_head_states.find(head_key);
    return (it != g_head_states.end()) ? it->second.get() : nullptr;
}

void clear_head_zero_dram(const void* head_key) noexcept {
    if (head_key == nullptr) return;
    std::lock_guard<std::mutex> lk(g_head_mu);
    auto it = g_head_states.find(head_key);
    if (it != g_head_states.end() && it->second) {
        it->second->last_zero_dram = false;
        it->second->mask_pen_armed = false;
    }
}

bool clear_remote_header16(int peer_device, int device, void* d_ptr1, void* peer_stream) noexcept {
    if (peer_device < 0 || peer_device == device || d_ptr1 == nullptr || peer_stream == nullptr) return true;
    const strata::core::OnDevice on1(peer_device);
    if (cudaMemsetAsync(d_ptr1, 0, 16, static_cast<cudaStream_t>(peer_stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool sync_peer_stage_to_cs0(SplitHeadBm64State* st, cudaStream_t cs0, cudaStream_t ps) noexcept {
    if (st == nullptr || !st->has_diff_peer() || ps == nullptr) return true;
    if (st->ev_peer_stage_done == nullptr) return false;
    {
        const strata::core::OnDevice on1(st->peer_device);
        if (cudaEventRecord(st->ev_peer_stage_done, ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    {
        const strata::core::OnDevice on0(st->device);
        if (cudaStreamWaitEvent(cs0, st->ev_peer_stage_done, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool sync_stream_if_not_ready(int dev, cudaStream_t cs) noexcept {
    if (cs == nullptr || dev < 0) return true;
    const strata::core::OnDevice on(dev);
    const cudaError_t q = cudaStreamQuery(cs);
    if (q == cudaSuccess) return true;
    if (q == cudaErrorNotReady) {
        if (cudaStreamSynchronize(cs) == cudaSuccess) return true;
    }
    (void) cudaGetLastError();
    return false;
}

bool stage_graph_sample_rows_async(SplitHeadBm64State* st, int T,
                                   const cuda::Topk64SampleRowParams* rows,
                                   bool any_active, cudaStream_t cs0) noexcept {
    if (st == nullptr || st->d_sample_params == nullptr || cs0 == nullptr || T < 1 || T > st->cap_t) {
        return false;
    }
    const int sidx = st->samp_buf_idx;
    st->samp_buf_idx ^= 1;
    auto* const pinned = st->h_sample_params[sidx];
    for (int t = 0; t < T; ++t) pinned[t] = rows[t];
    for (int t = T; t < st->cap_t; ++t) pinned[t] = bm64_make_skip_sample_row_params();
    const size_t bytes = static_cast<size_t>(st->cap_t) * sizeof(cuda::Topk64SampleRowParams);
    const strata::core::OnDevice on0(st->device);
    if (cudaMemcpyAsync(st->d_sample_params, pinned, bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        st->graph_sample_armed = false;
        return false;
    }
    st->graph_sample_armed = true;
    st->last_graph_sample_active = any_active;
    return true;
}

bool clear_graph_sample_params(SplitHeadBm64State* st, cudaStream_t cs0) noexcept {
    if (st == nullptr) return true;
    st->graph_sample_armed = false;
    if (!st->last_graph_sample_active || st->d_sample_params == nullptr || cs0 == nullptr) return true;
    const int sidx = st->samp_buf_idx;
    st->samp_buf_idx ^= 1;
    auto* const pinned = st->h_sample_params[sidx];
    std::fill_n(pinned, st->cap_t, bm64_make_skip_sample_row_params());
    const size_t bytes = static_cast<size_t>(st->cap_t) * sizeof(cuda::Topk64SampleRowParams);
    const strata::core::OnDevice on0(st->device);
    (void) cudaMemcpyAsync(st->d_sample_params, pinned, bytes, cudaMemcpyHostToDevice, cs0);
    st->last_graph_sample_active = false;
    return true;
}

bool clear_staged_tables(SplitHeadBm64State* st, cudaStream_t cs0, cudaStream_t ps) noexcept {
    if (st == nullptr) return false;
    const bool diff_peer = st->has_diff_peer();
    bool peer_cleared = false;
    (void) clear_graph_sample_params(st, cs0);
    if (st->last_pen_active) {
        const strata::core::OnDevice on0(st->device);
        if (cudaMemsetAsync(st->d_pen_table0, 0, 16, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (diff_peer) {
            if (!clear_remote_header16(st->peer_device, st->device, st->d_pen_table1, st->peer_stream_saved)) {
                return false;
            }
            peer_cleared = true;
        }
        st->last_pen_active = false;
    }
    if (st->last_gmask_active && st->gmask_bufs_ready) {
        const strata::core::OnDevice on0(st->device);
        if (cudaMemsetAsync(st->d_gmask_table0, 0, 16, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (diff_peer) {
            if (!clear_remote_header16(st->peer_device, st->device, st->d_gmask_table1, st->peer_stream_saved)) {
                return false;
            }
            peer_cleared = true;
        }
        st->last_gmask_active = false;
    }
    if (peer_cleared) {
        (void) sync_peer_stage_to_cs0(st, cs0, ps);
    }
    return true;
}

// Stage active-only rows of XGrammar-2 bitmasks into 128B-padded double-buffered pinned host slabs
// and upload asynchronously to dev0 (and peer_dev half-vocab slice when split).
bool stage_gmask_rows_active_only(SplitHeadBm64State* st, int n_rows, int n_vocab,
                                  const uint32_t* const* row_srcs, uint32_t copy_words,
                                  cudaStream_t cs0, cudaStream_t ps, bool& peer_touched) noexcept {
    if (st == nullptr || !st->gmask_bufs_ready || copy_words == 0u) return false;
    const bool diff_peer = st->has_diff_peer();
    const int bidx = st->gmask_buf_idx;
    st->gmask_buf_idx ^= 1;

    auto* const h_gt0 = st->h_gmask_table0[bidx];
    auto* const h_gt1 = st->h_gmask_table1[bidx];
    auto* const h_slab = st->h_gmask_slab[bidx];
    const size_t stride_w = static_cast<size_t>(st->vocab_stride_words);
    const size_t copy_bytes = static_cast<size_t>(copy_words) * sizeof(uint32_t);
    const size_t pitch_bytes = stride_w * sizeof(uint32_t);

    std::memset(h_gt0, 0, sizeof(cuda::Topk64GrammarMaskTable));
    std::memset(h_gt1, 0, sizeof(cuda::Topk64GrammarMaskTable));
    h_gt0->mask_words = copy_words;
    h_gt1->mask_words = copy_words;

    int active_count = 0;
    for (int r = 0; r < n_rows; ++r) {
        const uint32_t* src_row = (row_srcs != nullptr) ? row_srcs[r] : nullptr;
        if (src_row == nullptr) continue;
        uint32_t* h_dst = h_slab + static_cast<size_t>(r) * stride_w;
        std::memcpy(h_dst, src_row, copy_bytes);
        pack_bm64_grammar_row_mask(
            *h_gt0, r, Bm64GrammarPhase::kPostThinkMask,
            st->d_gmask_slab0 + static_cast<size_t>(r) * stride_w, copy_words);
        if (diff_peer) {
            pack_bm64_grammar_row_mask(
                *h_gt1, r, Bm64GrammarPhase::kPostThinkMask,
                st->d_gmask_slab1 + static_cast<size_t>(r) * stride_w, copy_words);
        }
        ++active_count;
    }

    if (active_count == 0) {
        if (st->last_gmask_active) {
            if (cudaMemsetAsync(st->d_gmask_table0, 0, 16, cs0) != cudaSuccess ||
                !clear_remote_header16(st->peer_device, st->device, st->d_gmask_table1, st->peer_stream_saved)) {
                (void) cudaGetLastError();
                return false;
            }
            if (diff_peer) peer_touched = true;
            st->last_gmask_active = false;
        }
        return true;
    }

    // Active-row-only contiguous run upload: skips unconstrained (<think>) rows completely.
    const bool can_half_split = diff_peer && st->split_rows0_saved > 0 && st->split_rows0_saved < n_vocab;
    const uint32_t w0_end = can_half_split
                                ? std::min(copy_words, static_cast<uint32_t>((st->split_rows0_saved + 31) >> 5))
                                : copy_words;
    const uint32_t w1_start = can_half_split
                                  ? std::min(copy_words, static_cast<uint32_t>(st->split_rows0_saved >> 5))
                                  : 0u;
    const uint32_t w1_cnt = (copy_words > w1_start) ? (copy_words - w1_start) : 0u;
    const size_t w0_bytes = static_cast<size_t>(w0_end) * sizeof(uint32_t);
    const size_t w1_bytes = static_cast<size_t>(w1_cnt) * sizeof(uint32_t);

    auto copy_active_runs = [&](uint32_t* d_slab, const uint32_t* h_base, uint32_t word_off,
                                size_t width_bytes, cudaStream_t stream) -> bool {
        if (width_bytes == 0u) return true;
        int r = 0;
        while (r < n_rows) {
            if (row_srcs[r] == nullptr) { ++r; continue; }
            const int r0 = r;
            while (r < n_rows && row_srcs[r] != nullptr) ++r;
            const int run_len = r - r0;
            uint32_t* dst = d_slab + static_cast<size_t>(r0) * stride_w + word_off;
            const uint32_t* src = h_base + static_cast<size_t>(r0) * stride_w + word_off;
            cudaError_t ce = (run_len == 1)
                                 ? cudaMemcpyAsync(dst, src, width_bytes, cudaMemcpyHostToDevice, stream)
                                 : cudaMemcpy2DAsync(dst, pitch_bytes, src, pitch_bytes, width_bytes,
                                                     static_cast<size_t>(run_len), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        return true;
    };

    if (!copy_active_runs(st->d_gmask_slab0, h_slab, 0u, w0_bytes, cs0) ||
        cudaMemcpyAsync(st->d_gmask_table0, h_gt0, sizeof(cuda::Topk64GrammarMaskTable),
                        cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (diff_peer) {
        const strata::core::OnDevice on1(st->peer_device);
        if (!copy_active_runs(st->d_gmask_slab1, h_slab, w1_start, w1_bytes, ps) ||
            cudaMemcpyAsync(st->d_gmask_table1, h_gt1, sizeof(cuda::Topk64GrammarMaskTable),
                            cudaMemcpyHostToDevice, ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        peer_touched = true;
    }
    st->last_gmask_active = true;
    return true;
}

bool launch_gpu_sample_rows(SplitHeadBm64State* st, int T, int n_vocab,
                            const cuda::Topk64SampleRowParams* h_rows,
                            int32_t* m_out, cudaStream_t cs0) noexcept {
    if (st == nullptr || m_out == nullptr || cs0 == nullptr || T < 1 || T > st->cap_t) return false;
    const int sidx = st->samp_buf_idx;
    st->samp_buf_idx ^= 1;
    auto* const pinned = st->h_sample_params[sidx];
    const size_t bytes = static_cast<size_t>(T) * sizeof(cuda::Topk64SampleRowParams);
    std::memcpy(pinned, h_rows, bytes);

    const strata::core::OnDevice on0(st->device);
    if (cudaMemcpyAsync(st->d_sample_params, pinned, bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess ||
        !cuda::split_head_topk64_sample_gpu(st->d_topk_ids, st->d_topk_vals, st->d_all_masked,
                                            T, cuda::kTopk64MaxK, n_vocab, st->d_sample_params,
                                            m_out, cs0, /*fallback_token=*/0) ||
        cudaStreamSynchronize(cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

int native_head_bm64_hstep_agx(int upstream_step, int T, int max_verify_t, int fused_gr_wide_t,
                               bool is_split, int max_split_t) noexcept {
    if (!env().split_head_bm64_topk64 && !env().split_head_tp4) return upstream_step;
    int cap = std::min(cuda::kTopk64MaxT, std::min(fused_gr_wide_t, max_verify_t));
    if (is_split && max_split_t > 0) cap = std::min(cap, max_split_t);
    if (cap < upstream_step) return upstream_step;
    (void) T;
    return cap;
}

bool native_head_prepare_single_bm64_agx(const void* head_key, int device, int ggml_type,
                                         const void* weights, int n_in, int n_out) noexcept {
    if (!env().split_head_bm64_topk64 || head_key == nullptr || weights == nullptr ||
        device < 0 || n_in <= 0 || n_out <= 0) {
        return false;
    }
    SplitHeadBm64State* st = get_or_create_head_state(head_key);
    const bool ok = st->ensure_single(device, ggml_type, n_in, n_out, kSplitHeadMaxT, /*capturing=*/false);
    st->last_zero_dram = false;
    return ok;
}

bool native_head_try_single_bm64_agx(const void* head_key, int device, int ggml_type,
                                     const void* weights, int n_in, int n_out, int max_t,
                                     const void* xq, int h0, int HT,
                                     int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) noexcept {
    if (!env().split_head_bm64_topk64) {
        clear_head_zero_dram(head_key);
        return false;
    }
    if (head_key == nullptr || weights == nullptr || xq == nullptr || m_out_row == nullptr || stream0 == nullptr ||
        device < 0 || n_in <= 0 || n_out <= 0 || h0 < 0 || HT < 1 || (h0 + HT) > kSplitHeadMaxT) {
        clear_head_zero_dram(head_key);
        return false;
    }
    const int want_cap = std::min(kSplitHeadMaxT, std::max(max_t, h0 + HT));
    auto cs0 = static_cast<cudaStream_t>(stream0);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs0, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);

    SplitHeadBm64State* st = get_or_create_head_state(head_key);
    if (h0 > 0 && !st->last_zero_dram) {
        st->last_zero_dram = false;
        return false;
    }
    if (!st->ensure_single(device, ggml_type, n_in, n_out, want_cap, capturing)) {
        st->last_zero_dram = false;
        return false;
    }

    // 4-Law Fail-Closed Single-GPU Planar Q6_K lazy repack (strictly post-bind, 0 raw readers).
    // Works cleanly both eagerly and during first CUDA Graph capture via ScopedCaptureRelaxed + temp stream.
    if (env().split_head_planar_q6k && !st->planar_attempted) {
        st->planar_attempted = true;
        std::string raw_who;
        {
            std::lock_guard<std::mutex> lk(g_head_mu);
            raw_who = find_raw_reader_locked(head_key);
        }
        if (!raw_who.empty()) {
            std::fprintf(stderr, "strata-agx: split_head_planar_q6k: declined (raw reader: %s); keeping AoS\n",
                         raw_who.c_str());
        } else if (planar_q6k_geometry_supported(ggml_type, n_in, n_out) &&
                   (n_out % kPlanarQ6kTileRows) == 0 &&
                   want_cap <= cuda::kTopk64MaxT &&
                   !strata::kernels::native_q6_k_packed_enabled()) {
            ScopedCaptureRelaxed relax;
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, weights) == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
                const strata::core::OnDevice on0(device);
                cudaStream_t tmp_s = nullptr;
                bool scr_ok = cudaStreamCreateWithFlags(&tmp_s, cudaStreamNonBlocking) == cudaSuccess &&
                              cuda::split_head_planar_q6k_alloc_scratch(st->planar_scratch, device, n_in, n_out, st->cap_t) &&
                              cudaMalloc(&st->d_planar_pkt576, static_cast<size_t>(st->cap_t) * sizeof(cuda::TpHeadTopk64Packet576B)) == cudaSuccess &&
                              cuda::split_head_planar_q6k_repack_inplace(const_cast<void*>(weights), n_in, n_out,
                                                                         st->planar_scratch.d_has_nonfinite_w, tmp_s) &&
                              cudaStreamSynchronize(tmp_s) == cudaSuccess;
                if (tmp_s != nullptr) { (void) cudaStreamDestroy(tmp_s); }
                if (scr_ok) {
                    st->is_planar_q6k = true;
                    st->planar_weights = weights;
                    st->planar_n_in = n_in;
                    st->planar_n_out = n_out;
                    std::fprintf(stderr, "strata-agx: split_head_planar_q6k: active (mode=single, dev=%d, vocab=%d, max_t=%d)\n",
                                 device, n_out, st->cap_t);
                } else {
                    (void) cudaGetLastError();
                    cuda::split_head_planar_q6k_free_scratch(st->planar_scratch);
                    if (st->d_planar_pkt576) { (void) cudaFree(st->d_planar_pkt576); st->d_planar_pkt576 = nullptr; }
                    std::fprintf(stderr, "strata-agx: split_head_planar_q6k: declined (repack alloc failed); keeping AoS\n");
                }
            } else {
                (void) cudaGetLastError();
                std::fprintf(stderr, "strata-agx: split_head_planar_q6k: declined (non-device weights); keeping AoS\n");
            }
        }
    }

    const bool planar_ready = st->is_planar_q6k && (st->planar_weights == weights);

    const int nb0 = st->nb0;
    constexpr int kStride = cuda::kTopk64MaxK;
    const size_t q8_row_bytes = static_cast<size_t>(strata::kernels::native_q8_1_bytes(n_in, 1));
    const cuda::Topk64PenaltyTable* pen0 = st->topk_bufs_ready ? st->d_pen_table0 : nullptr;
    const cuda::Topk64GrammarMaskTable* gm0 = (env().split_head_bm64_grammar_mask && st->gmask_bufs_ready)
                                                  ? st->d_gmask_table0
                                                  : nullptr;
    float* const ent_base = (env().entropy_draft_budget && st->m_ent_p1 != nullptr) ? st->m_ent_p1 : nullptr;
    const bool use_flash = st->step_use_flash && st->flash_enabled && st->d_pkt16 != nullptr &&
                           st->d_flash_params != nullptr &&
                           (planar_ready || (h0 + HT) <= kSplitHeadFlashAosMaxT);

    bool ok = true;
    for (int c0 = 0; c0 < HT && ok; c0 += cuda::kTopk64MaxT) {
        const int c_step = std::min(cuda::kTopk64MaxT, HT - c0);
        const int row_off = h0 + c0;
        const uint8_t* xq_c = static_cast<const uint8_t*>(xq) + static_cast<size_t>(c0) * q8_row_bytes;
        int32_t* const out_c = m_out_row + c0;
        uint32_t* const nf_c = (m_nf_row != nullptr)
                                   ? (m_nf_row + static_cast<size_t>(c0) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks))
                                   : nullptr;
        int32_t* const d_ids = st->d_topk_ids + static_cast<size_t>(row_off) * static_cast<size_t>(kStride);
        float* const d_vals = st->d_topk_vals + static_cast<size_t>(row_off) * static_cast<size_t>(kStride);
        uint32_t* const d_allm = st->d_all_masked + static_cast<size_t>(row_off);
        float* const ent_c = (ent_base != nullptr) ? (ent_base + static_cast<size_t>(row_off) * 2u) : nullptr;

        if (use_flash) {
            auto* pkt_c = st->d_pkt16 + row_off;
            if (planar_ready) {
                ok = cuda::split_head_planar_q6k_screen_flash16(
                    weights, xq_c, st->planar_scratch, pkt_c, n_in, n_out, /*vocab_offset=*/0,
                    c_step, cs0, n_out, st->d_flash_params, row_off, pen0, gm0);
            } else {
                ok = cuda::split_head_bm64_flash_sample_mmvq(
                    ggml_type, weights, xq_c, pkt_c, n_in, n_out, /*vocab_offset=*/0,
                    c_step, cs0, n_out, st->d_flash_params, row_off, pen0, gm0);
            }
            ok = ok && cuda::split_head_tp_merge_flash16_0ulp(
                           pkt_c, nullptr, nullptr, nullptr, /*n_shards=*/1, c_step, n_out,
                           out_c, nf_c, d_allm, cs0, /*fallback_token=*/0);
        } else if (planar_ready && st->d_planar_pkt576 != nullptr) {
            auto* pkt_c = st->d_planar_pkt576 + row_off;
            ok = cuda::split_head_planar_q6k_screen_topk64(
                     weights, xq_c, st->planar_scratch, pkt_c, n_in, n_out, /*vocab_offset=*/0,
                     c_step, cs0, n_out, pen0, row_off, gm0) &&
                 cuda::split_head_tp_merge_topk64_4way_0ulp(
                     pkt_c, nullptr, nullptr, nullptr, /*n_shards=*/1, c_step, kStride, n_out,
                     d_ids, d_vals, out_c, nf_c, cs0, ent_c, d_allm);
        } else {
            auto* const cand_c = static_cast<int2*>(st->cand0) +
                                 static_cast<size_t>(row_off) * static_cast<size_t>(nb0) * static_cast<size_t>(kStride);
            ok = cuda::split_head_bm64_topk64_mmvq(ggml_type, weights, xq_c, cand_c, nf_c,
                                                   n_in, n_out, /*vocab_offset=*/0, c_step, kStride, cs0, n_out,
                                                   pen0, row_off, gm0) &&
                 cuda::split_head_topk64_merge_final(cand_c, nb0, /*cand1=*/nullptr, /*nb1=*/0,
                                                     c_step, kStride, n_out, d_ids, d_vals, out_c,
                                                     cs0, ent_c, d_allm);
        }
        if (ok && bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), use_flash,
                                                st->topk_bufs_ready && st->d_sample_params != nullptr)) {
            ok = cuda::split_head_topk64_sample_gpu(d_ids, d_vals, d_allm, c_step, kStride, n_out,
                                                    st->d_sample_params + row_off, out_c, cs0, /*fallback_token=*/0);
        }
        if (ok) {
            const size_t am_bytes = static_cast<size_t>(c_step) * sizeof(uint32_t);
            if (cudaMemcpyAsync(st->h_all_masked + static_cast<size_t>(row_off),
                                d_allm, am_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
        }
    }
    st->last_zero_dram = ok;
    return ok;
}

void native_head_register_raw_reader_agx(const void* head_key, const char* reader_name) noexcept {
    if (head_key == nullptr) return;
    std::lock_guard<std::mutex> lk(g_head_mu);
    g_raw_readers[head_key] = (reader_name != nullptr && reader_name[0] != '\0') ? reader_name : "unknown";
}

bool native_head_has_raw_reader_agx(const void* head_key) noexcept {
    if (head_key == nullptr) return false;
    std::lock_guard<std::mutex> lk(g_head_mu);
    return g_raw_readers.find(head_key) != g_raw_readers.end();
}

bool native_head_try_single_planar_materialize_agx(const void* head_key, const float* head_mixed, void* xq,
                                                   float* head_logits, int T, int n_in, int n_out,
                                                   int max_t, void* stream0, bool sync) noexcept {
    if (head_key == nullptr || head_mixed == nullptr || xq == nullptr || head_logits == nullptr ||
        stream0 == nullptr || T < 1 || n_in <= 0 || n_out <= 0) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->is_planar_q6k || st->planar_weights == nullptr) return false;
    const strata::core::OnDevice on0(st->device);
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const int step = std::max(1, std::min(max_t, strata::kernels::kVerifyMaxT));
    for (int h0 = 0; h0 < T; h0 += step) {
        const int HT = std::min(T - h0, step);
        strata::kernels::native_quantize_q8_1(head_mixed + static_cast<size_t>(h0) * static_cast<size_t>(n_in),
                                              xq, n_in, HT, cs0);
        if (!cuda::split_head_planar_q6k_materialize_logits(
                st->planar_weights, xq, head_logits + static_cast<size_t>(h0) * static_cast<size_t>(n_out),
                n_in, n_out, HT, cs0)) {
            return false;
        }
    }
    if (sync) (void) cudaStreamSynchronize(cs0);
    return true;
}

int native_head_single_planar_try_run_agx(const void* head_key, const float* mixed, void* scratch,
                                          float* logits, void* stream, std::string& err) noexcept {
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->is_planar_q6k || st->planar_weights == nullptr) return 0;
    if (mixed == nullptr || scratch == nullptr || logits == nullptr || stream == nullptr) {
        err = "native head single planar run: invalid arguments";
        return -1;
    }
    const strata::core::OnDevice on0(st->device);
    auto cs0 = static_cast<cudaStream_t>(stream);
    strata::kernels::native_quantize_q8_1(mixed, scratch, st->planar_n_in, 1, cs0);
    if (!cuda::split_head_planar_q6k_materialize_logits(st->planar_weights, scratch, logits,
                                                        st->planar_n_in, st->planar_n_out, 1, cs0)) {
        err = "native head single planar run: planar logits kernel failed";
        return -1;
    }
    return 1;
}

int native_head_single_planar_try_gather_rows_agx(const void* head_key, const int32_t* vocab_host, int64_t n_rows,
                                                  int dst_dev, uint8_t* dst, std::string& err) noexcept {
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->is_planar_q6k || st->planar_weights == nullptr) return 0;
    if (vocab_host == nullptr || n_rows <= 0 || dst == nullptr || dst_dev < 0) {
        err = "native head single planar gather_rows: invalid arguments";
        return -1;
    }
    const size_t rb = planar_q6k_row_bytes(st->planar_n_in);
    for (int64_t i = 0; i < n_rows; ++i) {
        if (vocab_host[i] < 0 || vocab_host[i] >= st->planar_n_out) {
            err = "native head single planar gather_rows: vocabulary id out of range";
            return -1;
        }
    }
    const size_t bytes = static_cast<size_t>(n_rows) * rb;
    int32_t* dv = nullptr;
    uint8_t* tmp = nullptr;
    std::vector<uint8_t> h_tmp(bytes);
    bool ok = false;
    {
        const strata::core::OnDevice on0(st->device);
        if (cudaMalloc(reinterpret_cast<void**>(&dv), static_cast<size_t>(n_rows) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&tmp), bytes) == cudaSuccess) {
            ok = cudaMemcpy(dv, vocab_host, static_cast<size_t>(n_rows) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cuda::split_head_planar_q6k_gather_rows(st->planar_weights, st->planar_n_in, st->planar_n_out,
                                                         dv, n_rows, tmp, nullptr) &&
                 cudaStreamSynchronize(nullptr) == cudaSuccess &&
                 cudaMemcpy(h_tmp.data(), tmp, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        if (dv)  (void) cudaFree(dv);
        if (tmp) (void) cudaFree(tmp);
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "native head single planar gather_rows: device gather failed";
        return -1;
    }
    const strata::core::OnDevice on_dst(dst_dev);
    if (cudaMemcpy(dst, h_tmp.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head single planar gather_rows: destination upload failed";
        return -1;
    }
    return 1;
}

bool split_head_flash_spec_verify_bypass_agx(const void* head_key, const strata::kernels::SamplerParams& sp,
                                             bool measure, bool is_tree) noexcept {
    if (!env().split_head_flash_spec_verify || measure || is_tree || head_key == nullptr) return false;
    if (native_head_tp_is_active_agx(head_key)) {
        if (!native_head_tp_flash_active_agx(head_key)) return false;
    } else {
        if (!env().split_head_bm64_topk64) return false;
        SplitHeadBm64State* st = find_head_state(head_key);
        if (st == nullptr || !st->flash_enabled || st->d_pkt16 == nullptr || st->has_diff_peer()) {
            return false;
        }
    }
    return split_head_flash_sampling_eligible(sp, env().split_head_flash_sampling);
}

bool native_head_bm64_flash_step_active_agx(const void* head_key) noexcept {
    if (!env().split_head_bm64_topk64 || head_key == nullptr || native_head_tp_is_active_agx(head_key)) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    return st != nullptr && st->step_use_flash && st->flash_enabled &&
           st->d_pkt16 != nullptr && st->d_flash_params != nullptr && !st->has_diff_peer();
}

bool native_head_bm64_flash_capable_agx(const void* head_key) noexcept {
    if (!env().split_head_bm64_topk64 || head_key == nullptr || native_head_tp_is_active_agx(head_key)) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    return st != nullptr && st->flash_enabled && st->d_pkt16 != nullptr &&
           st->d_flash_params != nullptr && !st->has_diff_peer();
}

bool native_head_bm64_flash_t_allowed_agx(const void* head_key, int T) noexcept {
    if (!native_head_bm64_flash_capable_agx(head_key) || T < 1) return false;
    SplitHeadBm64State* st = find_head_state(head_key);
    return st != nullptr && (st->is_planar_q6k || T <= kSplitHeadFlashAosMaxT);
}

void native_head_set_bm64_flash_step_agx(const void* head_key, bool on) noexcept {
    if (head_key == nullptr || native_head_tp_is_active_agx(head_key)) return;
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr) return;
    const bool cap = st->flash_enabled && st->d_pkt16 != nullptr &&
                     st->d_flash_params != nullptr && !st->has_diff_peer();
    st->step_use_flash = on && cap;
    st->step_flash_selected = false;
    st->step_flash_forced_off = false;
    st->step_planar_snapshot = st->is_planar_q6k;
}

void native_head_force_bm64_topk64_step_agx(const void* head_key) noexcept {
    if (head_key == nullptr || native_head_tp_is_active_agx(head_key)) return;
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr) return;
    st->step_use_flash = false;
    st->step_flash_selected = true;
    st->step_flash_forced_off = true;
    st->step_planar_snapshot = st->is_planar_q6k;
}

bool native_head_select_bm64_solo_flash_agx(const void* head_key, int T,
                                            const uint32_t* host_tmask, int64_t tmask_words, int tmask_rows,
                                            const strata::kernels::SamplerParams& sp,
                                            bool need_spec_proposal, int64_t pos0, bool head_sampling) noexcept {
    if (!env().split_head_bm64_topk64 || head_key == nullptr || native_head_tp_is_active_agx(head_key)) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->topk_bufs_ready || T < 1 || T > st->cap_t) return false;
    const bool flash_alloc = st->flash_enabled && st->d_flash_params != nullptr &&
                             st->d_pkt16 != nullptr && !st->has_diff_peer();
    const bool gmask_requested = (host_tmask != nullptr && tmask_words > 0 && tmask_rows > 0);
    const bool gmask_unavailable = gmask_requested && (!env().split_head_bm64_grammar_mask || !st->gmask_bufs_ready);
    const bool want_flash = select_bm64_solo_flash_mode(
        flash_alloc, st->is_planar_q6k, T, sp, env().split_head_flash_sampling,
        head_sampling, gmask_requested, tmask_rows, gmask_unavailable, need_spec_proposal, pos0);
    st->step_use_flash = want_flash;
    st->step_flash_selected = true;
    st->step_flash_forced_off = false;
    st->step_planar_snapshot = st->is_planar_q6k;
    return want_flash;
}

bool native_head_select_bm64_batch_flash_agx(const void* head_key, const int* rows, int S,
                                             const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                             const int64_t* pos_b) noexcept {
    if (!env().split_head_bm64_topk64 || head_key == nullptr || native_head_tp_is_active_agx(head_key)) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->topk_bufs_ready || rows == nullptr || S < 1 || S > st->cap_t || slot_sp.empty()) {
        if (st != nullptr) {
            st->step_use_flash = false;
            st->step_flash_selected = false;
            st->step_flash_forced_off = false;
        }
        return false;
    }
    const bool flash_alloc = st->flash_enabled && st->d_flash_params != nullptr &&
                             st->d_pkt16 != nullptr && !st->has_diff_peer();
    const bool want_flash = select_bm64_batch_flash_mode(
        flash_alloc, st->is_planar_q6k, rows, S, slot_sp.data(),
        static_cast<int>(slot_sp.size()), pos_b, env().split_head_flash_sampling, false);
    st->step_use_flash = want_flash;
    st->step_flash_selected = true;
    st->step_flash_forced_off = false;
    st->step_planar_snapshot = st->is_planar_q6k;
    return want_flash;
}

void native_head_on_unload_agx(const void* head_key) noexcept {
    if (head_key == nullptr) return;
    native_head_tp_on_unload_agx(head_key);
    std::unique_ptr<SplitHeadBm64State> victim;
    {
        std::lock_guard<std::mutex> lk(g_head_mu);
        g_raw_readers.erase(head_key);
        auto it = g_head_states.find(head_key);
        if (it != g_head_states.end()) {
            victim = std::move(it->second);
            g_head_states.erase(it);
        }
    }
    if (victim) victim->destroy();
}

bool native_head_stage_bm64_mask_agx(const void* head_key, int T, int n_vocab,
                                     const uint32_t* host_tmask, int64_t tmask_words, int tmask_rows,
                                     const int32_t* d_hist, int hist_len,
                                     const strata::kernels::SamplerParams& sp,
                                     bool need_spec_proposal, void* stream0,
                                     int64_t pos0, bool head_sampling) noexcept {
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_stage_mask_agx(head_key, T, n_vocab, host_tmask, tmask_words, tmask_rows,
                                             d_hist, hist_len, sp, need_spec_proposal, stream0, pos0, head_sampling);
    }
    (void) pos0;
    (void) head_sampling;
    if (!env().split_head_bm64_topk64) return false;
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->topk_bufs_ready || stream0 == nullptr || T < 1 || T > st->cap_t || n_vocab <= 0) {
        return false;
    }

    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(st->peer_stream_saved);
    const bool diff_peer = st->has_diff_peer();
    if (diff_peer && ps == nullptr) {
        st->mask_pen_armed = false;
        return false;
    }

    const bool gmask_requested = (host_tmask != nullptr && tmask_words > 0 && tmask_rows > 0);
    const bool gmask_unavailable = gmask_requested && (!env().split_head_bm64_grammar_mask || !st->gmask_bufs_ready);
    const bool flash_alloc = st->flash_enabled && st->d_flash_params != nullptr &&
                             st->d_pkt16 != nullptr && !diff_peer;
    const bool planar_snap = st->step_flash_selected ? st->step_planar_snapshot : st->is_planar_q6k;
    const bool want_flash = st->step_flash_forced_off
        ? false
        : select_bm64_solo_flash_mode(
              flash_alloc, planar_snap, T, sp, env().split_head_flash_sampling,
              head_sampling, gmask_requested, tmask_rows, gmask_unavailable, need_spec_proposal, pos0);
    const bool flash_mismatch = st->step_flash_selected && (want_flash != st->step_use_flash);
    if (!st->step_flash_selected) {
        st->step_use_flash = want_flash;
    }
    st->step_flash_selected = false;
    st->step_flash_forced_off = false;
    const bool use_flash = st->step_use_flash;
    const int n_samp = head_sampling ? T : (gmask_requested ? std::min(tmask_rows, T) : 0);
    const bool is_greedy_sp = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1;
    const bool bad_stochastic_pos = use_flash && (n_samp > 0) && !is_greedy_sp && (pos0 < 0);
    const bool eligible = (n_samp == 0)
                              ? true
                              : (use_flash ? split_head_flash_sampling_eligible(sp, env().split_head_flash_sampling)
                                           : bm64_sampling_top64_exact_eligible(sp));

    // Fail-closed to full logits on spec proposal, logit_bias, ineligible sampling, negative stochastic pos, or disabled grammar mask.
    if (need_spec_proposal || gmask_unavailable || flash_mismatch || !eligible || bad_stochastic_pos) {
        st->mask_pen_armed = false;
        (void) clear_staged_tables(st, cs0, ps);
        if (st->last_flash_active && st->d_flash_params != nullptr) {
            const strata::core::OnDevice on0(st->device);
            if (cudaMemsetAsync(st->d_flash_params, 0, static_cast<size_t>(st->cap_t) * sizeof(cuda::Topk64FlashRowParams), cs0) != cudaSuccess) {
                (void) cudaGetLastError();
            } else {
                st->last_flash_active = false;
            }
        }
        return false;
    }

    const strata::core::OnDevice on0(st->device);
    bool peer_touched = false;

    if (use_flash) {
        const int fidx = st->flash_buf_idx;
        st->flash_buf_idx ^= 1;
        auto* const hf = st->h_flash_params[fidx];
        const uint64_t base_ctr = (pos0 >= 0) ? static_cast<uint64_t>(pos0) : sp.counter;
        for (int t = 0; t < T; ++t) {
            hf[t] = make_single_flash_row_params(sp, base_ctr + static_cast<uint64_t>(t), t < n_samp);
        }
        if (cudaMemcpyAsync(st->d_flash_params, hf, static_cast<size_t>(T) * sizeof(cuda::Topk64FlashRowParams),
                            cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        st->last_flash_active = true;
    } else if (st->last_flash_active && st->d_flash_params != nullptr) {
        if (cudaMemsetAsync(st->d_flash_params, 0, static_cast<size_t>(st->cap_t) * sizeof(cuda::Topk64FlashRowParams), cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        st->last_flash_active = false;
    }

    // 1. Stage per-row penalties strictly for [0..n_samp) rows (preserving exact no-op fast path).
    const bool pen_on = (n_samp > 0) && (d_hist != nullptr && hist_len > 0) &&
                        !bm64_penalty_is_noop(sp.penalty_last_n, sp.penalty_repeat, sp.penalty_freq, sp.penalty_present);
    *st->h_pen_overflow = 0u;
    if (pen_on) {
        if (!cuda::split_head_bm64_pack_penalties_device(
                d_hist, hist_len, n_samp, sp.penalty_last_n, sp.penalty_repeat, sp.penalty_freq, sp.penalty_present,
                n_vocab, st->d_pen_table0, st->d_pen_overflow0, cs0) ||
            cudaMemcpyAsync(st->h_pen_overflow, st->d_pen_overflow0, sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        if (diff_peer) {
            const size_t copy_bytes = offsetof(cuda::Topk64PenaltyTable, rows) +
                                      static_cast<size_t>(n_samp) * sizeof(cuda::Topk64PenaltyRow);
            if (st->use_host_bounce) {
                auto* const h_pen_slot = st->h_pen_table[st->pen_buf_idx];
                st->pen_buf_idx ^= 1;
                if (cudaMemcpyAsync(h_pen_slot, st->d_pen_table0, copy_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess ||
                    cudaEventRecord(st->ev_stage_pen, cs0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->mask_pen_armed = false;
                    return false;
                }
                const strata::core::OnDevice on1(st->peer_device);
                if (cudaStreamWaitEvent(ps, st->ev_stage_pen, 0) != cudaSuccess ||
                    cudaMemcpyAsync(st->d_pen_table1, h_pen_slot, copy_bytes, cudaMemcpyHostToDevice, ps) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->mask_pen_armed = false;
                    return false;
                }
            } else {
                if (cudaEventRecord(st->ev_stage_pen, cs0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->mask_pen_armed = false;
                    return false;
                }
                const strata::core::OnDevice on1(st->peer_device);
                if (cudaStreamWaitEvent(ps, st->ev_stage_pen, 0) != cudaSuccess ||
                    cudaMemcpyAsync(st->d_pen_table1, st->d_pen_table0, copy_bytes, cudaMemcpyDefault, ps) != cudaSuccess) {
                    (void) cudaGetLastError();
                    st->mask_pen_armed = false;
                    return false;
                }
            }
            peer_touched = true;
        }
        st->last_pen_active = true;
    } else if (st->last_pen_active) {
        if (cudaMemsetAsync(st->d_pen_table0, 0, 16, cs0) != cudaSuccess ||
            !clear_remote_header16(st->peer_device, st->device, st->d_pen_table1, st->peer_stream_saved)) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        if (diff_peer) peer_touched = true;
        st->last_pen_active = false;
    }

    // 2. Stage strictly post-</think> XGrammar-2 bitmasks when GRAMMAR_MASK=1 (NULL when <think> / unconstrained).
    if (gmask_requested) {
        const int active_rows = std::min(tmask_rows, T);
        const uint32_t copy_words = static_cast<uint32_t>(std::min<int64_t>(tmask_words, st->vocab_words));
        const uint32_t* row_ptrs[kSplitHeadMaxT] = {};
        for (int r = 0; r < active_rows; ++r) {
            row_ptrs[r] = host_tmask + static_cast<int64_t>(r) * tmask_words;
        }
        if (!stage_gmask_rows_active_only(st, active_rows, n_vocab, row_ptrs, copy_words, cs0, ps, peer_touched)) {
            if (peer_touched) (void) sync_peer_stage_to_cs0(st, cs0, ps);
            st->mask_pen_armed = false;
            return false;
        }
    } else if (st->last_gmask_active && st->gmask_bufs_ready) {
        if (cudaMemsetAsync(st->d_gmask_table0, 0, 16, cs0) != cudaSuccess ||
            !clear_remote_header16(st->peer_device, st->device, st->d_gmask_table1, st->peer_stream_saved)) {
            (void) cudaGetLastError();
            if (peer_touched) (void) sync_peer_stage_to_cs0(st, cs0, ps);
            st->mask_pen_armed = false;
            return false;
        }
        if (diff_peer) peer_touched = true;
        st->last_gmask_active = false;
    }

    if (peer_touched && !sync_peer_stage_to_cs0(st, cs0, ps)) {
        st->mask_pen_armed = false;
        (void) clear_graph_sample_params(st, cs0);
        return false;
    }
    if (bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), use_flash,
                                      st->topk_bufs_ready && st->d_sample_params != nullptr)) {
        const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
        const bool want_row_samp = sampled && (n_samp > 0);
        cuda::Topk64SampleRowParams row_p[kSplitHeadMaxT]{};
        const uint64_t base_ctr = (pos0 >= 0) ? static_cast<uint64_t>(pos0) : sp.counter;
        for (int t = 0; t < T; ++t) {
            const bool skip = !want_row_samp || (t >= n_samp);
            row_p[t] = make_gpu_sample_row_params(sp, base_ctr + static_cast<uint64_t>(t), skip);
        }
        if (!stage_graph_sample_rows_async(st, T, row_p, want_row_samp, cs0)) {
            st->mask_pen_armed = false;
            return false;
        }
    } else {
        (void) clear_graph_sample_params(st, cs0);
    }
    st->mask_pen_armed = true;
    return true;
}

bool native_head_try_finish_bm64_mask_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                          bool tmask_on, int tmask_rows,
                                          const strata::kernels::SamplerParams& sp,
                                          bool head_sampling, bool need_spec_proposal,
                                          int32_t* h_out, std::string& err, bool& fatal_err,
                                          int32_t* m_out, void* stream0) noexcept {
    fatal_err = false;
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_try_finish_mask_agx(head_key, T, n_vocab, pos0, tmask_on, tmask_rows, sp,
                                                  head_sampling, need_spec_proposal, h_out, err, fatal_err,
                                                  m_out, stream0);
    }
    if (!env().split_head_bm64_topk64) return false;
    if (need_spec_proposal || h_out == nullptr || T < 1 || n_vocab <= 0) return false;
    if (tmask_on && !env().split_head_bm64_grammar_mask) return false;

    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->last_zero_dram || !st->topk_bufs_ready || !st->mask_pen_armed || T > st->cap_t) {
        return false;
    }
    if (tmask_on && !st->gmask_bufs_ready) return false;
    if (stream0 != nullptr && !sync_stream_if_not_ready(st->device, static_cast<cudaStream_t>(stream0))) {
        return false;
    }
    // Fail-closed fallback to full-vocab logits whenever sparse penalty table overflowed (>128 unique tokens).
    if (st->h_pen_overflow != nullptr && *st->h_pen_overflow != 0u) {
        return false;
    }

    // 1. All-masked edge-case check (deterministic error without NaN/garbage, matching upstream token_mask contract).
    if (tmask_on) {
        const int lim = std::min(tmask_rows > 0 ? tmask_rows : 1, T);
        for (int t = 0; t < lim; ++t) {
            if (st->h_all_masked[t] != 0u) {
                err = "verify: the token mask allows no token (row " + std::to_string(t) + ")";
                fatal_err = true;
                return true;
            }
        }
    }

    if (st->step_use_flash && st->d_pkt16 != nullptr) {
        if (!head_sampling && !tmask_on) return true;
        return split_head_flash_sampling_eligible(sp, env().split_head_flash_sampling);
    }
    if (!bm64_sampling_top64_exact_eligible(sp)) return false;

    // Zero-Sync In-Graph BM64 Sampler: tokens were already sampled directly inside the Stage-3 CUDA Graph.
    if (st->graph_sample_armed && bm64_graph_sample_enabled_agx()) {
        return true;
    }

    // 2. Sampled rows: run exact GPU `sampled_tail_warp` on the already-penalized, already-grammar-masked
    //    Top-64 list directly on GPU (0 DRAM logit materialization, 0 host glibc drift).
    //    Greedy rows already have their exact argmax written to `h_out[t]` by `merge_final`.
    const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
    if (sampled && (head_sampling || tmask_on)) {
        const int n_samp = head_sampling ? T : std::min(tmask_rows > 0 ? tmask_rows : 1, T);
        if (m_out != nullptr && stream0 != nullptr) {
            cuda::Topk64SampleRowParams row_p[kSplitHeadMaxT]{};
            for (int t = 0; t < n_samp; ++t) {
                row_p[t] = make_gpu_sample_row_params(sp, static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t),
                                                      /*skip_row=*/false);
            }
            if (!launch_gpu_sample_rows(st, n_samp, n_vocab, row_p, m_out, static_cast<cudaStream_t>(stream0))) {
                return false;
            }
        } else {
            // Host fallback only if caller did not provide (m_out, stream0).
            std::vector<int32_t> tmp_ids(static_cast<size_t>(n_samp) * cuda::kTopk64MaxK);
            std::vector<float> tmp_vals(static_cast<size_t>(n_samp) * cuda::kTopk64MaxK);
            const strata::core::OnDevice on0(st->device);
            if (cudaMemcpy(tmp_ids.data(), st->d_topk_ids, tmp_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(tmp_vals.data(), st->d_topk_vals, tmp_vals.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            for (int t = 0; t < n_samp; ++t) {
                const auto sr = bm64_sample_from_topk64_host(
                    tmp_ids.data() + static_cast<size_t>(t) * cuda::kTopk64MaxK,
                    tmp_vals.data() + static_cast<size_t>(t) * cuda::kTopk64MaxK,
                    cuda::kTopk64MaxK, n_vocab, n_vocab, sp,
                    static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t),
                    st->h_all_masked[t] != 0u, /*fallback_token=*/0);
                h_out[t] = sr.token;
            }
        }
    }
    return true;
}

bool native_head_try_finish_bm64_pl_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                        const strata::kernels::SamplerParams& sp,
                                        int32_t* m_out, void* stream0) noexcept {
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_try_finish_pl_agx(head_key, T, n_vocab, pos0, sp, m_out, stream0);
    }
    if (!env().split_head_bm64_topk64 || m_out == nullptr || stream0 == nullptr || T < 1 || n_vocab <= 0) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->last_zero_dram || !st->topk_bufs_ready || !st->mask_pen_armed || T > st->cap_t) {
        return false;
    }
    if (!sync_stream_if_not_ready(st->device, static_cast<cudaStream_t>(stream0))) {
        return false;
    }
    if (st->h_pen_overflow != nullptr && *st->h_pen_overflow != 0u) return false;
    if (st->step_use_flash && st->d_pkt16 != nullptr) {
        return split_head_flash_sampling_eligible(sp, env().split_head_flash_sampling);
    }
    if (!bm64_sampling_top64_exact_eligible(sp)) return false;
    if (st->graph_sample_armed && bm64_graph_sample_enabled_agx()) return true;

    const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
    if (!sampled) return true;   // Greedy/penalized argmax is already in m_out from merge_final.

    cuda::Topk64SampleRowParams row_p[kSplitHeadMaxT]{};
    for (int t = 0; t < T; ++t) {
        row_p[t] = make_gpu_sample_row_params(sp, static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t),
                                              /*skip_row=*/false);
    }
    return launch_gpu_sample_rows(st, T, n_vocab, row_p, m_out, static_cast<cudaStream_t>(stream0));
}

bool native_head_stage_bm64_batch_agx(const void* head_key, const int* rows, int S,
                                      const int32_t* tokens,
                                      const std::vector<std::vector<int32_t>>& slot_tails,
                                      const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                      int n_vocab, void* stream0,
                                      const uint32_t* const* slot_tmasks,
                                      int64_t slot_tmask_words,
                                      const int64_t* pos_b,
                                      const Bm64BatchSlotMaskView* slot_mask_views) noexcept {
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_stage_batch_agx(head_key, rows, S, tokens, slot_tails, slot_sp, n_vocab,
                                              stream0, slot_tmasks, slot_tmask_words, pos_b, slot_mask_views);
    }
    if (!env().split_head_bm64_topk64) return false;
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->topk_bufs_ready || stream0 == nullptr || rows == nullptr ||
        S < 1 || S > st->cap_t || n_vocab <= 0 || slot_sp.empty()) {
        return false;
    }

    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(st->peer_stream_saved);
    const bool diff_peer = st->has_diff_peer();
    if (diff_peer && ps == nullptr) {
        st->mask_pen_armed = false;
        return false;
    }

    const int n_slots = static_cast<int>(slot_sp.size());
    bool any_ineligible = false;
    bool any_slot_mask = false;
    int64_t max_mask_words = 0;
    const uint32_t* row_mask_ptrs[kSplitHeadMaxT] = {};
    if (!resolve_bm64_batch_row_masks(rows, S, n_slots, slot_tmasks, slot_tmask_words, slot_mask_views,
                                      row_mask_ptrs, any_slot_mask, max_mask_words)) {
        any_ineligible = true;
    }
    const bool gmask_unavail = any_slot_mask && (!env().split_head_bm64_grammar_mask || !st->gmask_bufs_ready);
    const bool flash_alloc = st->flash_enabled && st->d_flash_params != nullptr &&
                             st->d_pkt16 != nullptr && !diff_peer;
    const bool planar_snap = st->step_flash_selected ? st->step_planar_snapshot : st->is_planar_q6k;
    const bool want_flash = !any_ineligible && select_bm64_batch_flash_mode(
        flash_alloc, planar_snap, rows, S, slot_sp.data(), n_slots, pos_b,
        env().split_head_flash_sampling, gmask_unavail);
    if (st->step_flash_selected) {
        if (want_flash != st->step_use_flash) {
            any_ineligible = true;
        }
        st->step_flash_selected = false;
    } else {
        st->step_use_flash = want_flash;
    }
    const bool use_flash = st->step_use_flash;
    cuda::Topk64FlashRowParams frows[kSplitHeadMaxT]{};
    for (int t = 0; t < S && !any_ineligible; ++t) {
        const int s = rows[t];
        if (s < 0 || s >= n_slots) { any_ineligible = true; break; }
        const auto& sp = slot_sp[static_cast<size_t>(s)];
        const bool ok_row = use_flash ? split_head_flash_sampling_eligible(sp, env().split_head_flash_sampling)
                                      : bm64_sampling_top64_exact_eligible(sp);
        if (!ok_row) { any_ineligible = true; break; }
        if (use_flash) {
            const bool is_greedy_row = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1;
            if (!is_greedy_row && (pos_b == nullptr || pos_b[t] < 0)) {
                any_ineligible = true;
                break;
            }
            const uint64_t ctr = (pos_b != nullptr && pos_b[t] >= 0) ? static_cast<uint64_t>(pos_b[t]) : sp.counter;
            frows[t] = make_single_flash_row_params(sp, ctr, true);
        }
    }
    if (any_ineligible || gmask_unavail) {
        st->mask_pen_armed = false;
        (void) clear_staged_tables(st, cs0, ps);
        if (st->last_flash_active && st->d_flash_params != nullptr) {
            const strata::core::OnDevice on0(st->device);
            if (cudaMemsetAsync(st->d_flash_params, 0, static_cast<size_t>(st->cap_t) * sizeof(cuda::Topk64FlashRowParams), cs0) != cudaSuccess) {
                (void) cudaGetLastError();
            } else {
                st->last_flash_active = false;
            }
        }
        return false;
    }

    const strata::core::OnDevice on0(st->device);
    bool peer_touched = false;

    if (use_flash) {
        const int fidx = st->flash_buf_idx;
        st->flash_buf_idx ^= 1;
        auto* const hf = st->h_flash_params[fidx];
        std::memcpy(hf, frows, static_cast<size_t>(S) * sizeof(cuda::Topk64FlashRowParams));
        if (cudaMemcpyAsync(st->d_flash_params, hf, static_cast<size_t>(S) * sizeof(cuda::Topk64FlashRowParams),
                            cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        st->last_flash_active = true;
    } else if (st->last_flash_active && st->d_flash_params != nullptr) {
        if (cudaMemsetAsync(st->d_flash_params, 0, static_cast<size_t>(st->cap_t) * sizeof(cuda::Topk64FlashRowParams), cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        st->last_flash_active = false;
    }

    // 1. Stage per-slot XGrammar-2 bitmasks (or clear stale solo grammar mask when none active).
    if (any_slot_mask) {
        const uint32_t copy_words = static_cast<uint32_t>(std::min<int64_t>(max_mask_words, st->vocab_words));
        if (!stage_gmask_rows_active_only(st, S, n_vocab, row_mask_ptrs, copy_words, cs0, ps, peer_touched)) {
            if (peer_touched) (void) sync_peer_stage_to_cs0(st, cs0, ps);
            st->mask_pen_armed = false;
            return false;
        }
    } else if (st->last_gmask_active && st->gmask_bufs_ready) {
        if (cudaMemsetAsync(st->d_gmask_table0, 0, 16, cs0) != cudaSuccess ||
            !clear_remote_header16(st->peer_device, st->device, st->d_gmask_table1, st->peer_stream_saved)) {
            (void) cudaGetLastError();
            st->mask_pen_armed = false;
            return false;
        }
        if (diff_peer) peer_touched = true;
        st->last_gmask_active = false;
    }

    // 2. Pack heterogeneous per-verify-row speculative penalties.
    Bm64PenaltyParams p_params_stack[kSplitHeadMaxT];
    const int32_t* tail_ptrs_stack[kSplitHeadMaxT];
    int64_t tail_lens_stack[kSplitHeadMaxT];
    std::vector<Bm64PenaltyParams> p_params_heap;
    std::vector<const int32_t*> tail_ptrs_heap;
    std::vector<int64_t> tail_lens_heap;
    Bm64PenaltyParams* p_params_ptr = p_params_stack;
    const int32_t** tail_ptrs_ptr = tail_ptrs_stack;
    int64_t* tail_lens_ptr = tail_lens_stack;
    if (n_slots > kSplitHeadMaxT) {
        p_params_heap.resize(static_cast<size_t>(n_slots));
        tail_ptrs_heap.assign(static_cast<size_t>(n_slots), nullptr);
        tail_lens_heap.assign(static_cast<size_t>(n_slots), 0);
        p_params_ptr = p_params_heap.data();
        tail_ptrs_ptr = tail_ptrs_heap.data();
        tail_lens_ptr = tail_lens_heap.data();
    }
    for (int s = 0; s < n_slots; ++s) {
        p_params_ptr[s] = Bm64PenaltyParams{
            slot_sp[static_cast<size_t>(s)].penalty_last_n,
            slot_sp[static_cast<size_t>(s)].penalty_repeat,
            slot_sp[static_cast<size_t>(s)].penalty_freq,
            slot_sp[static_cast<size_t>(s)].penalty_present};
        if (static_cast<size_t>(s) < slot_tails.size() && !slot_tails[static_cast<size_t>(s)].empty()) {
            tail_ptrs_ptr[s] = slot_tails[static_cast<size_t>(s)].data();
            tail_lens_ptr[s] = static_cast<int64_t>(slot_tails[static_cast<size_t>(s)].size());
        } else {
            tail_ptrs_ptr[s] = nullptr;
            tail_lens_ptr[s] = 0;
        }
    }

    auto* const h_pen_slot = st->h_pen_table[st->pen_buf_idx];
    st->pen_buf_idx ^= 1;
    *st->h_pen_overflow = 0u;
    const bool packed_ok = pack_bm64_verify_window_penalties(S, rows, tokens, n_slots,
                                                             tail_ptrs_ptr, tail_lens_ptr,
                                                             p_params_ptr, n_vocab, *h_pen_slot);
    if (!packed_ok) {
        st->mask_pen_armed = false;
        if (st->last_pen_active) {
            if (cudaMemsetAsync(st->d_pen_table0, 0, 16, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
            } else {
                st->last_pen_active = false;
            }
            if (diff_peer) {
                if (!clear_remote_header16(st->peer_device, st->device, st->d_pen_table1, st->peer_stream_saved)) {
                    st->last_pen_active = true;
                }
                peer_touched = true;
            }
        }
        if (peer_touched) (void) sync_peer_stage_to_cs0(st, cs0, ps);
        return false;
    }

    if (h_pen_slot->active_mask != 0ull) {
        const size_t copy_bytes = offsetof(cuda::Topk64PenaltyTable, rows) +
                                  static_cast<size_t>(S) * sizeof(cuda::Topk64PenaltyRow);
        if (cudaMemcpyAsync(st->d_pen_table0, h_pen_slot, copy_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (peer_touched) (void) sync_peer_stage_to_cs0(st, cs0, ps);
            st->mask_pen_armed = false;
            return false;
        }
        if (diff_peer) {
            const strata::core::OnDevice on1(st->peer_device);
            if (cudaMemcpyAsync(st->d_pen_table1, h_pen_slot, copy_bytes, cudaMemcpyHostToDevice, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) sync_peer_stage_to_cs0(st, cs0, ps);
                st->mask_pen_armed = false;
                return false;
            }
            peer_touched = true;
        }
        st->last_pen_active = true;
    } else if (st->last_pen_active) {
        if (cudaMemsetAsync(st->d_pen_table0, 0, 16, cs0) != cudaSuccess ||
            !clear_remote_header16(st->peer_device, st->device, st->d_pen_table1, st->peer_stream_saved)) {
            (void) cudaGetLastError();
            if (peer_touched) (void) sync_peer_stage_to_cs0(st, cs0, ps);
            st->mask_pen_armed = false;
            return false;
        }
        if (diff_peer) peer_touched = true;
        st->last_pen_active = false;
    }

    if (peer_touched && !sync_peer_stage_to_cs0(st, cs0, ps)) {
        st->mask_pen_armed = false;
        (void) clear_graph_sample_params(st, cs0);
        return false;
    }
    if (bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), use_flash,
                                      st->topk_bufs_ready && st->d_sample_params != nullptr)) {
        bool any_sampled = false;
        cuda::Topk64SampleRowParams row_p[kSplitHeadMaxT]{};
        for (int t = 0; t < S; ++t) {
            const auto& sp = slot_sp[static_cast<size_t>(rows[t])];
            const bool is_greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature);
            if (!is_greedy) any_sampled = true;
            const uint64_t ctr = (pos_b != nullptr && pos_b[t] >= 0) ? static_cast<uint64_t>(pos_b[t]) : sp.counter;
            row_p[t] = make_gpu_sample_row_params(sp, ctr, /*skip_row=*/is_greedy);
        }
        if (!stage_graph_sample_rows_async(st, S, row_p, any_sampled, cs0)) {
            st->mask_pen_armed = false;
            return false;
        }
    } else {
        (void) clear_graph_sample_params(st, cs0);
    }
    st->mask_pen_armed = true;
    return true;
}

bool native_head_try_finish_bm64_batch_agx(const void* head_key, const int* rows, int S,
                                           const int64_t* pos_b,
                                           const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                           int n_vocab, int32_t* h_out,
                                           int32_t* m_out, void* stream0) noexcept {
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_try_finish_batch_agx(head_key, rows, S, pos_b, slot_sp, n_vocab, h_out, m_out, stream0);
    }
    if (!env().split_head_bm64_topk64) return false;
    if (rows == nullptr || pos_b == nullptr || h_out == nullptr || S < 1 || n_vocab <= 0 || slot_sp.empty()) {
        return false;
    }
    SplitHeadBm64State* st = find_head_state(head_key);
    if (st == nullptr || !st->last_zero_dram || !st->topk_bufs_ready || !st->mask_pen_armed || S > st->cap_t) {
        return false;
    }
    if (stream0 != nullptr && !sync_stream_if_not_ready(st->device, static_cast<cudaStream_t>(stream0))) {
        return false;
    }
    if (st->h_pen_overflow != nullptr && *st->h_pen_overflow != 0u) return false;
    if (st->step_use_flash && st->d_pkt16 != nullptr) {
        for (int t = 0; t < S; ++t) {
            const int s = rows[t];
            if (s < 0 || static_cast<size_t>(s) >= slot_sp.size()) return false;
            if (!split_head_flash_sampling_eligible(slot_sp[static_cast<size_t>(s)], env().split_head_flash_sampling)) return false;
        }
        return true;
    }

    // Zero-Sync In-Graph BM64 Sampler: exact per-row Top-64 sampling already ran inside Stage-3 CUDA Graph.
    if (st->graph_sample_armed && bm64_graph_sample_enabled_agx()) {
        for (int t = 0; t < S; ++t) {
            const int s = rows[t];
            if (s < 0 || static_cast<size_t>(s) >= slot_sp.size()) return false;
            if (!bm64_sampling_top64_exact_eligible(slot_sp[static_cast<size_t>(s)])) return false;
        }
        return true;
    }

    bool any_sampled = false;
    cuda::Topk64SampleRowParams row_p[kSplitHeadMaxT]{};
    for (int t = 0; t < S; ++t) {
        const int s = rows[t];
        if (s < 0 || static_cast<size_t>(s) >= slot_sp.size()) return false;
        const auto& sp = slot_sp[static_cast<size_t>(s)];
        if (!bm64_sampling_top64_exact_eligible(sp)) return false;
        const bool is_greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature);
        if (!is_greedy) any_sampled = true;
        row_p[t] = make_gpu_sample_row_params(sp, static_cast<uint64_t>(pos_b[t]), /*skip_row=*/is_greedy);
    }
    if (!any_sampled) return true;   // Greedy/penalized argmax rows are already in h_out from merge_final.

    if (m_out != nullptr && stream0 != nullptr) {
        return launch_gpu_sample_rows(st, S, n_vocab, row_p, m_out, static_cast<cudaStream_t>(stream0));
    }

    // Host fallback if caller did not provide (m_out, stream0).
    std::vector<int32_t> tmp_ids(static_cast<size_t>(S) * cuda::kTopk64MaxK);
    std::vector<float> tmp_vals(static_cast<size_t>(S) * cuda::kTopk64MaxK);
    const strata::core::OnDevice on0(st->device);
    if (cudaMemcpy(tmp_ids.data(), st->d_topk_ids, tmp_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(tmp_vals.data(), st->d_topk_vals, tmp_vals.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (int t = 0; t < S; ++t) {
        if (row_p[t].skip_row != 0u) continue;
        const auto& sp = slot_sp[static_cast<size_t>(rows[t])];
        const auto sr = bm64_sample_from_topk64_host(
            tmp_ids.data() + static_cast<size_t>(t) * cuda::kTopk64MaxK,
            tmp_vals.data() + static_cast<size_t>(t) * cuda::kTopk64MaxK,
            cuda::kTopk64MaxK, n_vocab, n_vocab, sp,
            static_cast<uint64_t>(pos_b[t]),
            st->h_all_masked[t] != 0u, /*fallback_token=*/0);
        h_out[t] = sr.token;
    }
    return true;
}

bool native_head_try_split_bm64_agx(const void* head_key, int device, int peer_device, int ggml_type,
                                    const void* weights, const void* peer_weights,
                                    int n_in, int n_out, int split_rows0, int split_rows1, int max_split_t,
                                    const void* xq, void* peer_xq, int h0, int HT,
                                    int32_t* m_out_row, uint32_t* m_nf_row, uint32_t* nf1, uint32_t* peer_nf,
                                    void* stream0, void* peer_stream, void* ev_in, void* ev_done) noexcept {
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_try_split_agx(head_key, ggml_type, n_in, n_out, xq, h0, HT,
                                            m_out_row, m_nf_row, stream0);
    }
    if (!env().split_head_bm64_topk64) {
        clear_head_zero_dram(head_key);
        return false;
    }
    if (HT == 0 && xq == nullptr && stream0 == nullptr) {
        if (head_key == nullptr || weights == nullptr || peer_weights == nullptr ||
            max_split_t < 1 || max_split_t > kSplitHeadMaxT) {
            return false;
        }
        SplitHeadBm64State* st = get_or_create_head_state(head_key);
        (void) st->ensure_split(device, peer_device, ggml_type, n_in, split_rows0, split_rows1,
                                max_split_t, peer_stream, /*capturing=*/false, /*is_prepare=*/true);
        st->last_zero_dram = false;
        return false;
    }
    if (head_key == nullptr || weights == nullptr || peer_weights == nullptr || xq == nullptr || peer_xq == nullptr ||
        m_out_row == nullptr || stream0 == nullptr || peer_stream == nullptr || ev_in == nullptr || ev_done == nullptr) {
        clear_head_zero_dram(head_key);
        return false;
    }
    if (max_split_t < 1 || max_split_t > kSplitHeadMaxT ||
        h0 < 0 || HT < 1 || HT > cuda::kTopk64MaxT || (h0 + HT) > max_split_t) {
        clear_head_zero_dram(head_key);
        return false;
    }

    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs0, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);

    SplitHeadBm64State* st = get_or_create_head_state(head_key);
    if (h0 > 0 && !st->last_zero_dram) {
        st->last_zero_dram = false;
        return false;
    }
    if (!st->ensure_split(device, peer_device, ggml_type, n_in, split_rows0, split_rows1,
                          max_split_t, peer_stream, capturing, /*is_prepare=*/false)) {
        st->last_zero_dram = false;
        return false;
    }

    const int nb0 = st->nb0;
    const int nb1 = st->nb1;
    constexpr int kStride = cuda::kTopk64MaxK;
    const size_t q8_row_bytes = static_cast<size_t>(strata::kernels::native_q8_1_bytes(n_in, 1));
    const size_t q8_bytes = q8_row_bytes * static_cast<size_t>(HT);
    if (cudaMemcpyAsync(static_cast<uint8_t*>(st->saved_xq) + static_cast<size_t>(h0) * q8_row_bytes,
                        xq, q8_bytes, cudaMemcpyDeviceToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        st->last_zero_dram = false;
        return false;
    }
    const size_t cand0_off = static_cast<size_t>(h0) * static_cast<size_t>(nb0) * static_cast<size_t>(kStride);
    const size_t cand1_off = static_cast<size_t>(h0) * static_cast<size_t>(nb1) * static_cast<size_t>(kStride);
    const size_t peer_cand_bytes = static_cast<size_t>(HT) * static_cast<size_t>(nb1) *
                                   static_cast<size_t>(kStride) * sizeof(int2);
    const size_t nf_bytes = static_cast<size_t>(HT) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks) * sizeof(uint32_t);

    auto* const c0 = static_cast<int2*>(st->cand0) + cand0_off;
    auto* const c1 = static_cast<int2*>(st->cand1) + cand1_off;
    auto* const pc = static_cast<int2*>(st->peer_cand) + cand1_off;
    const bool same_dev = (peer_device == device);

    // Decoupled: penalties & Top-64 outputs are ALWAYS active when TOPK64=1; grammar mask adds XGrammar table.
    const cuda::Topk64PenaltyTable* pen0 = st->topk_bufs_ready ? st->d_pen_table0 : nullptr;
    const cuda::Topk64PenaltyTable* pen1 = st->topk_bufs_ready ? st->d_pen_table1 : nullptr;
    const bool use_gmask = env().split_head_bm64_grammar_mask && st->gmask_bufs_ready;
    const cuda::Topk64GrammarMaskTable* gm0 = use_gmask ? st->d_gmask_table0 : nullptr;
    const cuda::Topk64GrammarMaskTable* gm1 = use_gmask ? st->d_gmask_table1 : nullptr;
    const int row_off = h0;

    if (st->use_host_bounce) {
        auto* const hxq = static_cast<uint8_t*>(st->h_xq) + static_cast<size_t>(h0) * q8_row_bytes;
        auto* const hc1 = static_cast<int2*>(st->h_cand1) + cand1_off;
        auto* const hnf = static_cast<uint32_t*>(st->h_nf1) +
                          static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks);
        if (cudaMemcpyAsync(hxq, xq, q8_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess ||
            cudaEventRecord(static_cast<cudaEvent_t>(ev_in), cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        {
            const strata::core::OnDevice on1(peer_device);
            if (cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(ev_in), 0) != cudaSuccess ||
                cudaMemcpyAsync(peer_xq, hxq, q8_bytes, cudaMemcpyHostToDevice, ps) != cudaSuccess ||
                !cuda::split_head_bm64_topk64_mmvq(ggml_type, peer_weights, peer_xq, pc,
                                                   m_nf_row != nullptr ? peer_nf : nullptr,
                                                   n_in, split_rows1, split_rows0, HT, kStride, ps, n_out,
                                                   pen1, row_off, gm1) ||
                cudaMemcpyAsync(hc1, pc, peer_cand_bytes, cudaMemcpyDeviceToHost, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
            if (m_nf_row != nullptr && peer_nf != nullptr &&
                cudaMemcpyAsync(hnf, peer_nf, nf_bytes, cudaMemcpyDeviceToHost, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
            if (cudaEventRecord(static_cast<cudaEvent_t>(ev_done), ps) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }
        if (!cuda::split_head_bm64_topk64_mmvq(ggml_type, weights, xq, c0, m_nf_row,
                                               n_in, split_rows0, 0, HT, kStride, cs0, n_out,
                                               pen0, row_off, gm0)) {
            st->last_zero_dram = false;
            return false;
        }
        if (cudaStreamWaitEvent(cs0, static_cast<cudaEvent_t>(ev_done), 0) != cudaSuccess ||
            cudaMemcpyAsync(c1, hc1, peer_cand_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        if (m_nf_row != nullptr && nf1 != nullptr) {
            if (cudaMemcpyAsync(nf1, hnf, nf_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
            strata::kernels::or_u32_rows(m_nf_row, nf1, HT * cuda::kTopk64NonfiniteBlocks, cs0);
        }
    } else {
        if (cudaEventRecord(static_cast<cudaEvent_t>(ev_in), cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        {
            const strata::core::OnDevice on1(peer_device);
            if (cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(ev_in), 0) != cudaSuccess ||
                cudaMemcpyAsync(peer_xq, xq, q8_bytes, cudaMemcpyDefault, ps) != cudaSuccess ||
                !cuda::split_head_bm64_topk64_mmvq(ggml_type, peer_weights, peer_xq, pc,
                                                   m_nf_row != nullptr ? peer_nf : nullptr,
                                                   n_in, split_rows1, split_rows0, HT, kStride, ps, n_out,
                                                   pen1, row_off, gm1) ||
                cudaMemcpyAsync(c1, pc, peer_cand_bytes, cudaMemcpyDefault, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
            if (m_nf_row != nullptr && nf1 != nullptr && peer_nf != nullptr &&
                cudaMemcpyAsync(nf1, peer_nf, nf_bytes, cudaMemcpyDefault, ps) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
            if (cudaEventRecord(static_cast<cudaEvent_t>(ev_done), ps) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }
        if (same_dev && cudaStreamWaitEvent(cs0, static_cast<cudaEvent_t>(ev_done), 0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        if (!cuda::split_head_bm64_topk64_mmvq(ggml_type, weights, xq, c0, m_nf_row,
                                               n_in, split_rows0, 0, HT, kStride, cs0, n_out,
                                               pen0, row_off, gm0)) {
            st->last_zero_dram = false;
            return false;
        }
        if (!same_dev && cudaStreamWaitEvent(cs0, static_cast<cudaEvent_t>(ev_done), 0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        if (m_nf_row != nullptr && nf1 != nullptr) {
            strata::kernels::or_u32_rows(m_nf_row, nf1, HT * cuda::kTopk64NonfiniteBlocks, cs0);
        }
    }

    float* const ent_dst = (env().entropy_draft_budget && st->m_ent_p1 != nullptr)
                               ? (st->m_ent_p1 + static_cast<size_t>(h0) * 2u)
                               : nullptr;
    int32_t* const d_ids = st->topk_bufs_ready ? (st->d_topk_ids + static_cast<size_t>(h0) * static_cast<size_t>(kStride)) : nullptr;
    float* const d_vals = st->topk_bufs_ready ? (st->d_topk_vals + static_cast<size_t>(h0) * static_cast<size_t>(kStride)) : nullptr;
    uint32_t* const d_allm = st->topk_bufs_ready ? (st->d_all_masked + static_cast<size_t>(h0)) : nullptr;

    bool merged = cuda::split_head_topk64_merge_final(c0, nb0, c1, nb1, HT, kStride, n_out,
                                                      d_ids, d_vals, m_out_row, cs0, ent_dst, d_allm);
    if (merged && bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), /*use_flash=*/false,
                                                st->topk_bufs_ready && st->d_sample_params != nullptr &&
                                                d_ids != nullptr && d_vals != nullptr)) {
        merged = cuda::split_head_topk64_sample_gpu(d_ids, d_vals, d_allm, HT, kStride, n_out,
                                                    st->d_sample_params + h0, m_out_row, cs0, /*fallback_token=*/0);
    }
    if (merged && st->topk_bufs_ready) {
        const size_t am_bytes = static_cast<size_t>(HT) * sizeof(uint32_t);
        if (cudaMemcpyAsync(st->h_all_masked + static_cast<size_t>(h0),
                            d_allm, am_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            merged = false;
        }
    }
    st->last_zero_dram = merged;
    return merged;
}

bool native_head_try_materialize_bm64_agx(const void* head_key, int device, int peer_device, int ggml_type,
                                          const void* weights, const void* peer_weights,
                                          int n_in, int n_out, int split_rows0, int split_rows1,
                                          void* peer_xq, float* peer_logits, float* head_logits_dev0, int T,
                                          void* stream0, void* peer_stream, void* ev_in, void* ev_done) {
    if (native_head_tp_is_active_agx(head_key)) {
        return native_head_tp_try_materialize_agx(head_key, ggml_type, n_in, n_out, head_logits_dev0, T, stream0);
    }
    if (!env().split_head_bm64_topk64 || head_key == nullptr || head_logits_dev0 == nullptr ||
        T < 1 || T > kSplitHeadMaxT) {
        return false;
    }
    SplitHeadBm64State* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_head_mu);
        auto it = g_head_states.find(head_key);
        if (it == g_head_states.end() || !it->second || !it->second->is_split || !it->second->last_zero_dram ||
            it->second->saved_xq == nullptr || T > it->second->cap_t) {
            return false;
        }
        st = it->second.get();
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream);
    const size_t q8_row_bytes = static_cast<size_t>(strata::kernels::native_q8_1_bytes(n_in, 1));
    for (int m0 = 0; m0 < T; m0 += kMatChunkT) {
        const int m_step = std::min(T - m0, kMatChunkT);
        const size_t q8_bytes = q8_row_bytes * static_cast<size_t>(m_step);
        const uint8_t* xq_src = static_cast<const uint8_t*>(st->saved_xq) + static_cast<size_t>(m0) * q8_row_bytes;
        float* const pl_dst = peer_logits + static_cast<size_t>(m0) * static_cast<size_t>(split_rows1);
        float* const hl0_dst = head_logits_dev0 + static_cast<size_t>(m0) * static_cast<size_t>(split_rows0);

        auto check_cu = [](cudaError_t ce, const char* op) {
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                throw std::runtime_error(std::string("split-head materialize ") + op + ": " + cudaGetErrorString(ce));
            }
        };
        if (st->use_host_bounce) {
            check_cu(cudaMemcpyAsync(st->h_xq, xq_src, q8_bytes, cudaMemcpyDeviceToHost, cs0), "xq D2H");
            check_cu(cudaEventRecord(static_cast<cudaEvent_t>(ev_in), cs0), "ev_in record");
            {
                const strata::core::OnDevice on1(peer_device);
                check_cu(cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(ev_in), 0), "peer wait ev_in");
                check_cu(cudaMemcpyAsync(peer_xq, st->h_xq, q8_bytes, cudaMemcpyHostToDevice, ps), "xq H2D");
                strata::kernels::native_mmvq(ggml_type, peer_weights, peer_xq, pl_dst, n_in, split_rows1, m_step, ps);
                check_cu(cudaEventRecord(static_cast<cudaEvent_t>(ev_done), ps), "ev_done record");
            }
            strata::kernels::native_mmvq(ggml_type, weights, xq_src, hl0_dst, n_in, split_rows0, m_step, cs0);
            check_cu(cudaStreamWaitEvent(cs0, static_cast<cudaEvent_t>(ev_done), 0), "wait ev_done");
        } else {
            check_cu(cudaEventRecord(static_cast<cudaEvent_t>(ev_in), cs0), "ev_in record");
            {
                const strata::core::OnDevice on1(peer_device);
                check_cu(cudaStreamWaitEvent(ps, static_cast<cudaEvent_t>(ev_in), 0), "peer wait ev_in");
                check_cu(cudaMemcpyAsync(peer_xq, xq_src, q8_bytes, cudaMemcpyDefault, ps), "xq P2P");
                strata::kernels::native_mmvq(ggml_type, peer_weights, peer_xq, pl_dst, n_in, split_rows1, m_step, ps);
                check_cu(cudaEventRecord(static_cast<cudaEvent_t>(ev_done), ps), "ev_done record");
            }
            strata::kernels::native_mmvq(ggml_type, weights, xq_src, hl0_dst, n_in, split_rows0, m_step, cs0);
            check_cu(cudaStreamWaitEvent(cs0, static_cast<cudaEvent_t>(ev_done), 0), "wait ev_done");
        }
    }
    (void) device; (void) n_out;
    return false;
}

}  // namespace strata::agx
