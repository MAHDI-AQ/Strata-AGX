// src/agx/core/split_head_tp_agx.cpp - Multi-Shard (2/3/4-Way) Vocab-Sharded LM-Head
// Sidecar State, Topology Selection, Dual-Mode 16 B/row FlashSampling & 576 B/row Top-64
// BAR1-P2P / Non-P2P Host-Bounce Orchestration (`STRATA_SPLIT_HEAD_TP4=1`, default 0).
//
// Enforces all multi-GPU safety invariants:
//   1. Narrow post-copy `ev_xq_ready` + launch peers FIRST while master runs concurrently.
//   2. Every `cudaEventCreateWithFlags(cudaEventDisableTiming)` runs under `OnDevice(recorder_gpu)`.
//   3. One-shot VRAM pull on non-P2P host-bounce + coherent portable non-WC host buffers (`cudaHostAllocPortable`).
//   4. Zero `ld.global.nc` on peer-written BAR1 RX buffers (coherent `ld.global.cv` in merge kernels).
//   5. Fail-closed `materialize_logits`, `NativeHead::run`, and `NativeHead::gather_rows` across all M shards.

#include "strata/agx/split_head_tp_agx.hpp"

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/entropy_draft_budget.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_planar_q6k.hpp"
#include "strata/agx/tp4_head_p2p.hpp"
#include "strata/core/env_flag.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cstdlib>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::agx {
namespace {

constexpr int kTpMaxT = cuda::kTopk64MaxT;           // 64
constexpr int kTpMatChunkT = 8;                      // Bounded on-demand materialize chunk
constexpr uint64_t kTpPeerScratchEstimateBytes = 28ull * 1024ull * 1024ull;
constexpr uint64_t kTpWatchdogTimeoutNs = 5000000000ull;

static_assert(sizeof(cuda::TpHeadFlashPacket16B) == sizeof(Tp4FlashSampleRow) &&
                  alignof(cuda::TpHeadFlashPacket16B) == alignof(Tp4FlashSampleRow),
              "TpHeadFlashPacket16B and Tp4FlashSampleRow must be ABI-identical 16B packets");

struct alignas(64) SplitHeadWcFlagsHost {
    cuda::SplitHeadWcDirFlag bcast[kSplitHeadTpMaxShards]{};   // master -> peer s
    cuda::SplitHeadWcDirFlag gather[kSplitHeadTpMaxShards]{};  // peer s -> master
    alignas(64) uint32_t abort_flag = 0u;
    alignas(64) uint32_t fault_flag = 0u;
};

inline Tp4SyncMode parse_tp4_sync_mode(const std::string& raw) noexcept {
    if (raw == "sem" || raw == "1") return Tp4SyncMode::kBar1LocalSem;
    if (raw == "ll" || raw == "2") return Tp4SyncMode::kLlUint2Flash;
    return Tp4SyncMode::kGraphEvents;
}

inline const char* tp4_sync_mode_name(Tp4SyncMode mode) noexcept {
    if (mode == Tp4SyncMode::kBar1LocalSem) return "sem";
    if (mode == Tp4SyncMode::kLlUint2Flash) return "ll";
    return "events";
}

struct RegisteredStages {
    int devs[8]{};
    int n_stages = 0;
};

struct SplitHeadTpShardRuntime {
    TpHeadShardSpec spec{};
    bool            is_master = false;
    bool            p2p_direct = false;

    void*           weights = nullptr;          // Peer shards freed on unload; master shard owned by NativeHead
    cudaStream_t    stream = nullptr;           // Non-blocking peer stream (peers only)
    cudaEvent_t     ev_done = nullptr;          // Created on peer device (peers only)
    cudaEvent_t     ev_stage_done = nullptr;    // Created on peer device (peers only)

    void*           d_xq = nullptr;             // [kTpMaxT, q8_row_bytes] on peer device (one-shot VRAM pull)
    void*           d_cand = nullptr;           // [kTpMaxT, nb_blocks, 64] int2 on shard device
    uint32_t*       d_nf = nullptr;             // [kTpMaxT, 16] uint32_t on shard device
    cuda::TpHeadTopk64Packet576B* d_pkt576 = nullptr; // Local shard TX (peers) or master slot
    cuda::TpHeadFlashPacket16B*   d_pkt16 = nullptr;  // Local shard TX (peers) or master slot

    cuda::Topk64PenaltyTable*     d_pen_table = nullptr;
    cuda::Topk64GrammarMaskTable* d_gmask_table = nullptr;
    uint32_t*                     d_gmask_slab = nullptr;   // [kTpMaxT, vocab_stride_words] (uploads shard slice only)
    cuda::Topk64FlashRowParams*   d_flash_params = nullptr; // [kTpMaxT] on shard device

    // Non-P2P coherent portable pinned host bounce buffers (cudaHostAllocPortable, NEVER WriteCombined).
    cuda::TpHeadTopk64Packet576B* h_pkt576 = nullptr;
    cuda::TpHeadFlashPacket16B*   h_pkt16 = nullptr;

    // In-place 16-row block-planar Q6_K (hi4/lo2) screening state (0 B extra weight VRAM).
    bool                          is_planar_q6k = false;
    cuda::SplitHeadPlanarQ6kScratch planar_scratch{};

    // Non-P2P fenced Write-Combined payload bridge (strictly separate from NON-WC SplitHeadWcFlagsHost).
    void*                         h_pkt576_wc = nullptr;
    void*                         d_pkt576_wc = nullptr;
    void*                         h_pkt16_wc = nullptr;
    void*                         d_pkt16_wc = nullptr;
    uint32_t*                     d_wc_tx_epoch = nullptr;  // Peer-local monotonic TX epoch (in-graph)
    uint32_t*                     d_wc_rx_epoch = nullptr;  // Peer-local monotonic RX epoch (in-graph)

    // BAR1-P2P device-resident semaphore / LL transport state (opt-in sync_mode=sem|ll).
    uint32_t*                     d_peer_bcast_sem = nullptr;     // Peer VRAM sem
    uint32_t*                     d_peer_bcast_epoch = nullptr;   // Peer VRAM monotonic epoch
    uint32_t*                     d_peer_gather_epoch = nullptr;  // Peer VRAM monotonic gather epoch
    uint32_t*                     d_peer_cta_ctr = nullptr;       // Peer VRAM arrival counter
    uint32_t*                     d_master_gather_sem = nullptr;  // Master VRAM sem for this peer
    void*                         d_master_flash_ll = nullptr;    // Master VRAM [kTpMaxT*4] uint2 LL slot

    // Lazy materialize / run row buffer (allocated strictly on demand, 0 B idle).
    float*          d_mat_logits = nullptr;
    int             mat_cap_t = 0;
};

struct SplitHeadTpState {
    const void*             head_key = nullptr;
    TpHeadTopologyPlan      plan{};
    int                     ggml_type = -1;
    int                     n_in = 0;
    int                     n_out = 0;
    uint64_t                row_bytes = 0;
    size_t                  q8_row_bytes = 0;
    uint32_t                vocab_words = 0;
    uint32_t                vocab_stride_words = 0;
    bool                    any_host_bounce = false;
    bool                    flash_sampling_enabled = false;
    bool                    use_gmask_alloc = false;
    bool                    planar_q6k_active = false;
    bool                    wc_bridge_active = false;
    bool                    sem_transport_active = false;
    bool                    relay_p2p_ok = false;
    bool                    epilogue_bcast_bound = false;
    Tp4SyncMode             sync_mode = Tp4SyncMode::kGraphEvents;
    uint64_t                watchdog_timeout_ns = kTpWatchdogTimeoutNs;

    SplitHeadTpShardRuntime shards[kSplitHeadTpMaxShards]{};

    // Master-device RX arrays & shared buffers (on master_device).
    cuda::TpHeadTopk64Packet576B* d_rx_pkt576[kSplitHeadTpMaxShards]{};
    cuda::TpHeadFlashPacket16B*   d_rx_pkt16[kSplitHeadTpMaxShards]{};
    void*                         d_saved_xq = nullptr;     // [kTpMaxT, q8_row_bytes] on master_device
    uint32_t*                     d_pen_overflow = nullptr; // [1] on master_device
    int32_t*                      d_topk_ids = nullptr;     // [kTpMaxT, 64] on master_device
    float*                        d_topk_vals = nullptr;    // [kTpMaxT, 64] on master_device
    uint32_t*                     d_all_masked = nullptr;   // [kTpMaxT] on master_device
    cuda::Topk64SampleRowParams*  d_sample_params = nullptr;// [kTpMaxT] on master_device
    cudaEvent_t                   ev_xq_ready = nullptr;    // Created on master_device
    cudaEvent_t                   ev_stage_start = nullptr; // Created on master_device (closes cs0->sh.stream diamond)
    cudaEvent_t                   ev_stage_pen = nullptr;   // Created on master_device

    // Non-P2P fenced WC bridge state (WC payload allocation strictly separated from NON-WC flags).
    void*                         h_xq_wc = nullptr;
    void*                         d_xq_wc = nullptr;
    SplitHeadWcFlagsHost*         h_wc_flags = nullptr;
    SplitHeadWcFlagsHost*         d_wc_flags = nullptr;
    uint32_t*                     d_wc_bcast_tx_epoch = nullptr;
    uint32_t*                     d_wc_gather_rx_epoch[kSplitHeadTpMaxShards]{};

    // BAR1-P2P device-resident semaphore / LL master state (opt-in sync_mode=sem|ll).
    uint32_t*                     d_master_bcast_epoch = nullptr;
    uint32_t*                     d_master_gather_epoch = nullptr;
    uint32_t*                     d_master_cta_ctr = nullptr;
    Bar1P2pHostCtrl*              h_p2p_ctrl = nullptr;
    Bar1P2pHostCtrl*              d_p2p_ctrl = nullptr;

    // Double-buffered coherent pinned host staging (zero host sync on fast path).
    void*                         h_xq_bounce = nullptr;
    cuda::Topk64PenaltyTable*     h_pen_table[2]{};
    int                           pen_buf_idx = 0;
    cuda::Topk64SampleRowParams*  h_sample_params[2]{};
    int                           samp_buf_idx = 0;
    cuda::Topk64FlashRowParams*   h_flash_params[2]{};
    int                           flash_buf_idx = 0;
    cuda::Topk64GrammarMaskTable* h_gmask_table[kSplitHeadTpMaxShards][2]{};
    uint32_t*                     h_gmask_slab[2]{};
    int                           gmask_buf_idx = 0;
    uint32_t*                     h_pen_overflow = nullptr;
    uint32_t*                     h_all_masked = nullptr;
    float*                        h_ent_p1 = nullptr;
    float*                        m_ent_p1 = nullptr;

    // Runtime state flags.
    bool last_zero_dram = false;
    bool mask_pen_armed = false;
    bool graph_sample_armed = false;
    bool last_graph_sample_active = false;
    bool last_pen_active = false;
    bool last_gmask_active = false;
    bool last_flash_active = false;
    TpHeadGatherMode active_gather_mode = TpHeadGatherMode::kTopk64_576B;
    bool gather_mode_locked = false;

    void destroy() noexcept {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) {
            plan = TpHeadTopologyPlan{};
            return;
        }
        (void) cudaGetLastError();
#ifdef STRATA_TP4_HEAD_EPILOGUE_BCAST_ABI
        if (epilogue_bcast_bound && plan.master_device >= 0) {
            tp4_head_unbind_epilogue_bcast_agx(plan.master_device, head_key);
            epilogue_bcast_bound = false;
        }
#endif
        // Signal any in-flight spin-wait watchdog to exit immediately before stream teardown.
        if (h_wc_flags != nullptr) {
            h_wc_flags->abort_flag = 1u;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        if (h_p2p_ctrl != nullptr) {
            h_p2p_ctrl->abort_flag = 1u;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        const int master_dev = plan.master_device;
        for (int s = 0; s < plan.n_shards; ++s) {
            auto& sh = shards[s];
            const int dev = sh.spec.device;
            if (dev >= 0 && sh.stream != nullptr) {
                const strata::core::OnDevice on(dev);
                (void) cudaStreamSynchronize(sh.stream);
                (void) cudaGetLastError();
            }
        }
        for (int s = 0; s < plan.n_shards; ++s) {
            auto& sh = shards[s];
            const int dev = sh.spec.device;
            if (dev >= 0) {
                const strata::core::OnDevice on(dev);
                cuda::split_head_planar_q6k_free_scratch(sh.planar_scratch);
                sh.is_planar_q6k = false;
                if (!sh.is_master && sh.weights) { (void) cudaFree(sh.weights); }
                sh.weights = nullptr;
                if (sh.ev_done)            { (void) cudaEventDestroy(sh.ev_done); sh.ev_done = nullptr; }
                if (sh.ev_stage_done)      { (void) cudaEventDestroy(sh.ev_stage_done); sh.ev_stage_done = nullptr; }
                if (sh.stream)             { (void) cudaStreamDestroy(sh.stream); sh.stream = nullptr; }
                if (sh.d_xq)               { (void) cudaFree(sh.d_xq); sh.d_xq = nullptr; }
                if (sh.d_cand)             { (void) cudaFree(sh.d_cand); sh.d_cand = nullptr; }
                if (sh.d_nf)               { (void) cudaFree(sh.d_nf); sh.d_nf = nullptr; }
                if (sh.d_pkt576)           { (void) cudaFree(sh.d_pkt576); sh.d_pkt576 = nullptr; }
                if (sh.d_pkt16)            { (void) cudaFree(sh.d_pkt16); sh.d_pkt16 = nullptr; }
                if (sh.d_pen_table)        { (void) cudaFree(sh.d_pen_table); sh.d_pen_table = nullptr; }
                if (sh.d_gmask_table)      { (void) cudaFree(sh.d_gmask_table); sh.d_gmask_table = nullptr; }
                if (sh.d_gmask_slab)       { (void) cudaFree(sh.d_gmask_slab); sh.d_gmask_slab = nullptr; }
                if (sh.d_flash_params)     { (void) cudaFree(sh.d_flash_params); sh.d_flash_params = nullptr; }
                if (sh.d_wc_tx_epoch)      { (void) cudaFree(sh.d_wc_tx_epoch); sh.d_wc_tx_epoch = nullptr; }
                if (sh.d_wc_rx_epoch)      { (void) cudaFree(sh.d_wc_rx_epoch); sh.d_wc_rx_epoch = nullptr; }
                if (sh.d_peer_bcast_sem)   { (void) cudaFree(sh.d_peer_bcast_sem); sh.d_peer_bcast_sem = nullptr; }
                if (sh.d_peer_bcast_epoch) { (void) cudaFree(sh.d_peer_bcast_epoch); sh.d_peer_bcast_epoch = nullptr; }
                if (sh.d_peer_gather_epoch){ (void) cudaFree(sh.d_peer_gather_epoch); sh.d_peer_gather_epoch = nullptr; }
                if (sh.d_peer_cta_ctr)     { (void) cudaFree(sh.d_peer_cta_ctr); sh.d_peer_cta_ctr = nullptr; }
                if (sh.d_mat_logits)       { (void) cudaFree(sh.d_mat_logits); sh.d_mat_logits = nullptr; }
                sh.mat_cap_t = 0;
                (void) cudaGetLastError();
            }
            if (sh.h_pkt576)    { (void) cudaFreeHost(sh.h_pkt576); sh.h_pkt576 = nullptr; }
            if (sh.h_pkt16)     { (void) cudaFreeHost(sh.h_pkt16);  sh.h_pkt16 = nullptr; }
            if (sh.h_pkt576_wc) { (void) cudaFreeHost(sh.h_pkt576_wc); sh.h_pkt576_wc = nullptr; sh.d_pkt576_wc = nullptr; }
            if (sh.h_pkt16_wc)  { (void) cudaFreeHost(sh.h_pkt16_wc);  sh.h_pkt16_wc = nullptr;  sh.d_pkt16_wc = nullptr; }
            for (int b = 0; b < 2; ++b) {
                if (h_gmask_table[s][b]) { (void) cudaFreeHost(h_gmask_table[s][b]); h_gmask_table[s][b] = nullptr; }
            }
        }
        if (master_dev >= 0) {
            const strata::core::OnDevice onm(master_dev);
            for (int s = 0; s < plan.n_shards - 1; ++s) {
                if (d_rx_pkt576[s])          { (void) cudaFree(d_rx_pkt576[s]); d_rx_pkt576[s] = nullptr; }
                if (d_rx_pkt16[s])           { (void) cudaFree(d_rx_pkt16[s]);  d_rx_pkt16[s] = nullptr; }
                if (d_wc_gather_rx_epoch[s]) { (void) cudaFree(d_wc_gather_rx_epoch[s]); d_wc_gather_rx_epoch[s] = nullptr; }
                if (shards[s].d_master_gather_sem) { (void) cudaFree(shards[s].d_master_gather_sem); shards[s].d_master_gather_sem = nullptr; }
                if (shards[s].d_master_flash_ll)   { (void) cudaFree(shards[s].d_master_flash_ll); shards[s].d_master_flash_ll = nullptr; }
            }
            if (plan.n_shards > 0) {
                d_rx_pkt576[plan.n_shards - 1] = nullptr;
                d_rx_pkt16[plan.n_shards - 1] = nullptr;
            }
            if (d_saved_xq)            { (void) cudaFree(d_saved_xq); d_saved_xq = nullptr; }
            if (d_pen_overflow)        { (void) cudaFree(d_pen_overflow); d_pen_overflow = nullptr; }
            if (d_topk_ids)            { (void) cudaFree(d_topk_ids); d_topk_ids = nullptr; }
            if (d_topk_vals)           { (void) cudaFree(d_topk_vals); d_topk_vals = nullptr; }
            if (d_all_masked)          { (void) cudaFree(d_all_masked); d_all_masked = nullptr; }
            if (d_sample_params)       { (void) cudaFree(d_sample_params); d_sample_params = nullptr; }
            if (d_wc_bcast_tx_epoch)   { (void) cudaFree(d_wc_bcast_tx_epoch); d_wc_bcast_tx_epoch = nullptr; }
            if (d_master_bcast_epoch)  { (void) cudaFree(d_master_bcast_epoch); d_master_bcast_epoch = nullptr; }
            if (d_master_gather_epoch) { (void) cudaFree(d_master_gather_epoch); d_master_gather_epoch = nullptr; }
            if (d_master_cta_ctr)      { (void) cudaFree(d_master_cta_ctr); d_master_cta_ctr = nullptr; }
            if (ev_xq_ready)           { (void) cudaEventDestroy(ev_xq_ready); ev_xq_ready = nullptr; }
            if (ev_stage_start)        { (void) cudaEventDestroy(ev_stage_start); ev_stage_start = nullptr; }
            if (ev_stage_pen)          { (void) cudaEventDestroy(ev_stage_pen); ev_stage_pen = nullptr; }
            (void) cudaGetLastError();
        }
        if (h_xq_bounce)    { (void) cudaFreeHost(h_xq_bounce); h_xq_bounce = nullptr; }
        if (h_xq_wc)        { (void) cudaFreeHost(h_xq_wc); h_xq_wc = nullptr; d_xq_wc = nullptr; }
        if (h_wc_flags)     { (void) cudaFreeHost(h_wc_flags); h_wc_flags = nullptr; d_wc_flags = nullptr; }
        if (h_p2p_ctrl)     { (void) cudaFreeHost(h_p2p_ctrl); h_p2p_ctrl = nullptr; d_p2p_ctrl = nullptr; }
        if (h_pen_overflow) { (void) cudaFreeHost(h_pen_overflow); h_pen_overflow = nullptr; }
        if (h_all_masked)   { (void) cudaFreeHost(h_all_masked); h_all_masked = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (h_pen_table[b])     { (void) cudaFreeHost(h_pen_table[b]); h_pen_table[b] = nullptr; }
            if (h_sample_params[b]) { (void) cudaFreeHost(h_sample_params[b]); h_sample_params[b] = nullptr; }
            if (h_flash_params[b])  { (void) cudaFreeHost(h_flash_params[b]); h_flash_params[b] = nullptr; }
            if (h_gmask_slab[b])    { (void) cudaFreeHost(h_gmask_slab[b]); h_gmask_slab[b] = nullptr; }
        }
        if (h_ent_p1) {
            entropy_draft_bind_head_top64_agx(nullptr, 0);
            (void) cudaFreeHost(h_ent_p1);
            h_ent_p1 = nullptr;
            m_ent_p1 = nullptr;
        }
        plan = TpHeadTopologyPlan{};
        planar_q6k_active = false;
        wc_bridge_active = false;
        sem_transport_active = false;
        relay_p2p_ok = false;
        last_zero_dram = false;
        mask_pen_armed = false;
        last_pen_active = false;
        last_gmask_active = false;
        last_flash_active = false;
        gather_mode_locked = false;
    }

    ~SplitHeadTpState() { destroy(); }
};

std::mutex g_tp_mu;
std::unordered_map<const void*, RegisteredStages> g_tp_stages;
std::unordered_map<const void*, std::unique_ptr<SplitHeadTpState>> g_tp_states;

SplitHeadTpState* find_tp_state(const void* head_key) noexcept {
    if (head_key == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    auto it = g_tp_states.find(head_key);
    return (it != g_tp_states.end()) ? it->second.get() : nullptr;
}

inline cuda::Topk64SampleRowParams make_tp_sample_row_params(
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

inline cuda::Topk64FlashRowParams make_tp_flash_row_params(
    const strata::kernels::SamplerParams& sp, uint64_t counter, bool flash_env) noexcept {
    cuda::Topk64FlashRowParams fp{};
    fp.seed = sp.seed;
    fp.counter = counter;
    fp.domain_salt = kSplitHeadFlashDomainSalt;
    const bool is_greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1;
    if (is_greedy || !flash_env) {
        fp.mode = 0u;
        fp.inv_temp = 0.0f;
    } else {
        fp.mode = 1u;
        fp.inv_temp = 1.0f / sp.temperature;
    }
    return fp;
}

bool begin_peer_stage_diamond(SplitHeadTpState* st, cudaStream_t cs0, bool& started) noexcept {
    if (started) return true;
    {
        const strata::core::OnDevice onm(st->plan.master_device);
        if (cudaEventRecord(st->ev_stage_start, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    for (int s = 0; s < st->plan.master_idx; ++s) {
        const strata::core::OnDevice onp(st->shards[s].spec.device);
        if (cudaStreamWaitEvent(st->shards[s].stream, st->ev_stage_start, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    started = true;
    return true;
}

bool sync_all_peers_stage_to_master(SplitHeadTpState* st, cudaStream_t cs0) noexcept {
    const int n_peers = st->plan.n_shards - 1;
    for (int s = 0; s < n_peers; ++s) {
        auto& sh = st->shards[s];
        const strata::core::OnDevice onp(sh.spec.device);
        if (cudaEventRecord(sh.ev_stage_done, sh.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const strata::core::OnDevice onm(st->plan.master_device);
    for (int s = 0; s < n_peers; ++s) {
        if (cudaStreamWaitEvent(cs0, st->shards[s].ev_stage_done, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool sync_tp_stream_if_not_ready(int dev, cudaStream_t cs) noexcept {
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

bool stage_tp_graph_sample_rows_async(SplitHeadTpState* st, int T,
                                      const cuda::Topk64SampleRowParams* rows,
                                      bool any_active, cudaStream_t cs0) noexcept {
    if (st == nullptr || st->d_sample_params == nullptr || cs0 == nullptr || T < 1 || T > kTpMaxT) {
        return false;
    }
    const int sidx = st->samp_buf_idx;
    st->samp_buf_idx ^= 1;
    auto* const pinned = st->h_sample_params[sidx];
    for (int t = 0; t < T; ++t) pinned[t] = rows[t];
    for (int t = T; t < kTpMaxT; ++t) pinned[t] = bm64_make_skip_sample_row_params();
    const size_t bytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64SampleRowParams);
    const strata::core::OnDevice onm(st->plan.master_device);
    if (cudaMemcpyAsync(st->d_sample_params, pinned, bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        st->graph_sample_armed = false;
        return false;
    }
    st->graph_sample_armed = true;
    st->last_graph_sample_active = any_active;
    return true;
}

bool clear_tp_graph_sample_params(SplitHeadTpState* st, cudaStream_t cs0) noexcept {
    if (st == nullptr) return true;
    st->graph_sample_armed = false;
    if (!st->last_graph_sample_active || st->d_sample_params == nullptr || cs0 == nullptr) return true;
    const int sidx = st->samp_buf_idx;
    st->samp_buf_idx ^= 1;
    auto* const pinned = st->h_sample_params[sidx];
    std::fill_n(pinned, kTpMaxT, bm64_make_skip_sample_row_params());
    const size_t bytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64SampleRowParams);
    const strata::core::OnDevice onm(st->plan.master_device);
    (void) cudaMemcpyAsync(st->d_sample_params, pinned, bytes, cudaMemcpyHostToDevice, cs0);
    st->last_graph_sample_active = false;
    return true;
}

bool clear_tp_staged_tables(SplitHeadTpState* st, cudaStream_t cs0) noexcept {
    if (st == nullptr) return false;
    (void) clear_tp_graph_sample_params(st, cs0);
    const int m_idx = st->plan.master_idx;
    bool peer_touched = false;
    bool diamond_started = false;
    const bool any_clear = st->last_pen_active || (st->last_gmask_active && st->use_gmask_alloc) || st->last_flash_active;
    if (any_clear && !begin_peer_stage_diamond(st, cs0, diamond_started)) return false;
    bool all_ok = true;
    if (st->last_pen_active) {
        bool ok = true;
        {
            const strata::core::OnDevice onm(st->plan.master_device);
            if (cudaMemsetAsync(st->shards[m_idx].d_pen_table, 0, 16, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_pen_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (ok) st->last_pen_active = false;
        else all_ok = false;
    }
    if (st->last_gmask_active && st->use_gmask_alloc) {
        bool ok = true;
        {
            const strata::core::OnDevice onm(st->plan.master_device);
            if (cudaMemsetAsync(st->shards[m_idx].d_gmask_table, 0, 16, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_gmask_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (ok) st->last_gmask_active = false;
        else all_ok = false;
    }
    if (st->last_flash_active) {
        bool ok = true;
        const size_t fbytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64FlashRowParams);
        {
            const strata::core::OnDevice onm(st->plan.master_device);
            if (cudaMemsetAsync(st->shards[m_idx].d_flash_params, 0, fbytes, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_flash_params, 0, fbytes, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (ok) st->last_flash_active = false;
        else all_ok = false;
    }
    if (peer_touched) {
        if (!sync_all_peers_stage_to_master(st, cs0)) all_ok = false;
    }
    return all_ok;
}

// Upload strictly each shard's `[vocab_offset >> 5 .. (vocab_offset + vocab_rows) >> 5)` active rows
// of XGrammar-2 bitmasks into each shard's 128B-padded slab (1/M PCIe H2D traffic per peer).
bool stage_tp_gmask_rows(SplitHeadTpState* st, int n_rows,
                         const uint32_t* const* row_srcs, uint32_t copy_words,
                         cudaStream_t cs0, bool& peer_touched, bool& diamond_started) noexcept {
    if (st == nullptr || !st->use_gmask_alloc || copy_words == 0u) return false;
    const int n_shards = st->plan.n_shards;
    const int m_idx = st->plan.master_idx;
    const int bidx = st->gmask_buf_idx;
    st->gmask_buf_idx ^= 1;

    uint32_t* const h_slab = st->h_gmask_slab[bidx];
    const size_t stride_w = static_cast<size_t>(st->vocab_stride_words);
    const size_t copy_bytes = static_cast<size_t>(copy_words) * sizeof(uint32_t);
    const size_t pitch_bytes = stride_w * sizeof(uint32_t);

    for (int s = 0; s < n_shards; ++s) {
        std::memset(st->h_gmask_table[s][bidx], 0, sizeof(cuda::Topk64GrammarMaskTable));
        st->h_gmask_table[s][bidx]->mask_words = copy_words;
    }

    int active_count = 0;
    for (int r = 0; r < n_rows; ++r) {
        const uint32_t* src_row = (row_srcs != nullptr) ? row_srcs[r] : nullptr;
        if (src_row == nullptr) continue;
        std::memcpy(h_slab + static_cast<size_t>(r) * stride_w, src_row, copy_bytes);
        for (int s = 0; s < n_shards; ++s) {
            pack_bm64_grammar_row_mask(
                *st->h_gmask_table[s][bidx], r, Bm64GrammarPhase::kPostThinkMask,
                st->shards[s].d_gmask_slab + static_cast<size_t>(r) * stride_w, copy_words);
        }
        ++active_count;
    }

    if (active_count == 0) {
        if (st->last_gmask_active) {
            if (!begin_peer_stage_diamond(st, cs0, diamond_started)) return false;
            {
                const strata::core::OnDevice onm(st->plan.master_device);
                if (cudaMemsetAsync(st->shards[m_idx].d_gmask_table, 0, 16, cs0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
            for (int s = 0; s < m_idx; ++s) {
                const strata::core::OnDevice onp(st->shards[s].spec.device);
                if (cudaMemsetAsync(st->shards[s].d_gmask_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                peer_touched = true;
            }
            st->last_gmask_active = false;
        }
        return true;
    }

    auto upload_shard_runs = [&](int s, cudaStream_t stream) -> bool {
        const auto& sp = st->shards[s].spec;
        const uint32_t w_lo = std::min(copy_words, static_cast<uint32_t>(sp.vocab_offset >> 5));
        const uint32_t w_hi = std::min(copy_words, static_cast<uint32_t>((sp.vocab_offset + sp.vocab_rows + 31) >> 5));
        const uint32_t w_cnt = (w_hi > w_lo) ? (w_hi - w_lo) : 0u;
        const size_t width_bytes = static_cast<size_t>(w_cnt) * sizeof(uint32_t);
        if (width_bytes > 0u) {
            int r = 0;
            while (r < n_rows) {
                if (row_srcs[r] == nullptr) { ++r; continue; }
                const int r0 = r;
                while (r < n_rows && row_srcs[r] != nullptr) ++r;
                const int run_len = r - r0;
                uint32_t* dst = st->shards[s].d_gmask_slab + static_cast<size_t>(r0) * stride_w + w_lo;
                const uint32_t* src = h_slab + static_cast<size_t>(r0) * stride_w + w_lo;
                const cudaError_t ce = (run_len == 1)
                                           ? cudaMemcpyAsync(dst, src, width_bytes, cudaMemcpyHostToDevice, stream)
                                           : cudaMemcpy2DAsync(dst, pitch_bytes, src, pitch_bytes, width_bytes,
                                                               static_cast<size_t>(run_len), cudaMemcpyHostToDevice, stream);
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        if (cudaMemcpyAsync(st->shards[s].d_gmask_table, st->h_gmask_table[s][bidx],
                            sizeof(cuda::Topk64GrammarMaskTable), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };

    if (!begin_peer_stage_diamond(st, cs0, diamond_started)) return false;
    {
        const strata::core::OnDevice onm(st->plan.master_device);
        if (!upload_shard_runs(m_idx, cs0)) return false;
    }
    for (int s = 0; s < m_idx; ++s) {
        const strata::core::OnDevice onp(st->shards[s].spec.device);
        if (!upload_shard_runs(s, st->shards[s].stream)) return false;
        peer_touched = true;
    }
    st->last_gmask_active = true;
    return true;
}

bool stage_tp_flash_params(SplitHeadTpState* st, int T, const cuda::Topk64FlashRowParams* rows,
                           cudaStream_t cs0, bool& peer_touched, bool& diamond_started) noexcept {
    if (st == nullptr || T < 1 || T > kTpMaxT) return false;
    if (!begin_peer_stage_diamond(st, cs0, diamond_started)) return false;
    const int fidx = st->flash_buf_idx;
    st->flash_buf_idx ^= 1;
    auto* const pinned = st->h_flash_params[fidx];
    const size_t bytes = static_cast<size_t>(T) * sizeof(cuda::Topk64FlashRowParams);
    std::memcpy(pinned, rows, bytes);

    const int m_idx = st->plan.master_idx;
    {
        const strata::core::OnDevice onm(st->plan.master_device);
        if (cudaMemcpyAsync(st->shards[m_idx].d_flash_params, pinned, bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    for (int s = 0; s < m_idx; ++s) {
        const strata::core::OnDevice onp(st->shards[s].spec.device);
        if (cudaMemcpyAsync(st->shards[s].d_flash_params, pinned, bytes, cudaMemcpyHostToDevice, st->shards[s].stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        peer_touched = true;
    }
    st->last_flash_active = true;
    return true;
}

bool launch_tp_gpu_sample_rows(SplitHeadTpState* st, int T, int n_vocab,
                               const cuda::Topk64SampleRowParams* h_rows,
                               int32_t* m_out, cudaStream_t cs0) noexcept {
    if (st == nullptr || m_out == nullptr || cs0 == nullptr || T < 1 || T > kTpMaxT) return false;
    const int sidx = st->samp_buf_idx;
    st->samp_buf_idx ^= 1;
    auto* const pinned = st->h_sample_params[sidx];
    const size_t bytes = static_cast<size_t>(T) * sizeof(cuda::Topk64SampleRowParams);
    std::memcpy(pinned, h_rows, bytes);

    const strata::core::OnDevice onm(st->plan.master_device);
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

bool ensure_shard_mat_buf(SplitHeadTpShardRuntime& sh, int want_t) noexcept {
    if (sh.d_mat_logits != nullptr && sh.mat_cap_t >= want_t) return true;
    const strata::core::OnDevice on(sh.spec.device);
    if (sh.d_mat_logits != nullptr) {
        (void) cudaFree(sh.d_mat_logits);
        sh.d_mat_logits = nullptr;
        sh.mat_cap_t = 0;
    }
    const size_t bytes = static_cast<size_t>(want_t) * static_cast<size_t>(sh.spec.vocab_rows) * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void**>(&sh.d_mat_logits), bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    sh.mat_cap_t = want_t;
    return true;
}

}  // namespace

void native_head_register_tp_stages_agx(const void* head_key, const int* stage_devs, int n_stages) noexcept {
    if (head_key == nullptr || stage_devs == nullptr || n_stages < 2) return;
    RegisteredStages rs{};
    rs.n_stages = std::min(n_stages, 8);
    for (int i = 0; i < rs.n_stages; ++i) rs.devs[i] = stage_devs[i];
    std::lock_guard<std::mutex> lk(g_tp_mu);
    g_tp_stages[head_key] = rs;
}

bool native_head_tp_is_active_agx(const void* head_key) noexcept {
    return find_tp_state(head_key) != nullptr;
}

bool native_head_tp_flash_active_agx(const void* head_key) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    return st != nullptr && st->flash_sampling_enabled;
}

void native_head_tp_on_unload_agx(const void* head_key) noexcept {
    if (head_key == nullptr) return;
    std::unique_ptr<SplitHeadTpState> victim;
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        g_tp_stages.erase(head_key);
        auto it = g_tp_states.find(head_key);
        if (it != g_tp_states.end()) {
            victim = std::move(it->second);
            g_tp_states.erase(it);
        }
    }
    if (victim) victim->destroy();
}

bool native_head_try_load_tp_agx(const void* head_key, int dev0, bool ask_host, int ggml_type,
                                 const void* raw_weights, uint64_t full_bytes, int64_t n_in, int64_t n_out,
                                 void*& weights_out, void*& scratch_out, void*& peer_weights_out,
                                 int& device_out, int& peer_device_out,
                                 int& split_rows0_out, int& split_rows1_out, int& max_split_t_out,
                                 uint64_t& bytes_out, int& n_in_out, int& n_out_out, int& type_out,
                                 std::string& err) noexcept {
    (void) err;
    const auto& ef = env();
    if (!ef.split_head_tp4 || head_key == nullptr || ask_host || dev0 < 0 || raw_weights == nullptr) {
        return false;
    }
    if (!(ggml_type == 8 || ggml_type == 13 || ggml_type == 14)) return false;
    if (ggml_type == 14 && strata::kernels::native_q6_k_packed_enabled()) return false;
    if (ggml_type == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60"))) return false;
    if (n_in <= 0 || (n_in % 256) != 0 || n_out < 128 || (n_out % 64) != 0) return false;
    if (std::max<int>(strata::kernels::kVerifyLongT, strata::kernels::kVerifyMaxT) > kTpMaxT) {
        std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP4=1 declined (window max T > %d)\n", kTpMaxT);
        return false;
    }

    RegisteredStages rs{};
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        auto it = g_tp_stages.find(head_key);
        if (it == g_tp_stages.end() || it->second.n_stages < 2) return false;
        rs = it->second;
    }

    uint64_t free_bytes[8]{};
    for (int s = 0; s < rs.n_stages; ++s) {
        const strata::core::OnDevice on(rs.devs[s]);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
            free_bytes[s] = static_cast<uint64_t>(fb);
        } else {
            (void) cudaGetLastError();
            free_bytes[s] = 0u;
        }
    }

    const uint64_t row_b = full_bytes / static_cast<uint64_t>(n_out);
    const TpHeadTopologyPlan plan = plan_split_head_tp_topology(
        rs.devs, free_bytes, rs.n_stages, dev0, static_cast<int>(n_out), row_b,
        kTpPeerScratchEstimateBytes, ef.split_head_tp4_mask, ef.split_head_tp4_mask_set,
        ef.split_head_tp4_rows, ef.split_head_tp4_min_free_mib);
    if (!plan.active) {
        std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP4=1 declined (%s); falling back\n",
                     plan.decline_reason.c_str());
        return false;
    }

    auto st = std::make_unique<SplitHeadTpState>();
    st->head_key = head_key;
    st->plan = plan;
    {
        const DevicePolicy pol = device_policy_agx(plan.master_device);
        if (pol.spin_wait_timeout_ms > 0) {
            const uint64_t cap_ns = static_cast<uint64_t>(pol.spin_wait_timeout_ms) * 1000000ull;
            if (st->watchdog_timeout_ns > cap_ns) st->watchdog_timeout_ns = cap_ns;
        }
    }
    st->ggml_type = ggml_type;
    st->n_in = static_cast<int>(n_in);
    st->n_out = static_cast<int>(n_out);
    st->row_bytes = row_b;
    st->q8_row_bytes = static_cast<size_t>(strata::kernels::native_q8_1_bytes(static_cast<int>(n_in), 1));
    st->vocab_words = static_cast<uint32_t>((n_out + 31) / 32);
    st->vocab_stride_words = bm64_bitmask_stride_words(static_cast<int>(n_out));
    st->flash_sampling_enabled = ef.split_head_flash_sampling || ef.split_head_flash_spec_verify;
    st->use_gmask_alloc = ef.split_head_bm64_grammar_mask;
    st->sync_mode = parse_tp4_sync_mode(ef.split_head_tp4_sync_mode);
    st->active_gather_mode = st->flash_sampling_enabled
                                 ? TpHeadGatherMode::kFlashSample_16B
                                 : TpHeadGatherMode::kTopk64_576B;
    const bool want_planar = ef.split_head_planar_q6k &&
                             !strata::kernels::native_q6_k_packed_enabled() &&
                             planar_q6k_geometry_supported(ggml_type, st->n_in, st->n_out);

    const int n_shards = plan.n_shards;
    const int m_idx = plan.master_idx;
    const auto* raw_u8 = static_cast<const uint8_t*>(raw_weights);
    bool ok = true;

    // 1. Probe per-peer P2P + allocate & upload every shard on its own device.
    for (int s = 0; s < n_shards && ok; ++s) {
        auto& sh = st->shards[s];
        sh.spec = plan.shards[s];
        sh.is_master = (s == m_idx);
        const int dev = sh.spec.device;
        const strata::core::OnDevice on(dev);

        if (!cuda::split_head_bm64_topk64_prepare(ggml_type, st->n_in, sh.spec.vocab_rows, kTpMaxT)) {
            ok = false;
            break;
        }
        if (!sh.is_master) {
            ScopedCaptureRelaxed relax;
            const bool p2p_ok = partial_p2p_try_enable(plan.master_device, dev, "split-head-tp");
            int p_mp = 0, p_pm = 0;
            if (p2p_ok) {
                (void) cudaDeviceCanAccessPeer(&p_mp, plan.master_device, dev);
                (void) cudaDeviceCanAccessPeer(&p_pm, dev, plan.master_device);
            }
            sh.p2p_direct = p2p_ok && (p_mp != 0) && (p_pm != 0);
            if (!sh.p2p_direct) st->any_host_bounce = true;

            ok = cudaStreamCreateWithFlags(&sh.stream, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&sh.ev_done, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&sh.ev_stage_done, cudaEventDisableTiming) == cudaSuccess &&
                 cudaMalloc(&sh.d_xq, static_cast<size_t>(kTpMaxT) * st->q8_row_bytes) == cudaSuccess;
            if (ok && !sh.p2p_direct) {
                ok = cudaHostAlloc(reinterpret_cast<void**>(&sh.h_pkt576),
                                   static_cast<size_t>(kTpMaxT) * sizeof(cuda::TpHeadTopk64Packet576B),
                                   cudaHostAllocPortable) == cudaSuccess &&
                     cudaHostAlloc(reinterpret_cast<void**>(&sh.h_pkt16),
                                   static_cast<size_t>(kTpMaxT) * sizeof(cuda::TpHeadFlashPacket16B),
                                   cudaHostAllocPortable) == cudaSuccess;
            }
        }
        if (!ok) break;

        const size_t cand_bytes = static_cast<size_t>(kTpMaxT) * static_cast<size_t>(sh.spec.nb_blocks) *
                                  static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(int2);
        const size_t nf_bytes = static_cast<size_t>(kTpMaxT) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks) * sizeof(uint32_t);
        const size_t pkt576_bytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::TpHeadTopk64Packet576B);
        const size_t pkt16_bytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::TpHeadFlashPacket16B);

        ok = cudaMalloc(&sh.weights, static_cast<size_t>(sh.spec.weight_bytes)) == cudaSuccess &&
             cudaMemcpy(sh.weights, raw_u8 + static_cast<uint64_t>(sh.spec.vocab_offset) * row_b,
                        static_cast<size_t>(sh.spec.weight_bytes), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMalloc(&sh.d_cand, cand_bytes) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&sh.d_nf), nf_bytes) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&sh.d_pkt576), pkt576_bytes) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&sh.d_pkt16), pkt16_bytes) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&sh.d_pen_table), sizeof(cuda::Topk64PenaltyTable)) == cudaSuccess &&
             cudaMemset(sh.d_pen_table, 0, sizeof(cuda::Topk64PenaltyTable)) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&sh.d_flash_params),
                        static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64FlashRowParams)) == cudaSuccess &&
             cudaMemset(sh.d_flash_params, 0, static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64FlashRowParams)) == cudaSuccess;

        if (ok && st->use_gmask_alloc) {
            const size_t slab_bytes = static_cast<size_t>(kTpMaxT) * static_cast<size_t>(st->vocab_stride_words) * sizeof(uint32_t);
            ok = cudaMalloc(reinterpret_cast<void**>(&sh.d_gmask_table), sizeof(cuda::Topk64GrammarMaskTable)) == cudaSuccess &&
                 cudaMemset(sh.d_gmask_table, 0, sizeof(cuda::Topk64GrammarMaskTable)) == cudaSuccess &&
                 cudaMalloc(reinterpret_cast<void**>(&sh.d_gmask_slab), slab_bytes) == cudaSuccess &&
                 cudaMemset(sh.d_gmask_slab, 0, slab_bytes) == cudaSuccess;
            for (int b = 0; b < 2 && ok; ++b) {
                ok = cudaHostAlloc(reinterpret_cast<void**>(&st->h_gmask_table[s][b]),
                                   sizeof(cuda::Topk64GrammarMaskTable), cudaHostAllocPortable) == cudaSuccess;
                if (ok) std::memset(st->h_gmask_table[s][b], 0, sizeof(cuda::Topk64GrammarMaskTable));
            }
        }
        if (ok && want_planar) {
            if (cuda::split_head_planar_q6k_alloc_scratch(sh.planar_scratch, dev, st->n_in, sh.spec.vocab_rows, kTpMaxT) &&
                cuda::split_head_planar_q6k_repack_inplace(sh.weights, st->n_in, sh.spec.vocab_rows,
                                                           sh.planar_scratch.d_has_nonfinite_w, nullptr)) {
                sh.is_planar_q6k = true;
            } else {
                ok = false;
            }
        }
    }
    if (ok && want_planar) {
        st->planar_q6k_active = true;
    }

    // 2. Allocate master-device RX buffers, events, Top-64 outputs, and coherent pinned host staging.
    void* master_scratch = nullptr;
    if (ok) {
        const strata::core::OnDevice onm(plan.master_device);
        const size_t pkt576_bytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::TpHeadTopk64Packet576B);
        const size_t pkt16_bytes = static_cast<size_t>(kTpMaxT) * sizeof(cuda::TpHeadFlashPacket16B);
        ok = cudaMalloc(&master_scratch, st->q8_row_bytes) == cudaSuccess &&
             cudaMalloc(&st->d_saved_xq, static_cast<size_t>(kTpMaxT) * st->q8_row_bytes) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&st->d_pen_overflow), sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(st->d_pen_overflow, 0, sizeof(uint32_t)) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&st->d_topk_ids),
                        static_cast<size_t>(kTpMaxT) * static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(int32_t)) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&st->d_topk_vals),
                        static_cast<size_t>(kTpMaxT) * static_cast<size_t>(cuda::kTopk64MaxK) * sizeof(float)) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&st->d_all_masked),
                        static_cast<size_t>(kTpMaxT) * sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(st->d_all_masked, 0, static_cast<size_t>(kTpMaxT) * sizeof(uint32_t)) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&st->d_sample_params),
                        static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64SampleRowParams)) == cudaSuccess &&
             cudaEventCreateWithFlags(&st->ev_xq_ready, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&st->ev_stage_start, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&st->ev_stage_pen, cudaEventDisableTiming) == cudaSuccess;

        for (int s = 0; s < m_idx && ok; ++s) {
            ok = cudaMalloc(reinterpret_cast<void**>(&st->d_rx_pkt576[s]), pkt576_bytes) == cudaSuccess &&
                 cudaMalloc(reinterpret_cast<void**>(&st->d_rx_pkt16[s]), pkt16_bytes) == cudaSuccess;
        }
        if (ok) {
            cuda::Topk64SampleRowParams init_skip[kTpMaxT];
            std::fill_n(init_skip, kTpMaxT, bm64_make_skip_sample_row_params());
            ok = cudaMemcpy(st->d_sample_params, init_skip,
                            static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64SampleRowParams),
                            cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (ok) {
            st->d_rx_pkt576[m_idx] = st->shards[m_idx].d_pkt576;
            st->d_rx_pkt16[m_idx] = st->shards[m_idx].d_pkt16;
        }
        if (ok && st->any_host_bounce) {
            ok = cudaHostAlloc(&st->h_xq_bounce, static_cast<size_t>(kTpMaxT) * st->q8_row_bytes,
                               cudaHostAllocPortable) == cudaSuccess;
        }
        // Optional fenced Write-Combined host payload + separate coherent NON-WC flags for non-P2P peers.
        if (ok && st->any_host_bounce && ef.split_head_tp2_wc_bridge) {
            bool wc_ok = true;
            wc_ok = cudaHostAlloc(&st->h_xq_wc, static_cast<size_t>(kTpMaxT) * st->q8_row_bytes,
                                  cudaHostAllocWriteCombined | cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostGetDevicePointer(&st->d_xq_wc, st->h_xq_wc, 0) == cudaSuccess &&
                    cudaHostAlloc(reinterpret_cast<void**>(&st->h_wc_flags), sizeof(SplitHeadWcFlagsHost),
                                  cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostGetDevicePointer(reinterpret_cast<void**>(&st->d_wc_flags), st->h_wc_flags, 0) == cudaSuccess &&
                    cudaMalloc(reinterpret_cast<void**>(&st->d_wc_bcast_tx_epoch), sizeof(uint32_t)) == cudaSuccess &&
                    cudaMemset(st->d_wc_bcast_tx_epoch, 0, sizeof(uint32_t)) == cudaSuccess;
            if (wc_ok) {
                std::memset(static_cast<void*>(st->h_wc_flags), 0, sizeof(SplitHeadWcFlagsHost));
            }
            for (int s = 0; s < m_idx && wc_ok; ++s) {
                auto& sh = st->shards[s];
                if (sh.p2p_direct) continue;
                wc_ok = cudaMalloc(reinterpret_cast<void**>(&st->d_wc_gather_rx_epoch[s]), sizeof(uint32_t)) == cudaSuccess &&
                        cudaMemset(st->d_wc_gather_rx_epoch[s], 0, sizeof(uint32_t)) == cudaSuccess;
                if (wc_ok) {
                    const strata::core::OnDevice onp(sh.spec.device);
                    wc_ok = cudaHostAlloc(&sh.h_pkt576_wc, pkt576_bytes,
                                          cudaHostAllocWriteCombined | cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                            cudaHostGetDevicePointer(&sh.d_pkt576_wc, sh.h_pkt576_wc, 0) == cudaSuccess &&
                            cudaHostAlloc(&sh.h_pkt16_wc, pkt16_bytes,
                                          cudaHostAllocWriteCombined | cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                            cudaHostGetDevicePointer(&sh.d_pkt16_wc, sh.h_pkt16_wc, 0) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&sh.d_wc_tx_epoch), sizeof(uint32_t)) == cudaSuccess &&
                            cudaMemset(sh.d_wc_tx_epoch, 0, sizeof(uint32_t)) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&sh.d_wc_rx_epoch), sizeof(uint32_t)) == cudaSuccess &&
                            cudaMemset(sh.d_wc_rx_epoch, 0, sizeof(uint32_t)) == cudaSuccess;
                }
            }
            if (wc_ok) {
                st->wc_bridge_active = true;
            } else {
                (void) cudaGetLastError();
                st->wc_bridge_active = false;
                std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1 init failed; falling back to coherent host bounce\n");
            }
        }
        // Optional BAR1-P2P device-resident semaphore / LL transport (`STRATA_SPLIT_HEAD_TP4_SYNC_MODE=sem|ll`).
        if (ok && st->sync_mode != Tp4SyncMode::kGraphEvents && !st->any_host_bounce) {
            bool sem_ok = cudaHostAlloc(reinterpret_cast<void**>(&st->h_p2p_ctrl), sizeof(Bar1P2pHostCtrl),
                                        cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                          cudaHostGetDevicePointer(reinterpret_cast<void**>(&st->d_p2p_ctrl), st->h_p2p_ctrl, 0) == cudaSuccess &&
                          cudaMalloc(reinterpret_cast<void**>(&st->d_master_bcast_epoch), sizeof(uint32_t)) == cudaSuccess &&
                          cudaMemset(st->d_master_bcast_epoch, 0, sizeof(uint32_t)) == cudaSuccess &&
                          cudaMalloc(reinterpret_cast<void**>(&st->d_master_gather_epoch), sizeof(uint32_t)) == cudaSuccess &&
                          cudaMemset(st->d_master_gather_epoch, 0, sizeof(uint32_t)) == cudaSuccess &&
                          cudaMalloc(reinterpret_cast<void**>(&st->d_master_cta_ctr), sizeof(uint32_t)) == cudaSuccess &&
                          cudaMemset(st->d_master_cta_ctr, 0, sizeof(uint32_t)) == cudaSuccess;
            if (sem_ok) {
                std::memset(static_cast<void*>(st->h_p2p_ctrl), 0, sizeof(Bar1P2pHostCtrl));
            }
            for (int s = 0; s < m_idx && sem_ok; ++s) {
                auto& sh = st->shards[s];
                sem_ok = cudaMalloc(reinterpret_cast<void**>(&sh.d_master_gather_sem), sizeof(uint32_t)) == cudaSuccess &&
                         cudaMemset(sh.d_master_gather_sem, 0, sizeof(uint32_t)) == cudaSuccess &&
                         cudaMalloc(&sh.d_master_flash_ll, static_cast<size_t>(kTpMaxT) * 4u * sizeof(uint2)) == cudaSuccess &&
                         cudaMemset(sh.d_master_flash_ll, 0, static_cast<size_t>(kTpMaxT) * 4u * sizeof(uint2)) == cudaSuccess;
                if (sem_ok) {
                    const strata::core::OnDevice onp(sh.spec.device);
                    sem_ok = cudaMalloc(reinterpret_cast<void**>(&sh.d_peer_bcast_sem), sizeof(uint32_t)) == cudaSuccess &&
                             cudaMemset(sh.d_peer_bcast_sem, 0, sizeof(uint32_t)) == cudaSuccess &&
                             cudaMalloc(reinterpret_cast<void**>(&sh.d_peer_bcast_epoch), sizeof(uint32_t)) == cudaSuccess &&
                             cudaMemset(sh.d_peer_bcast_epoch, 0, sizeof(uint32_t)) == cudaSuccess &&
                             cudaMalloc(reinterpret_cast<void**>(&sh.d_peer_gather_epoch), sizeof(uint32_t)) == cudaSuccess &&
                             cudaMemset(sh.d_peer_gather_epoch, 0, sizeof(uint32_t)) == cudaSuccess &&
                             cudaMalloc(reinterpret_cast<void**>(&sh.d_peer_cta_ctr), sizeof(uint32_t)) == cudaSuccess &&
                             cudaMemset(sh.d_peer_cta_ctr, 0, sizeof(uint32_t)) == cudaSuccess;
                }
            }
            if (sem_ok && n_shards >= 3) {
                bool r_ok = true;
                const int relay_dev = st->shards[0].spec.device;
                for (int s = 1; s < m_idx && r_ok; ++s) {
                    const int dst_dev = st->shards[s].spec.device;
                    ScopedCaptureRelaxed relax;
                    const bool pe = partial_p2p_try_enable(relay_dev, dst_dev, "split-head-tp-relay");
                    int can_rd = 0;
                    if (pe) (void) cudaDeviceCanAccessPeer(&can_rd, relay_dev, dst_dev);
                    r_ok = pe && (can_rd != 0);
                }
                st->relay_p2p_ok = r_ok;
            }
            if (sem_ok) {
                st->sem_transport_active = true;
            } else {
                (void) cudaGetLastError();
                st->sem_transport_active = false;
                st->sync_mode = Tp4SyncMode::kGraphEvents;
                std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP4_SYNC_MODE init failed; falling back to events\n");
            }
        } else if (ok && st->sync_mode != Tp4SyncMode::kGraphEvents && st->any_host_bounce) {
            std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP4_SYNC_MODE=%s requires direct BAR1-P2P; using %s\n",
                         tp4_sync_mode_name(st->sync_mode),
                         st->wc_bridge_active ? "wc-bridge" : "events");
            st->sync_mode = Tp4SyncMode::kGraphEvents;
        }
        if (ok) {
            ok = cudaHostAlloc(reinterpret_cast<void**>(&st->h_pen_overflow), sizeof(uint32_t), cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc(reinterpret_cast<void**>(&st->h_all_masked), static_cast<size_t>(kTpMaxT) * sizeof(uint32_t), cudaHostAllocPortable) == cudaSuccess;
            if (ok) {
                *st->h_pen_overflow = 0u;
                std::memset(st->h_all_masked, 0, static_cast<size_t>(kTpMaxT) * sizeof(uint32_t));
            }
        }
        for (int b = 0; b < 2 && ok; ++b) {
            ok = cudaHostAlloc(reinterpret_cast<void**>(&st->h_pen_table[b]),
                               sizeof(cuda::Topk64PenaltyTable), cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc(reinterpret_cast<void**>(&st->h_sample_params[b]),
                               static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64SampleRowParams), cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc(reinterpret_cast<void**>(&st->h_flash_params[b]),
                               static_cast<size_t>(kTpMaxT) * sizeof(cuda::Topk64FlashRowParams), cudaHostAllocPortable) == cudaSuccess;
            if (ok) {
                std::memset(st->h_pen_table[b], 0, sizeof(cuda::Topk64PenaltyTable));
                std::fill_n(st->h_sample_params[b], kTpMaxT, cuda::Topk64SampleRowParams{});
                std::fill_n(st->h_flash_params[b], kTpMaxT, cuda::Topk64FlashRowParams{});
            }
            if (ok && st->use_gmask_alloc) {
                const size_t slab_bytes = static_cast<size_t>(kTpMaxT) * static_cast<size_t>(st->vocab_stride_words) * sizeof(uint32_t);
                ok = cudaHostAlloc(reinterpret_cast<void**>(&st->h_gmask_slab[b]), slab_bytes, cudaHostAllocPortable) == cudaSuccess;
                if (ok) std::memset(st->h_gmask_slab[b], 0, slab_bytes);
            }
        }
        if (ok && ef.entropy_draft_budget) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&st->h_ent_p1),
                              static_cast<size_t>(kTpMaxT) * 2u * sizeof(float),
                              cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&st->m_ent_p1), st->h_ent_p1, 0) == cudaSuccess) {
                std::memset(st->h_ent_p1, 0, static_cast<size_t>(kTpMaxT) * 2u * sizeof(float));
                entropy_draft_bind_head_top64_agx(st->h_ent_p1, kTpMaxT);
            } else {
                (void) cudaGetLastError();
                if (st->h_ent_p1) { (void) cudaFreeHost(st->h_ent_p1); st->h_ent_p1 = nullptr; }
                st->m_ent_p1 = nullptr;
            }
        }
    }

    // Synchronize legacy stream 0 on every shard device before exposing buffers to non-blocking streams.
    for (int s = 0; s < n_shards && ok; ++s) {
        const strata::core::OnDevice on(st->shards[s].spec.device);
        ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    }

#ifdef STRATA_TP4_HEAD_EPILOGUE_BCAST_ABI
    if (ok) {
        Tp4HeadEpilogueBcastBinding b{};
        b.owner_key      = head_key;
        b.master_device  = plan.master_device;
        b.max_t          = kTpMaxT;
        b.q8_row_bytes   = static_cast<int>(st->q8_row_bytes);
        b.d_saved_xq     = st->d_saved_xq;
        b.n_peers        = m_idx;
        b.all_p2p_direct = !st->any_host_bounce;
        b.sync_mode      = st->sem_transport_active ? Tp4SyncMode::kBar1LocalSem : Tp4SyncMode::kGraphEvents;
        b.ev_xq_ready    = st->ev_xq_ready;
        b.d_done_cnt     = st->d_master_cta_ctr;
        b.d_bcast_epoch  = st->d_master_bcast_epoch;
        int n_sem = 0;
        for (int s = 0; s < m_idx && s < 3; ++s) {
            b.peer_d_xq[s] = st->shards[s].p2p_direct ? st->shards[s].d_xq : nullptr;
            if (st->sem_transport_active && st->shards[s].p2p_direct && st->shards[s].d_peer_bcast_sem != nullptr) {
                b.peer_bcast_sem[n_sem++] = st->shards[s].d_peer_bcast_sem;
            }
        }
        b.n_sem = st->sem_transport_active ? n_sem : 0;
        tp4_head_bind_epilogue_bcast_agx(b);
        st->epilogue_bcast_bound = true;
    }
#endif

    if (!ok) {
        (void) cudaGetLastError();
        if (master_scratch) {
            const strata::core::OnDevice onm(plan.master_device);
            (void) cudaFree(master_scratch);
        }
        // Master shard weight was allocated by us and not yet handed to NativeHead: free it cleanly.
        if (st->shards[m_idx].weights) {
            const strata::core::OnDevice onm(plan.master_device);
            (void) cudaFree(st->shards[m_idx].weights);
            st->shards[m_idx].weights = nullptr;
        }
        st->destroy();
        std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP4=1 allocation failed; falling back to single-GPU head\n");
        return false;
    }

    // Hand master shard weight + scratch ownership to NativeHead; set peer_weights_ to non-owning alias
    // of shard[0] and peer_device_ = -1 so is_split() == true and NativeHead::unload() never double-frees.
    weights_out = st->shards[m_idx].weights;
    scratch_out = master_scratch;
    peer_weights_out = st->shards[0].weights;
    device_out = plan.master_device;
    peer_device_out = -1;
    split_rows0_out = st->shards[m_idx].spec.vocab_rows;
    split_rows1_out = static_cast<int>(n_out) - split_rows0_out;
    max_split_t_out = kTpMaxT;
    bytes_out = full_bytes;
    n_in_out = static_cast<int>(n_in);
    n_out_out = static_cast<int>(n_out);
    type_out = ggml_type;

    std::fprintf(stderr, "strata-agx: STRATA_SPLIT_HEAD_TP4=1: %d-way vocab-sharded head (mask=0x%x, mode=%s, flash=%d, planar=%d, wc=%d, sync=%s):",
                 n_shards, plan.mask_used,
                 st->flash_sampling_enabled ? "FlashSample-16B" : "Topk64-576B",
                 st->flash_sampling_enabled ? 1 : 0,
                 st->planar_q6k_active ? 1 : 0,
                 st->wc_bridge_active ? 1 : 0,
                 st->sem_transport_active ? tp4_sync_mode_name(st->sync_mode) : "events");
    for (int s = 0; s < n_shards; ++s) {
        const auto& sh = st->shards[s];
        std::fprintf(stderr, " GPU%d[%d..%d %d rows %.1f MiB%s]",
                     sh.spec.device, sh.spec.vocab_offset, sh.spec.vocab_offset + sh.spec.vocab_rows,
                     sh.spec.vocab_rows, static_cast<double>(sh.spec.weight_bytes) / 1048576.0,
                     sh.is_master ? " master" : (sh.p2p_direct ? " P2P" : " bounce"));
    }
    std::fprintf(stderr, "\n");

    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        g_tp_states[head_key] = std::move(st);
    }
    return true;
}

int native_head_try_run_tp_agx(const void* head_key, const float* mixed, void* scratch,
                               float* logits, void* stream, std::string& err) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr) {
        return native_head_single_planar_try_run_agx(head_key, mixed, scratch, logits, stream, err);
    }
    if (mixed == nullptr || scratch == nullptr || logits == nullptr || stream == nullptr) {
        err = "native head tp run: invalid arguments";
        return -1;
    }
    auto cs0 = static_cast<cudaStream_t>(stream);
    const int m_idx = st->plan.master_idx;

    try {
        const strata::core::OnDevice onm(st->plan.master_device);
        strata::kernels::native_quantize_q8_1(mixed, scratch, st->n_in, 1, cs0);
        if (st->any_host_bounce) {
            if (cudaMemcpyAsync(st->h_xq_bounce, scratch, st->q8_row_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
                err = "native head tp run: xq bounce copy failed";
                return -1;
            }
        }
        if (cudaEventRecord(st->ev_xq_ready, cs0) != cudaSuccess) {
            err = "native head tp run: ev_xq_ready failed";
            return -1;
        }
        // Launch peers FIRST while master computes concurrently.
        for (int s = 0; s < m_idx; ++s) {
            auto& sh = st->shards[s];
            if (!ensure_shard_mat_buf(sh, 1)) {
                err = "native head tp run: peer logits buffer allocation failed";
                return -1;
            }
            const strata::core::OnDevice onp(sh.spec.device);
            if (cudaStreamWaitEvent(sh.stream, st->ev_xq_ready, 0) != cudaSuccess) {
                err = "native head tp run: peer wait failed";
                return -1;
            }
            const cudaError_t xce = sh.p2p_direct
                                        ? cudaMemcpyPeerAsync(sh.d_xq, sh.spec.device, scratch, st->plan.master_device,
                                                              st->q8_row_bytes, sh.stream)
                                        : cudaMemcpyAsync(sh.d_xq, st->h_xq_bounce, st->q8_row_bytes,
                                                          cudaMemcpyHostToDevice, sh.stream);
            if (xce != cudaSuccess) {
                err = "native head tp run: peer xq copy failed";
                return -1;
            }
            if (sh.is_planar_q6k) {
                if (!cuda::split_head_planar_q6k_materialize_logits(sh.weights, sh.d_xq, sh.d_mat_logits,
                                                                    st->n_in, sh.spec.vocab_rows, 1, sh.stream)) {
                    err = "native head tp run: peer planar q6k logits failed";
                    return -1;
                }
            } else {
                strata::kernels::native_mmvq(st->ggml_type, sh.weights, sh.d_xq, sh.d_mat_logits,
                                             st->n_in, sh.spec.vocab_rows, 1, sh.stream);
            }
            if (sh.p2p_direct) {
                if (cudaMemcpyPeerAsync(logits + sh.spec.vocab_offset, st->plan.master_device,
                                        sh.d_mat_logits, sh.spec.device,
                                        static_cast<size_t>(sh.spec.vocab_rows) * sizeof(float), sh.stream) != cudaSuccess) {
                    err = "native head tp run: peer logits copy failed";
                    return -1;
                }
            }
            if (cudaEventRecord(sh.ev_done, sh.stream) != cudaSuccess) {
                err = "native head tp run: peer ev_done failed";
                return -1;
            }
        }
        // Master shard runs concurrently.
        if (st->shards[m_idx].is_planar_q6k) {
            if (!cuda::split_head_planar_q6k_materialize_logits(
                    st->shards[m_idx].weights, scratch, logits + st->shards[m_idx].spec.vocab_offset,
                    st->n_in, st->shards[m_idx].spec.vocab_rows, 1, cs0)) {
                err = "native head tp run: master planar q6k logits failed";
                return -1;
            }
        } else {
            strata::kernels::native_mmvq(st->ggml_type, st->shards[m_idx].weights, scratch,
                                         logits + st->shards[m_idx].spec.vocab_offset,
                                         st->n_in, st->shards[m_idx].spec.vocab_rows, 1, cs0);
        }
        for (int s = 0; s < m_idx; ++s) {
            auto& sh = st->shards[s];
            if (cudaStreamWaitEvent(cs0, sh.ev_done, 0) != cudaSuccess) {
                err = "native head tp run: master wait failed";
                return -1;
            }
            if (!sh.p2p_direct) {
                std::vector<float> tmp(static_cast<size_t>(sh.spec.vocab_rows));
                {
                    const strata::core::OnDevice onp(sh.spec.device);
                    if (cudaStreamSynchronize(sh.stream) != cudaSuccess ||
                        cudaMemcpy(tmp.data(), sh.d_mat_logits, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "native head tp run: host bounce logits D2H failed";
                        return -1;
                    }
                }
                if (cudaMemcpyAsync(logits + sh.spec.vocab_offset, tmp.data(), tmp.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, cs0) != cudaSuccess ||
                    cudaStreamSynchronize(cs0) != cudaSuccess) {
                    err = "native head tp run: host bounce logits H2D failed";
                    return -1;
                }
            }
        }
    } catch (const std::exception& e) {
        err = std::string("native head tp run: ") + e.what();
        return -1;
    }
    return 1;
}

int native_head_try_gather_rows_tp_agx(const void* head_key, const int32_t* vocab_host, int64_t n_rows,
                                       int dst_dev, uint8_t* dst, std::string& err) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr) {
        return native_head_single_planar_try_gather_rows_agx(head_key, vocab_host, n_rows, dst_dev, dst, err);
    }
    if (vocab_host == nullptr || n_rows <= 0 || dst == nullptr || dst_dev < 0) {
        err = "native head tp gather_rows: invalid arguments";
        return -1;
    }

    const int n_shards = st->plan.n_shards;
    const size_t rb = static_cast<size_t>(st->row_bytes);
    std::vector<int32_t> local_ids[kSplitHeadTpMaxShards];
    std::vector<int64_t> out_pos[kSplitHeadTpMaxShards];
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t id = vocab_host[i];
        if (id < 0 || id >= st->n_out) {
            err = "native head tp gather_rows: vocabulary id out of range";
            return -1;
        }
        int owner = -1;
        for (int s = 0; s < n_shards; ++s) {
            const auto& sp = st->shards[s].spec;
            if (id >= sp.vocab_offset && id < sp.vocab_offset + sp.vocab_rows) {
                owner = s;
                break;
            }
        }
        if (owner < 0) {
            err = "native head tp gather_rows: token id has no owning shard";
            return -1;
        }
        local_ids[owner].push_back(id - st->shards[owner].spec.vocab_offset);
        out_pos[owner].push_back(i);
    }

    std::vector<uint8_t> h_dst(static_cast<size_t>(n_rows) * rb);
    for (int s = 0; s < n_shards; ++s) {
        if (local_ids[s].empty()) continue;
        const auto& sh = st->shards[s];
        const strata::core::OnDevice on(sh.spec.device);
        int32_t* dv = nullptr;
        uint8_t* tmp = nullptr;
        const size_t bytes = local_ids[s].size() * rb;
        if (cudaMalloc(reinterpret_cast<void**>(&dv), local_ids[s].size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&tmp), bytes) != cudaSuccess) {
            if (dv) (void) cudaFree(dv);
            if (tmp) (void) cudaFree(tmp);
            (void) cudaGetLastError();
            err = "native head tp gather_rows: device temporary allocation failed";
            return -1;
        }
        std::vector<uint8_t> h_tmp(bytes);
        bool ok = cudaMemcpy(dv, local_ids[s].data(), local_ids[s].size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok) {
            if (sh.is_planar_q6k) {
                ok = cuda::split_head_planar_q6k_gather_rows(
                    sh.weights, st->n_in, sh.spec.vocab_rows, dv, static_cast<int64_t>(local_ids[s].size()), tmp, nullptr);
            } else {
                strata::kernels::gather_rows(static_cast<const uint8_t*>(sh.weights), static_cast<int64_t>(rb),
                                             dv, static_cast<int64_t>(local_ids[s].size()), tmp, nullptr);
            }
            ok = ok && cudaDeviceSynchronize() == cudaSuccess &&
                 cudaMemcpy(h_tmp.data(), tmp, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        (void) cudaFree(dv);
        (void) cudaFree(tmp);
        if (!ok) {
            (void) cudaGetLastError();
            err = "native head tp gather_rows: shard gather failed";
            return -1;
        }
        for (size_t k = 0; k < local_ids[s].size(); ++k) {
            std::memcpy(h_dst.data() + static_cast<size_t>(out_pos[s][k]) * rb, h_tmp.data() + k * rb, rb);
        }
    }
    // Synchronize legacy stream 0 on every shard device before exposing buffers to non-blocking streams.
    for (int s = 0; s < n_shards; ++s) {
        const strata::core::OnDevice on(st->shards[s].spec.device);
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "native head tp gather_rows: shard stream sync failed";
            return -1;
        }
    }

    const strata::core::OnDevice on_dst(dst_dev);
    if (cudaMemcpy(dst, h_dst.data(), h_dst.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head tp gather_rows: destination upload failed";
        return -1;
    }
    return 1;
}

bool native_head_tp_try_split_agx(const void* head_key, int ggml_type, int n_in, int n_out,
                                  const void* xq, int h0, int HT,
                                  int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || xq == nullptr || m_out_row == nullptr || stream0 == nullptr ||
        h0 < 0 || HT < 1 || (h0 + HT) > kTpMaxT) {
        return false;
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const int n_shards = st->plan.n_shards;
    const int m_idx = st->plan.master_idx;
    const size_t q8_bytes = st->q8_row_bytes * static_cast<size_t>(HT);

    const bool use_flash = st->flash_sampling_enabled;
    st->active_gather_mode = use_flash ? TpHeadGatherMode::kFlashSample_16B : TpHeadGatherMode::kTopk64_576B;
    st->gather_mode_locked = true;

    const strata::core::OnDevice onm(st->plan.master_device);
    bool epi_saved_xq_done = false;
    bool epi_all_peers_done = false;
    bool epi_ev_recorded = false;
    uint32_t epi_peer_mask = 0u;
    Tp4SyncMode epi_sync_mode = Tp4SyncMode::kGraphEvents;
#ifdef STRATA_TP4_HEAD_EPILOGUE_BCAST_ABI
    if (st->epilogue_bcast_bound) {
        Tp4HeadEpilogueBcastConsumed epi{};
        if (tp4_head_consume_epilogue_bcast_done_agx(st->plan.master_device, cs0, xq, h0, HT, &epi, head_key)) {
            epi_saved_xq_done  = epi.saved_xq_done;
            epi_all_peers_done = epi.all_peers_done;
            epi_ev_recorded    = epi.ev_xq_ready_recorded;
            epi_peer_mask      = epi.peer_written_mask;
            epi_sync_mode      = epi.sync_mode;
        }
    }
#endif

    if (!epi_saved_xq_done) {
        if (cudaMemcpyAsync(static_cast<uint8_t*>(st->d_saved_xq) + static_cast<size_t>(h0) * st->q8_row_bytes,
                            xq, q8_bytes, cudaMemcpyDeviceToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
    }

    const bool use_gmask = env().split_head_bm64_grammar_mask && st->use_gmask_alloc;
    const bool use_sem_transport = st->sem_transport_active && !st->any_host_bounce;
    const bool use_wc_bridge = !use_sem_transport && st->wc_bridge_active && st->any_host_bounce;

    auto run_shard_head = [&](SplitHeadTpShardRuntime& sh, const void* shard_xq, cudaStream_t stream) -> bool {
        const cuda::Topk64GrammarMaskTable* gm = use_gmask ? sh.d_gmask_table : nullptr;
        if (sh.is_planar_q6k) {
            if (use_flash) {
                return cuda::split_head_planar_q6k_screen_flash16(
                    sh.weights, shard_xq, sh.planar_scratch, sh.d_pkt16 + h0,
                    n_in, sh.spec.vocab_rows, sh.spec.vocab_offset, HT, stream, n_out,
                    sh.d_flash_params, h0, sh.d_pen_table, gm);
            }
            return cuda::split_head_planar_q6k_screen_topk64(
                sh.weights, shard_xq, sh.planar_scratch, sh.d_pkt576 + h0,
                n_in, sh.spec.vocab_rows, sh.spec.vocab_offset, HT, stream, n_out,
                sh.d_pen_table, h0, gm);
        }
        if (use_flash) {
            return cuda::split_head_bm64_flash_sample_mmvq(
                ggml_type, sh.weights, shard_xq, sh.d_pkt16 + h0, n_in, sh.spec.vocab_rows,
                sh.spec.vocab_offset, HT, stream, n_out, sh.d_flash_params, h0, sh.d_pen_table, gm);
        }
        auto* cand_off = static_cast<int2*>(sh.d_cand) +
                         static_cast<size_t>(h0) * static_cast<size_t>(sh.spec.nb_blocks) * static_cast<size_t>(cuda::kTopk64MaxK);
        uint32_t* nf_off = (m_nf_row != nullptr)
                               ? (sh.d_nf + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks))
                               : nullptr;
        return cuda::split_head_bm64_topk64_mmvq(
                   ggml_type, sh.weights, shard_xq, cand_off, nf_off, n_in, sh.spec.vocab_rows,
                   sh.spec.vocab_offset, HT, cuda::kTopk64MaxK, stream, n_out,
                   sh.d_pen_table, h0, gm) &&
               cuda::split_head_tp_local_premerge_topk64(cand_off, nf_off, sh.spec.nb_blocks, HT, n_out,
                                                         sh.d_pkt576 + h0, stream);
    };

    if (use_sem_transport) {
        // Device-resident monotonic semaphore / zero-fence LL BAR1-P2P path (`STRATA_SPLIT_HEAD_TP4_SYNC_MODE=sem|ll`).
        // Respect the producer's actual epilogue sync_mode: if epilogue fell back to kGraphEvents (`n_sem == 0`),
        // wait via ev_xq_ready instead of deadlocking on d_peer_bcast_sem while still running gplan on sem|ll.
        const bool epi_bcast_ok = epi_all_peers_done &&
                                  (epi_sync_mode == Tp4SyncMode::kBar1LocalSem || epi_ev_recorded);
        const bool epi_bcast_via_events = epi_bcast_ok && (epi_sync_mode == Tp4SyncMode::kGraphEvents);

        if (!epi_ev_recorded) {
            if (cudaEventRecord(st->ev_xq_ready, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }

        Tp4HeadTransportPlan tplan{};
        tplan.master_device         = st->plan.master_device;
        tplan.n_shards              = n_shards;
        tplan.master_shard_idx      = m_idx;
        tplan.relay_shard_idx       = (!epi_bcast_ok && n_shards >= 3 && HT >= 16 && st->relay_p2p_ok) ? 0 : -1;
        tplan.max_t                 = kTpMaxT;
        tplan.q8_row_bytes          = static_cast<int>(st->q8_row_bytes);
        tplan.sync_mode             = epi_bcast_via_events ? Tp4SyncMode::kGraphEvents : Tp4SyncMode::kBar1LocalSem;
        tplan.gather_mode           = use_flash ? Tp4HeadGatherMode::kFlashSample_16B : Tp4HeadGatherMode::kTopk64_576B;
        tplan.d_master_bcast_epoch  = st->d_master_bcast_epoch;
        tplan.d_master_gather_epoch = st->d_master_gather_epoch;
        tplan.d_master_cta_ctr      = st->d_master_cta_ctr;
        // Relay counter & epoch MUST live in relay GPU (`shards[0]`) local VRAM (zero remote BAR1 atomics).
        tplan.d_relay_cta_ctr       = st->shards[0].d_peer_cta_ctr;
        tplan.d_relay_epoch         = st->shards[0].d_peer_bcast_epoch;
        tplan.m_ctrl                = st->d_p2p_ctrl;
        tplan.timeout_ns            = st->watchdog_timeout_ns;

        for (int s = 0; s < n_shards; ++s) {
            auto& sh = st->shards[s];
            auto& sd = tplan.shards[s];
            sd.device              = sh.spec.device;
            sd.vocab_offset        = sh.spec.vocab_offset;
            sd.vocab_rows          = sh.spec.vocab_rows;
            sd.p2p_direct          = sh.is_master ? true : sh.p2p_direct;
            sd.use_relay_hop       = (!sh.is_master && tplan.relay_shard_idx >= 0 && s != tplan.relay_shard_idx);
            sd.d_xq                = sh.d_xq;
            sd.d_flash_local       = reinterpret_cast<Tp4FlashSampleRow*>(sh.d_pkt16);
            sd.d_master_flash      = reinterpret_cast<Tp4FlashSampleRow*>(st->d_rx_pkt16[s]);
            sd.d_master_flash_ll   = sh.d_master_flash_ll;
            sd.d_peer_bcast_sem    = sh.d_peer_bcast_sem;
            sd.d_peer_bcast_epoch  = sh.d_peer_bcast_epoch;
            sd.d_peer_gather_epoch = sh.d_peer_gather_epoch;
            sd.d_master_gather_sem = sh.d_master_gather_sem;
            sd.d_peer_cta_ctr      = sh.d_peer_cta_ctr;
            sd.ev_bcast_ready      = st->ev_xq_ready;
            sd.ev_gather_ready     = sh.ev_done;
        }

        if (!epi_bcast_ok) {
            if (!cuda::tp4_head_bcast_q8_bar1_agx(tplan, st->d_saved_xq, h0, HT, cs0)) {
                st->last_zero_dram = false;
                return false;
            }
        }

        Tp4HeadTransportPlan gplan = tplan;
        gplan.sync_mode = (st->sync_mode == Tp4SyncMode::kLlUint2Flash && use_flash)
                              ? Tp4SyncMode::kLlUint2Flash
                              : Tp4SyncMode::kBar1LocalSem;

        // Launch peers FIRST (relay shard 0 executes before downstream peers 1..m_idx-1).
        for (int s = 0; s < m_idx; ++s) {
            auto& sh = st->shards[s];
            const strata::core::OnDevice onp(sh.spec.device);
            if (cudaStreamWaitEvent(sh.stream, st->ev_xq_ready, 0) != cudaSuccess ||
                !cuda::tp4_head_peer_wait_bcast_agx(tplan, s, h0, HT, sh.stream)) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
            if (!epi_bcast_ok && tplan.relay_shard_idx == s) {
                if (!cuda::tp4_head_relay_bcast_bar1_agx(tplan, h0, HT, sh.stream)) {
                    st->last_zero_dram = false;
                    return false;
                }
            }
            uint8_t* const peer_xq_off = static_cast<uint8_t*>(sh.d_xq) + static_cast<size_t>(h0) * st->q8_row_bytes;
            bool pok = run_shard_head(sh, peer_xq_off, sh.stream);
            if (pok) {
                if (use_flash) {
                    pok = cuda::tp4_head_push_gather_bar1_agx(gplan, s, h0, HT, sh.stream);
                } else {
                    pok = cuda::split_head_wc_push_u4_agx(
                        sh.d_pkt576 + h0, st->d_rx_pkt576[s] + h0,
                        static_cast<size_t>(HT) * sizeof(cuda::TpHeadTopk64Packet576B),
                        sh.d_peer_gather_epoch, sh.d_master_gather_sem, nullptr, nullptr, sh.stream);
                }
            }
            if (!pok || cudaEventRecord(sh.ev_done, sh.stream) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }

        // Master shard runs concurrently on cs0.
        if (!run_shard_head(st->shards[m_idx], xq, cs0) ||
            !cuda::tp4_head_master_wait_peers_agx(gplan, h0, HT, cs0)) {
            st->last_zero_dram = false;
            return false;
        }

        uint32_t* const d_allm = st->d_all_masked + h0;
        bool merged = false;
        if (use_flash) {
            merged = cuda::split_head_tp_merge_flash16_0ulp(
                st->d_rx_pkt16[0] + h0,
                (n_shards >= 2) ? (st->d_rx_pkt16[1] + h0) : nullptr,
                (n_shards >= 3) ? (st->d_rx_pkt16[2] + h0) : nullptr,
                (n_shards >= 4) ? (st->d_rx_pkt16[3] + h0) : nullptr,
                n_shards, HT, n_out, m_out_row, m_nf_row, d_allm, cs0, /*fallback_token=*/0);
        } else {
            float* const ent_dst = (env().entropy_draft_budget && st->m_ent_p1 != nullptr)
                                       ? (st->m_ent_p1 + static_cast<size_t>(h0) * 2u)
                                       : nullptr;
            merged = cuda::split_head_tp_merge_topk64_4way_0ulp(
                st->d_rx_pkt576[0] + h0,
                (n_shards >= 2) ? (st->d_rx_pkt576[1] + h0) : nullptr,
                (n_shards >= 3) ? (st->d_rx_pkt576[2] + h0) : nullptr,
                (n_shards >= 4) ? (st->d_rx_pkt576[3] + h0) : nullptr,
                n_shards, HT, cuda::kTopk64MaxK, n_out,
                st->d_topk_ids + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
                st->d_topk_vals + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
                m_out_row, m_nf_row, cs0, ent_dst, d_allm);
            if (merged && bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), /*use_flash=*/false,
                                                        st->d_sample_params != nullptr &&
                                                        st->d_topk_ids != nullptr && st->d_topk_vals != nullptr)) {
                // Mirror the kGraphEvents/WC path so graph-fused stochastic sampling runs under
                // sem|ll transport instead of silently leaving m_out_row at greedy argmax.
                merged = cuda::split_head_topk64_sample_gpu(
                    st->d_topk_ids + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
                    st->d_topk_vals + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
                    d_allm, HT, cuda::kTopk64MaxK, n_out, st->d_sample_params + h0, m_out_row, cs0, /*fallback_token=*/0);
            }
        }
        if (merged) {
            if (cudaMemcpyAsync(st->h_all_masked + h0, d_allm, static_cast<size_t>(HT) * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                merged = false;
            }
        }
        // Close CUDA Graph fork/join cleanly on cs0 (peer events are already satisfied by acquire/LL).
        for (int s = 0; s < m_idx && merged; ++s) {
            if (cudaStreamWaitEvent(cs0, st->shards[s].ev_done, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                merged = false;
            }
        }
        st->last_zero_dram = merged;
        return merged;
    }

    // Standard kGraphEvents + optional fenced Write-Combined host bridge (`STRATA_SPLIT_HEAD_TP2_WC_BRIDGE=1`).
    if (use_wc_bridge) {
        if (!epi_ev_recorded) {
            if (cudaEventRecord(st->ev_xq_ready, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }
        uint32_t* wc_bcast_flags[3] = {nullptr, nullptr, nullptr};
        int n_wc_peers = 0;
        for (int s = 0; s < m_idx && n_wc_peers < 3; ++s) {
            if (!st->shards[s].p2p_direct) {
                wc_bcast_flags[n_wc_peers++] = &st->d_wc_flags->bcast[s].seq;
            }
        }
        if (n_wc_peers > 0) {
            uint8_t* const wc_xq_off = static_cast<uint8_t*>(st->d_xq_wc) + static_cast<size_t>(h0) * st->q8_row_bytes;
            if (!cuda::split_head_wc_push_u4_agx(xq, wc_xq_off, q8_bytes, st->d_wc_bcast_tx_epoch,
                                                 wc_bcast_flags[0], wc_bcast_flags[1], wc_bcast_flags[2], cs0)) {
                st->last_zero_dram = false;
                return false;
            }
        }
    } else {
        if (st->any_host_bounce) {
            if (cudaMemcpyAsync(static_cast<uint8_t*>(st->h_xq_bounce) + static_cast<size_t>(h0) * st->q8_row_bytes,
                                xq, q8_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }
        if (!epi_ev_recorded || st->any_host_bounce) {
            if (cudaEventRecord(st->ev_xq_ready, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }
    }

    const uint8_t* hxq_off = static_cast<const uint8_t*>(st->h_xq_bounce) + static_cast<size_t>(h0) * st->q8_row_bytes;
    uint8_t* const wc_xq_off = use_wc_bridge
                                   ? (static_cast<uint8_t*>(st->d_xq_wc) + static_cast<size_t>(h0) * st->q8_row_bytes)
                                   : nullptr;

    // 1. Narrow post-copy fence + launch ALL peer shards FIRST (guaranteed concurrent overlap).
    for (int s = 0; s < m_idx; ++s) {
        auto& sh = st->shards[s];
        const strata::core::OnDevice onp(sh.spec.device);
        if (cudaStreamWaitEvent(sh.stream, st->ev_xq_ready, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        // One-shot VRAM pull into local peer_xq (never let multi-CTA kernel read mapped host memory).
        uint8_t* const peer_xq_off = static_cast<uint8_t*>(sh.d_xq) + static_cast<size_t>(h0) * st->q8_row_bytes;
        const bool peer_already_pushed = sh.p2p_direct && (epi_all_peers_done || ((epi_peer_mask & (1u << s)) != 0u));
        bool xq_ok = true;
        if (!peer_already_pushed) {
            if (sh.p2p_direct) {
                xq_ok = cudaMemcpyPeerAsync(peer_xq_off, sh.spec.device, xq, st->plan.master_device,
                                            q8_bytes, sh.stream) == cudaSuccess;
            } else if (use_wc_bridge) {
                xq_ok = cuda::split_head_wc_wait_and_pull_u4_agx(
                    wc_xq_off, peer_xq_off, q8_bytes, sh.d_wc_rx_epoch,
                    &st->d_wc_flags->bcast[s].seq, &st->d_wc_flags->abort_flag,
                    &st->d_wc_flags->fault_flag, st->watchdog_timeout_ns, sh.stream);
            } else {
                xq_ok = cudaMemcpyAsync(peer_xq_off, hxq_off, q8_bytes, cudaMemcpyHostToDevice, sh.stream) == cudaSuccess;
            }
        }
        if (!xq_ok) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }

        bool pok = run_shard_head(sh, peer_xq_off, sh.stream);
        if (pok) {
            if (use_flash) {
                auto* dst_local = sh.d_pkt16 + h0;
                const size_t pkt_bytes = static_cast<size_t>(HT) * sizeof(cuda::TpHeadFlashPacket16B);
                if (sh.p2p_direct) {
                    pok = cuda::split_head_tp_push_flash16_bar1(dst_local, st->d_rx_pkt16[s] + h0, HT, sh.stream);
                } else if (use_wc_bridge) {
                    uint8_t* const wc_pkt = static_cast<uint8_t*>(sh.d_pkt16_wc) +
                                            static_cast<size_t>(h0) * sizeof(cuda::TpHeadFlashPacket16B);
                    pok = cuda::split_head_wc_push_u4_agx(
                        dst_local, wc_pkt, pkt_bytes, sh.d_wc_tx_epoch,
                        &st->d_wc_flags->gather[s].seq, nullptr, nullptr, sh.stream);
                } else {
                    pok = cudaMemcpyAsync(sh.h_pkt16 + h0, dst_local, pkt_bytes, cudaMemcpyDeviceToHost, sh.stream) == cudaSuccess;
                }
            } else {
                auto* dst_local = sh.d_pkt576 + h0;
                const size_t pkt_bytes = static_cast<size_t>(HT) * sizeof(cuda::TpHeadTopk64Packet576B);
                if (sh.p2p_direct) {
                    pok = cuda::split_head_tp_push_topk64_576_bar1(dst_local, st->d_rx_pkt576[s] + h0, HT, sh.stream);
                } else if (use_wc_bridge) {
                    uint8_t* const wc_pkt = static_cast<uint8_t*>(sh.d_pkt576_wc) +
                                            static_cast<size_t>(h0) * sizeof(cuda::TpHeadTopk64Packet576B);
                    pok = cuda::split_head_wc_push_u4_agx(
                        dst_local, wc_pkt, pkt_bytes, sh.d_wc_tx_epoch,
                        &st->d_wc_flags->gather[s].seq, nullptr, nullptr, sh.stream);
                } else {
                    pok = cudaMemcpyAsync(sh.h_pkt576 + h0, dst_local, pkt_bytes, cudaMemcpyDeviceToHost, sh.stream) == cudaSuccess;
                }
            }
        }
        if (!pok || cudaEventRecord(sh.ev_done, sh.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
    }

    // 2. Launch master's local shard concurrently on cs0.
    if (!run_shard_head(st->shards[m_idx], xq, cs0)) {
        st->last_zero_dram = false;
        return false;
    }

    // 3. Join peer completion (and pull non-P2P host-bounce / WC packets), then run master merge.
    for (int s = 0; s < m_idx; ++s) {
        auto& sh = st->shards[s];
        if (!sh.p2p_direct && use_wc_bridge) {
            const size_t pkt_bytes = use_flash
                                         ? (static_cast<size_t>(HT) * sizeof(cuda::TpHeadFlashPacket16B))
                                         : (static_cast<size_t>(HT) * sizeof(cuda::TpHeadTopk64Packet576B));
            void* const wc_pkt = use_flash
                                     ? static_cast<void*>(static_cast<uint8_t*>(sh.d_pkt16_wc) +
                                                          static_cast<size_t>(h0) * sizeof(cuda::TpHeadFlashPacket16B))
                                     : static_cast<void*>(static_cast<uint8_t*>(sh.d_pkt576_wc) +
                                                          static_cast<size_t>(h0) * sizeof(cuda::TpHeadTopk64Packet576B));
            void* const rx_dst = use_flash
                                     ? static_cast<void*>(st->d_rx_pkt16[s] + h0)
                                     : static_cast<void*>(st->d_rx_pkt576[s] + h0);
            if (!cuda::split_head_wc_wait_and_pull_u4_agx(
                    wc_pkt, rx_dst, pkt_bytes, st->d_wc_gather_rx_epoch[s],
                    &st->d_wc_flags->gather[s].seq, &st->d_wc_flags->abort_flag,
                    &st->d_wc_flags->fault_flag, st->watchdog_timeout_ns, cs0)) {
                st->last_zero_dram = false;
                return false;
            }
            continue;
        }
        if (cudaStreamWaitEvent(cs0, sh.ev_done, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            st->last_zero_dram = false;
            return false;
        }
        if (!sh.p2p_direct) {
            const cudaError_t bce = use_flash
                                        ? cudaMemcpyAsync(st->d_rx_pkt16[s] + h0, sh.h_pkt16 + h0,
                                                          static_cast<size_t>(HT) * sizeof(cuda::TpHeadFlashPacket16B),
                                                          cudaMemcpyHostToDevice, cs0)
                                        : cudaMemcpyAsync(st->d_rx_pkt576[s] + h0, sh.h_pkt576 + h0,
                                                          static_cast<size_t>(HT) * sizeof(cuda::TpHeadTopk64Packet576B),
                                                          cudaMemcpyHostToDevice, cs0);
            if (bce != cudaSuccess) {
                (void) cudaGetLastError();
                st->last_zero_dram = false;
                return false;
            }
        }
    }

    uint32_t* const d_allm = st->d_all_masked + h0;
    bool merged = false;
    if (use_flash) {
        merged = cuda::split_head_tp_merge_flash16_0ulp(
            st->d_rx_pkt16[0] + h0,
            (n_shards >= 2) ? (st->d_rx_pkt16[1] + h0) : nullptr,
            (n_shards >= 3) ? (st->d_rx_pkt16[2] + h0) : nullptr,
            (n_shards >= 4) ? (st->d_rx_pkt16[3] + h0) : nullptr,
            n_shards, HT, n_out, m_out_row, m_nf_row, d_allm, cs0, /*fallback_token=*/0);
    } else {
        float* const ent_dst = (env().entropy_draft_budget && st->m_ent_p1 != nullptr)
                                   ? (st->m_ent_p1 + static_cast<size_t>(h0) * 2u)
                                   : nullptr;
        merged = cuda::split_head_tp_merge_topk64_4way_0ulp(
            st->d_rx_pkt576[0] + h0,
            (n_shards >= 2) ? (st->d_rx_pkt576[1] + h0) : nullptr,
            (n_shards >= 3) ? (st->d_rx_pkt576[2] + h0) : nullptr,
            (n_shards >= 4) ? (st->d_rx_pkt576[3] + h0) : nullptr,
            n_shards, HT, cuda::kTopk64MaxK, n_out,
            st->d_topk_ids + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
            st->d_topk_vals + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
            m_out_row, m_nf_row, cs0, ent_dst, d_allm);
        if (merged && bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), /*use_flash=*/false,
                                                    st->d_sample_params != nullptr &&
                                                    st->d_topk_ids != nullptr && st->d_topk_vals != nullptr)) {
            merged = cuda::split_head_topk64_sample_gpu(
                st->d_topk_ids + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
                st->d_topk_vals + static_cast<size_t>(h0) * static_cast<size_t>(cuda::kTopk64MaxK),
                d_allm, HT, cuda::kTopk64MaxK, n_out, st->d_sample_params + h0, m_out_row, cs0, /*fallback_token=*/0);
        }
    }
    if (merged) {
        if (cudaMemcpyAsync(st->h_all_masked + h0, d_allm, static_cast<size_t>(HT) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            merged = false;
        }
    }
    // Close CUDA Graph fork/join cleanly on cs0 for WC-bridged peers (already satisfied by acquire flag).
    if (merged && use_wc_bridge) {
        for (int s = 0; s < m_idx; ++s) {
            if (!st->shards[s].p2p_direct && cudaStreamWaitEvent(cs0, st->shards[s].ev_done, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                merged = false;
                break;
            }
        }
    }
    st->last_zero_dram = merged;
    return merged;
}

bool native_head_tp_try_materialize_agx(const void* head_key, int ggml_type, int n_in, int n_out,
                                        float* head_logits_dev0, int T, void* stream0) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || head_logits_dev0 == nullptr || stream0 == nullptr ||
        T < 1 || T > kTpMaxT || !st->last_zero_dram) {
        return false;
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const int n_shards = st->plan.n_shards;
    const int m_idx = st->plan.master_idx;
    const strata::core::OnDevice onm(st->plan.master_device);

    for (int s = 0; s < n_shards; ++s) {
        if (!ensure_shard_mat_buf(st->shards[s], kTpMatChunkT)) return false;
    }

    const size_t dst_pitch = static_cast<size_t>(n_out) * sizeof(float);
    for (int m0 = 0; m0 < T; m0 += kTpMatChunkT) {
        const int m_step = std::min(T - m0, kTpMatChunkT);
        const size_t q8_bytes = st->q8_row_bytes * static_cast<size_t>(m_step);
        const uint8_t* xq_src = static_cast<const uint8_t*>(st->d_saved_xq) + static_cast<size_t>(m0) * st->q8_row_bytes;

        if (st->any_host_bounce) {
            if (cudaMemcpyAsync(st->h_xq_bounce, xq_src, q8_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (cudaEventRecord(st->ev_xq_ready, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int s = 0; s < m_idx; ++s) {
            auto& sh = st->shards[s];
            const strata::core::OnDevice onp(sh.spec.device);
            if (cudaStreamWaitEvent(sh.stream, st->ev_xq_ready, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const cudaError_t xce = sh.p2p_direct
                                        ? cudaMemcpyPeerAsync(sh.d_xq, sh.spec.device, xq_src, st->plan.master_device,
                                                              q8_bytes, sh.stream)
                                        : cudaMemcpyAsync(sh.d_xq, st->h_xq_bounce, q8_bytes, cudaMemcpyHostToDevice, sh.stream);
            if (xce != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (sh.is_planar_q6k) {
                if (!cuda::split_head_planar_q6k_materialize_logits(sh.weights, sh.d_xq, sh.d_mat_logits,
                                                                    n_in, sh.spec.vocab_rows, m_step, sh.stream)) {
                    return false;
                }
            } else {
                strata::kernels::native_mmvq(ggml_type, sh.weights, sh.d_xq, sh.d_mat_logits,
                                             n_in, sh.spec.vocab_rows, m_step, sh.stream);
            }
            if (sh.p2p_direct) {
                const size_t src_pitch = static_cast<size_t>(sh.spec.vocab_rows) * sizeof(float);
                float* dst_ptr = head_logits_dev0 + static_cast<size_t>(m0) * static_cast<size_t>(n_out) + sh.spec.vocab_offset;
                if (cudaMemcpy2DAsync(dst_ptr, dst_pitch, sh.d_mat_logits, src_pitch, src_pitch,
                                      static_cast<size_t>(m_step), cudaMemcpyDefault, sh.stream) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
            if (cudaEventRecord(sh.ev_done, sh.stream) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        // Master shard materializes into its local buffer then 2D-scatters into head_logits_dev0.
        {
            auto& msh = st->shards[m_idx];
            if (msh.is_planar_q6k) {
                if (!cuda::split_head_planar_q6k_materialize_logits(msh.weights, xq_src, msh.d_mat_logits,
                                                                    n_in, msh.spec.vocab_rows, m_step, cs0)) {
                    return false;
                }
            } else {
                strata::kernels::native_mmvq(ggml_type, msh.weights, xq_src, msh.d_mat_logits,
                                             n_in, msh.spec.vocab_rows, m_step, cs0);
            }
            const size_t src_pitch = static_cast<size_t>(msh.spec.vocab_rows) * sizeof(float);
            float* dst_ptr = head_logits_dev0 + static_cast<size_t>(m0) * static_cast<size_t>(n_out) + msh.spec.vocab_offset;
            if (cudaMemcpy2DAsync(dst_ptr, dst_pitch, msh.d_mat_logits, src_pitch, src_pitch,
                                  static_cast<size_t>(m_step), cudaMemcpyDeviceToDevice, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        for (int s = 0; s < m_idx; ++s) {
            auto& sh = st->shards[s];
            if (cudaStreamWaitEvent(cs0, sh.ev_done, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!sh.p2p_direct) {
                const size_t row_w = static_cast<size_t>(sh.spec.vocab_rows) * sizeof(float);
                std::vector<float> tmp(static_cast<size_t>(m_step) * static_cast<size_t>(sh.spec.vocab_rows));
                {
                    const strata::core::OnDevice onp(sh.spec.device);
                    if (cudaStreamSynchronize(sh.stream) != cudaSuccess ||
                        cudaMemcpy(tmp.data(), sh.d_mat_logits, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        return false;
                    }
                }
                float* dst_ptr = head_logits_dev0 + static_cast<size_t>(m0) * static_cast<size_t>(n_out) + sh.spec.vocab_offset;
                if (cudaMemcpy2DAsync(dst_ptr, dst_pitch, tmp.data(), row_w, row_w,
                                      static_cast<size_t>(m_step), cudaMemcpyHostToDevice, cs0) != cudaSuccess ||
                    cudaStreamSynchronize(cs0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
    }
    return true;   // Handled completely -> NativeHead::materialize_logits returns immediately.
}

bool native_head_tp_stage_mask_agx(const void* head_key, int T, int n_vocab,
                                   const uint32_t* host_tmask, int64_t tmask_words, int tmask_rows,
                                   const int32_t* d_hist, int hist_len,
                                   const strata::kernels::SamplerParams& sp,
                                   bool need_spec_proposal, void* stream0,
                                   int64_t pos0, bool head_sampling) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || stream0 == nullptr || T < 1 || T > kTpMaxT || n_vocab <= 0) return false;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const int m_idx = st->plan.master_idx;

    const bool gmask_requested = (host_tmask != nullptr && tmask_words > 0 && tmask_rows > 0);
    const bool gmask_unavailable = gmask_requested && (!env().split_head_bm64_grammar_mask || !st->use_gmask_alloc);
    const int n_samp = head_sampling ? T : (gmask_requested ? std::min(tmask_rows, T) : 0);

    const bool eligible = (n_samp == 0)
                              ? true
                              : (st->flash_sampling_enabled
                                     ? split_head_flash_sampling_eligible(sp, /*flash_env_enabled=*/true)
                                     : bm64_sampling_top64_exact_eligible(sp));
    if (need_spec_proposal || gmask_unavailable || !eligible) {
        st->mask_pen_armed = false;
        (void) clear_tp_staged_tables(st, cs0);
        return false;
    }

    const strata::core::OnDevice onm(st->plan.master_device);
    bool peer_touched = false;
    bool diamond_started = false;

    // 1. Stage FlashSampling row params on all shards when FlashSampling mode is active.
    if (st->flash_sampling_enabled) {
        const bool is_stochastic = (n_samp > 0) && !sp.greedy &&
                                   !strata::kernels::sampler_temperature_greedy(sp.temperature) && sp.top_k != 1;
        if (is_stochastic && pos0 < 0) {
            st->mask_pen_armed = false;
            (void) clear_tp_staged_tables(st, cs0);
            return false;
        }
        cuda::Topk64FlashRowParams frows[kTpMaxT]{};
        const uint64_t base_ctr = (pos0 >= 0) ? static_cast<uint64_t>(pos0) : sp.counter;
        for (int t = 0; t < T; ++t) {
            const bool allow_stochastic = (t < n_samp);
            frows[t] = make_tp_flash_row_params(sp, base_ctr + static_cast<uint64_t>(t), allow_stochastic);
            if (!allow_stochastic) {
                frows[t].mode = 0u;
                frows[t].inv_temp = 0.0f;
            } else if (frows[t].mode == 1u && pos0 < 0 && T > 1) {
                st->mask_pen_armed = false;
                (void) clear_tp_staged_tables(st, cs0);
                return false;
            }
        }
        if (!stage_tp_flash_params(st, T, frows, cs0, peer_touched, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
    }

    // 2. Stage penalties across all shards (strictly for [0..n_samp) rows).
    const bool pen_on = (n_samp > 0) && (d_hist != nullptr && hist_len > 0) &&
                        !bm64_penalty_is_noop(sp.penalty_last_n, sp.penalty_repeat, sp.penalty_freq, sp.penalty_present);
    *st->h_pen_overflow = 0u;
    if (pen_on) {
        if (!cuda::split_head_bm64_pack_penalties_device(
                d_hist, hist_len, n_samp, sp.penalty_last_n, sp.penalty_repeat, sp.penalty_freq, sp.penalty_present,
                n_vocab, st->shards[m_idx].d_pen_table, st->d_pen_overflow, cs0) ||
            cudaMemcpyAsync(st->h_pen_overflow, st->d_pen_overflow, sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        const size_t copy_bytes = offsetof(cuda::Topk64PenaltyTable, rows) +
                                  static_cast<size_t>(n_samp) * sizeof(cuda::Topk64PenaltyRow);
        auto* const h_pen_slot = st->h_pen_table[st->pen_buf_idx];
        if (st->any_host_bounce) {
            st->pen_buf_idx ^= 1;
            if (cudaMemcpyAsync(h_pen_slot, st->shards[m_idx].d_pen_table, copy_bytes, cudaMemcpyDeviceToHost, cs0) != cudaSuccess) {
                (void) cudaGetLastError();
                if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
                st->mask_pen_armed = false;
                return false;
            }
        }
        if (cudaEventRecord(st->ev_stage_pen, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        for (int s = 0; s < m_idx; ++s) {
            auto& sh = st->shards[s];
            const strata::core::OnDevice onp(sh.spec.device);
            const cudaError_t pce =
                (cudaStreamWaitEvent(sh.stream, st->ev_stage_pen, 0) == cudaSuccess)
                    ? (sh.p2p_direct
                           ? cudaMemcpyPeerAsync(sh.d_pen_table, sh.spec.device,
                                                 st->shards[m_idx].d_pen_table, st->plan.master_device,
                                                 copy_bytes, sh.stream)
                           : cudaMemcpyAsync(sh.d_pen_table, h_pen_slot, copy_bytes, cudaMemcpyHostToDevice, sh.stream))
                    : cudaErrorUnknown;
            if (pce != cudaSuccess) {
                (void) cudaGetLastError();
                if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
                st->mask_pen_armed = false;
                return false;
            }
            peer_touched = true;
        }
        st->last_pen_active = true;
    } else if (st->last_pen_active) {
        if (!begin_peer_stage_diamond(st, cs0, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        bool ok = true;
        if (cudaMemsetAsync(st->shards[m_idx].d_pen_table, 0, 16, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_pen_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (!ok) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        st->last_pen_active = false;
    }

    // 3. Stage strictly shard-local slices of XGrammar-2 bitmasks.
    if (gmask_requested) {
        const int active_rows = std::min(tmask_rows, T);
        const uint32_t copy_words = static_cast<uint32_t>(std::min<int64_t>(tmask_words, st->vocab_words));
        const uint32_t* row_ptrs[kTpMaxT] = {};
        for (int r = 0; r < active_rows; ++r) row_ptrs[r] = host_tmask + static_cast<int64_t>(r) * tmask_words;
        if (!stage_tp_gmask_rows(st, active_rows, row_ptrs, copy_words, cs0, peer_touched, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
    } else if (st->last_gmask_active && st->use_gmask_alloc) {
        if (!begin_peer_stage_diamond(st, cs0, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        bool ok = true;
        if (cudaMemsetAsync(st->shards[m_idx].d_gmask_table, 0, 16, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_gmask_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (!ok) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        st->last_gmask_active = false;
    }

    if (peer_touched && !sync_all_peers_stage_to_master(st, cs0)) {
        st->mask_pen_armed = false;
        (void) clear_tp_graph_sample_params(st, cs0);
        return false;
    }
    if (bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), st->flash_sampling_enabled,
                                      st->d_sample_params != nullptr)) {
        const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
        const bool want_row_samp = sampled && (n_samp > 0);
        cuda::Topk64SampleRowParams row_p[kTpMaxT]{};
        const uint64_t base_ctr = (pos0 >= 0) ? static_cast<uint64_t>(pos0) : sp.counter;
        for (int t = 0; t < T; ++t) {
            const bool skip = !want_row_samp || (t >= n_samp);
            row_p[t] = make_tp_sample_row_params(sp, base_ctr + static_cast<uint64_t>(t), skip);
        }
        if (!stage_tp_graph_sample_rows_async(st, T, row_p, want_row_samp, cs0)) {
            st->mask_pen_armed = false;
            return false;
        }
    } else {
        (void) clear_tp_graph_sample_params(st, cs0);
    }
    st->mask_pen_armed = true;
    return true;
}

bool native_head_tp_try_finish_mask_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                        bool tmask_on, int tmask_rows,
                                        const strata::kernels::SamplerParams& sp,
                                        bool head_sampling, bool need_spec_proposal,
                                        int32_t* h_out, std::string& err, bool& fatal_err,
                                        int32_t* m_out, void* stream0) noexcept {
    fatal_err = false;
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || need_spec_proposal || h_out == nullptr || T < 1 || T > kTpMaxT || n_vocab <= 0) {
        return false;
    }
    if (!st->last_zero_dram || !st->mask_pen_armed) return false;
    if (tmask_on && (!env().split_head_bm64_grammar_mask || !st->use_gmask_alloc)) return false;
    if (stream0 != nullptr && !sync_tp_stream_if_not_ready(st->plan.master_device, static_cast<cudaStream_t>(stream0))) {
        return false;
    }
    if (st->h_pen_overflow != nullptr && *st->h_pen_overflow != 0u) return false;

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

    // In FlashSampling 16 B/row mode, the exact greedy or Gumbel-Max token is ALREADY written into m_out/h_out.
    if (st->active_gather_mode == TpHeadGatherMode::kFlashSample_16B) {
        if (!head_sampling && !tmask_on) return true;
        return split_head_flash_sampling_eligible(sp, st->flash_sampling_enabled);
    }

    if (!head_sampling && !tmask_on) return true;
    if (!bm64_sampling_top64_exact_eligible(sp)) return false;
    if (st->graph_sample_armed && bm64_graph_sample_enabled_agx()) return true;
    const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
    if (sampled && (head_sampling || tmask_on)) {
        const int n_samp = head_sampling ? T : std::min(tmask_rows > 0 ? tmask_rows : 1, T);
        if (m_out != nullptr && stream0 != nullptr) {
            cuda::Topk64SampleRowParams row_p[kTpMaxT]{};
            for (int t = 0; t < n_samp; ++t) {
                row_p[t] = make_tp_sample_row_params(sp, static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t), false);
            }
            return launch_tp_gpu_sample_rows(st, n_samp, n_vocab, row_p, m_out, static_cast<cudaStream_t>(stream0));
        }
        std::vector<int32_t> tmp_ids(static_cast<size_t>(n_samp) * cuda::kTopk64MaxK);
        std::vector<float> tmp_vals(static_cast<size_t>(n_samp) * cuda::kTopk64MaxK);
        const strata::core::OnDevice onm(st->plan.master_device);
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
    return true;
}

bool native_head_tp_try_finish_pl_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                      const strata::kernels::SamplerParams& sp,
                                      int32_t* m_out, void* stream0) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || m_out == nullptr || stream0 == nullptr || T < 1 || T > kTpMaxT || n_vocab <= 0) {
        return false;
    }
    if (!st->last_zero_dram || !st->mask_pen_armed) return false;
    if (!sync_tp_stream_if_not_ready(st->plan.master_device, static_cast<cudaStream_t>(stream0))) {
        return false;
    }
    if (st->h_pen_overflow != nullptr && *st->h_pen_overflow != 0u) return false;
    if (st->active_gather_mode == TpHeadGatherMode::kFlashSample_16B) {
        return split_head_flash_sampling_eligible(sp, st->flash_sampling_enabled);
    }
    if (!bm64_sampling_top64_exact_eligible(sp)) return false;
    if (st->graph_sample_armed && bm64_graph_sample_enabled_agx()) return true;
    const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
    if (!sampled) return true;
    cuda::Topk64SampleRowParams row_p[kTpMaxT]{};
    for (int t = 0; t < T; ++t) {
        row_p[t] = make_tp_sample_row_params(sp, static_cast<uint64_t>(pos0) + static_cast<uint64_t>(t), false);
    }
    return launch_tp_gpu_sample_rows(st, T, n_vocab, row_p, m_out, static_cast<cudaStream_t>(stream0));
}

bool native_head_tp_stage_batch_agx(const void* head_key, const int* rows, int S,
                                    const int32_t* tokens,
                                    const std::vector<std::vector<int32_t>>& slot_tails,
                                    const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                    int n_vocab, void* stream0,
                                    const uint32_t* const* slot_tmasks,
                                    int64_t slot_tmask_words,
                                    const int64_t* pos_b,
                                    const Bm64BatchSlotMaskView* slot_mask_views) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || stream0 == nullptr || rows == nullptr || S < 1 || S > kTpMaxT ||
        n_vocab <= 0 || slot_sp.empty()) {
        return false;
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const int n_slots = static_cast<int>(slot_sp.size());
    const int m_idx = st->plan.master_idx;

    bool any_ineligible = false;
    bool any_slot_mask = false;
    int64_t resolved_mask_words = 0;
    const uint32_t* row_mask_ptrs[kTpMaxT] = {};
    cuda::Topk64FlashRowParams frows[kTpMaxT]{};
    if (!resolve_bm64_batch_row_masks(rows, S, n_slots, slot_tmasks, slot_tmask_words,
                                      slot_mask_views, row_mask_ptrs, any_slot_mask, resolved_mask_words)) {
        any_ineligible = true;
    }
    for (int t = 0; t < S && !any_ineligible; ++t) {
        const int s = rows[t];
        if (s < 0 || s >= n_slots) { any_ineligible = true; break; }
        const auto& sp = slot_sp[static_cast<size_t>(s)];
        const bool ok_row = st->flash_sampling_enabled
                                ? split_head_flash_sampling_eligible(sp, true)
                                : bm64_sampling_top64_exact_eligible(sp);
        if (!ok_row) { any_ineligible = true; break; }
        if (st->flash_sampling_enabled) {
            const bool is_stoch = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature) && sp.top_k != 1;
            if (is_stoch && (pos_b == nullptr || pos_b[t] < 0)) {
                any_ineligible = true;
                break;
            }
            const uint64_t ctr = (pos_b != nullptr && pos_b[t] >= 0) ? static_cast<uint64_t>(pos_b[t]) : sp.counter;
            frows[t] = make_tp_flash_row_params(sp, ctr, true);
            if (frows[t].mode == 1u && (pos_b == nullptr || pos_b[t] < 0)) {
                any_ineligible = true;
                break;
            }
        }
    }
    if (any_ineligible || (any_slot_mask && (!env().split_head_bm64_grammar_mask || !st->use_gmask_alloc))) {
        st->mask_pen_armed = false;
        (void) clear_tp_staged_tables(st, cs0);
        return false;
    }

    // Pack per-row penalties on CPU BEFORE touching GPU tables so any overflow fails closed cleanly
    // (clearing d_flash_params, d_gmask_table, and d_pen_table together via clear_tp_staged_tables).
    std::vector<Bm64PenaltyParams> p_params(static_cast<size_t>(n_slots));
    std::vector<const int32_t*> tail_ptrs(static_cast<size_t>(n_slots), nullptr);
    std::vector<int64_t> tail_lens(static_cast<size_t>(n_slots), 0);
    for (int s = 0; s < n_slots; ++s) {
        p_params[static_cast<size_t>(s)] = Bm64PenaltyParams{
            slot_sp[static_cast<size_t>(s)].penalty_last_n,
            slot_sp[static_cast<size_t>(s)].penalty_repeat,
            slot_sp[static_cast<size_t>(s)].penalty_freq,
            slot_sp[static_cast<size_t>(s)].penalty_present};
        if (static_cast<size_t>(s) < slot_tails.size() && !slot_tails[static_cast<size_t>(s)].empty()) {
            tail_ptrs[static_cast<size_t>(s)] = slot_tails[static_cast<size_t>(s)].data();
            tail_lens[static_cast<size_t>(s)] = static_cast<int64_t>(slot_tails[static_cast<size_t>(s)].size());
        }
    }
    auto* const h_pen_slot = st->h_pen_table[st->pen_buf_idx];
    st->pen_buf_idx ^= 1;
    *st->h_pen_overflow = 0u;
    if (!pack_bm64_verify_window_penalties(
            S, rows, tokens, n_slots, tail_ptrs.data(), tail_lens.data(), p_params.data(), n_vocab, *h_pen_slot)) {
        st->mask_pen_armed = false;
        (void) clear_tp_staged_tables(st, cs0);
        return false;
    }

    const strata::core::OnDevice onm(st->plan.master_device);
    bool peer_touched = false;
    bool diamond_started = false;

    if (st->flash_sampling_enabled) {
        if (!stage_tp_flash_params(st, S, frows, cs0, peer_touched, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
    }

    if (any_slot_mask) {
        const uint32_t copy_words = static_cast<uint32_t>(std::min<int64_t>(resolved_mask_words, st->vocab_words));
        if (copy_words == 0u || !stage_tp_gmask_rows(st, S, row_mask_ptrs, copy_words, cs0, peer_touched, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
    } else if (st->last_gmask_active && st->use_gmask_alloc) {
        if (!begin_peer_stage_diamond(st, cs0, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        bool ok = true;
        if (cudaMemsetAsync(st->shards[m_idx].d_gmask_table, 0, 16, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_gmask_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (!ok) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        st->last_gmask_active = false;
    }

    if (h_pen_slot->active_mask != 0ull) {
        if (!begin_peer_stage_diamond(st, cs0, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        const size_t copy_bytes = offsetof(cuda::Topk64PenaltyTable, rows) +
                                  static_cast<size_t>(S) * sizeof(cuda::Topk64PenaltyRow);
        if (cudaMemcpyAsync(st->shards[m_idx].d_pen_table, h_pen_slot, copy_bytes, cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemcpyAsync(st->shards[s].d_pen_table, h_pen_slot, copy_bytes,
                                cudaMemcpyHostToDevice, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) sync_all_peers_stage_to_master(st, cs0);
                st->mask_pen_armed = false;
                return false;
            }
            peer_touched = true;
        }
        st->last_pen_active = true;
    } else if (st->last_pen_active) {
        if (!begin_peer_stage_diamond(st, cs0, diamond_started)) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        bool ok = true;
        if (cudaMemsetAsync(st->shards[m_idx].d_pen_table, 0, 16, cs0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
        for (int s = 0; s < m_idx; ++s) {
            const strata::core::OnDevice onp(st->shards[s].spec.device);
            if (cudaMemsetAsync(st->shards[s].d_pen_table, 0, 16, st->shards[s].stream) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
            peer_touched = true;
        }
        if (!ok) {
            if (peer_touched) (void) sync_all_peers_stage_to_master(st, cs0);
            st->mask_pen_armed = false;
            return false;
        }
        st->last_pen_active = false;
    }

    if (peer_touched && !sync_all_peers_stage_to_master(st, cs0)) {
        st->mask_pen_armed = false;
        (void) clear_tp_graph_sample_params(st, cs0);
        return false;
    }
    if (bm64_should_fuse_graph_sample(bm64_graph_sample_enabled_agx(), st->flash_sampling_enabled,
                                      st->d_sample_params != nullptr)) {
        bool any_sampled = false;
        cuda::Topk64SampleRowParams row_p[kTpMaxT]{};
        for (int t = 0; t < S; ++t) {
            const auto& sp = slot_sp[static_cast<size_t>(rows[t])];
            const bool is_greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature);
            if (!is_greedy) any_sampled = true;
            const uint64_t ctr = (pos_b != nullptr && pos_b[t] >= 0) ? static_cast<uint64_t>(pos_b[t]) : sp.counter;
            row_p[t] = make_tp_sample_row_params(sp, ctr, /*skip_row=*/is_greedy);
        }
        if (!stage_tp_graph_sample_rows_async(st, S, row_p, any_sampled, cs0)) {
            st->mask_pen_armed = false;
            return false;
        }
    } else {
        (void) clear_tp_graph_sample_params(st, cs0);
    }
    st->mask_pen_armed = true;
    return true;
}

bool native_head_tp_try_finish_batch_agx(const void* head_key, const int* rows, int S,
                                         const int64_t* pos_b,
                                         const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                         int n_vocab, int32_t* h_out,
                                         int32_t* m_out, void* stream0) noexcept {
    SplitHeadTpState* st = find_tp_state(head_key);
    if (st == nullptr || rows == nullptr || pos_b == nullptr || h_out == nullptr ||
        S < 1 || S > kTpMaxT || n_vocab <= 0 || slot_sp.empty()) {
        return false;
    }
    if (!st->last_zero_dram || !st->mask_pen_armed) return false;
    if (stream0 != nullptr && !sync_tp_stream_if_not_ready(st->plan.master_device, static_cast<cudaStream_t>(stream0))) {
        return false;
    }
    if (st->h_pen_overflow != nullptr && *st->h_pen_overflow != 0u) return false;

    if (st->active_gather_mode == TpHeadGatherMode::kFlashSample_16B) {
        for (int t = 0; t < S; ++t) {
            const int s = rows[t];
            if (s < 0 || static_cast<size_t>(s) >= slot_sp.size()) return false;
            if (!split_head_flash_sampling_eligible(slot_sp[static_cast<size_t>(s)], st->flash_sampling_enabled)) {
                return false;
            }
        }
        return true;   // Exact greedy/Gumbel-Max tokens already in m_out/h_out.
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
    cuda::Topk64SampleRowParams row_p[kTpMaxT]{};
    for (int t = 0; t < S; ++t) {
        const int s = rows[t];
        if (s < 0 || static_cast<size_t>(s) >= slot_sp.size()) return false;
        const auto& sp = slot_sp[static_cast<size_t>(s)];
        if (!bm64_sampling_top64_exact_eligible(sp)) return false;
        const bool is_greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature);
        if (!is_greedy) any_sampled = true;
        row_p[t] = make_tp_sample_row_params(sp, static_cast<uint64_t>(pos_b[t]), is_greedy);
    }
    if (!any_sampled) return true;
    if (m_out != nullptr && stream0 != nullptr) {
        return launch_tp_gpu_sample_rows(st, S, n_vocab, row_p, m_out, static_cast<cudaStream_t>(stream0));
    }

    std::vector<int32_t> tmp_ids(static_cast<size_t>(S) * cuda::kTopk64MaxK);
    std::vector<float> tmp_vals(static_cast<size_t>(S) * cuda::kTopk64MaxK);
    const strata::core::OnDevice onm(st->plan.master_device);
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

}  // namespace strata::agx
