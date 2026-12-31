// src/agx/core/prefill_agx.cpp - Prefill sidecar (DisjointDraftScratch, PP4 micro-chunking,
// BF16 inter-stage prefill handoffs, non-blocking per-stage async checkpoints,
// 40/40 INT8 TC MoE prefill dispatch, multi-stage READ_WIN_MAX_T=0 guard, LoRA prefill delta).

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/sparse_gdn_anchors.hpp"
#include "strata/agx/lora_runtime.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/pf_p2p_pieced_dma_ce.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/agx/sm86_l2_policy.hpp"
#include "strata/agx/sm86_pf_handoff_wc.hpp"
#include "strata/agx/vulcan_vision_tex_dma_ce.hpp"
#include "strata/agx/x570_asymmetric_hop.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/green_ctx.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/prefill/gdn_probe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::agx {
namespace {

constexpr int kPfHandoffPiecesMax = 16;
constexpr int kPfFmtFp32 = 0;       // STRATA_PF_HANDOFF_BF16=0: exact 0-ULP FP32
constexpr int kPfFmtRawBf16 = 1;    // STRATA_PF_HANDOFF_BF16=1: raw 7-bit BF16
constexpr int kPfFmtPow2Fp16 = 2;   // STRATA_PF_HANDOFF_BF16=2: diagnostic pow2-FP16
constexpr size_t kPfFp32MinFreeVramBytes = size_t(600) << 20;  // 600 MiB free VRAM floor for FP32 handoff buffers
constexpr size_t kPfPackedMinFreeVramBytes = size_t(256) << 20;  // 256 MiB free VRAM floor for packed-conveyor CE handoff allocs

inline const char* pf_handoff_fmt_name(int fmt_mode) noexcept {
    if (fmt_mode == kPfFmtRawBf16) return "raw-bf16";
    if (fmt_mode == kPfFmtPow2Fp16) return "pow2-fp16";
    return "fp32-0ulp";
}

inline uint64_t effective_prefill_spin_timeout_ns(int dev) noexcept {
    int64_t ms = prefill_env().bar1_p2p_sem_timeout_ms;
    const char* explicit_env = std::getenv("STRATA_BAR1_P2P_SEM_TIMEOUT_MS");
    if (explicit_env == nullptr || explicit_env[0] == '\0') {
        const DevicePolicy pol = device_policy_agx(dev);
        if (pol.spin_wait_timeout_ms > 0 && ms > pol.spin_wait_timeout_ms) {
            // TDR watchdog active (WDDM/WSL2/display): clamp default spin timeout to 1200 ms
            // (<= 0.60 * 2000 ms stock Windows TdrDelay; NEVER 250 ms).
            ms = pol.spin_wait_timeout_ms;
        }
    }
    return bar1_p2p_timeout_ms_to_ns(ms);
}

inline bool pf_vram_floor_ok(int dev, size_t need_alloc_bytes, size_t floor_bytes) noexcept {
    if (need_alloc_bytes == 0u) return true;
    const strata::core::OnDevice on(dev);
    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return free_b >= need_alloc_bytes + floor_bytes;
}

inline bool pf_fp32_vram_floor_ok(int dev, size_t need_alloc_bytes) noexcept {
    return pf_vram_floor_ok(dev, need_alloc_bytes, kPfFp32MinFreeVramBytes);
}

inline bool pf_packed_vram_floor_ok(int dev, size_t need_alloc_bytes) noexcept {
    return pf_vram_floor_ok(dev, need_alloc_bytes, kPfPackedMinFreeVramBytes);
}

inline bool pf_parse_bool_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

inline bool pf_pp4_async_tail_sync_enabled() noexcept {
    static const bool on = pf_parse_bool_env("STRATA_PF_PP4_ASYNC_TAIL_SYNC");
    return on;
}

inline bool pf_borrow_upstream_hand_enabled() noexcept {
    static const bool on = pf_parse_bool_env("STRATA_PF_BORROW_UPSTREAM_HAND");
    return on;
}

inline bool pf_packed_handoff_ce_enabled() noexcept {
    static const bool on = pf_parse_bool_env("STRATA_PREFILL_PACKED_HANDOFF_CE");
    return on;
}

inline bool pf_packed_handoff_bf16_enabled() noexcept {
    static const bool on = pf_parse_bool_env("STRATA_PREFILL_PACKED_HANDOFF_BF16");
    return on;
}

struct PfPiecedTailTelemetry {
    std::atomic<uint64_t> hits{0u};
    std::atomic<uint64_t> misses{0u};
    std::atomic<uint64_t> no_slot_cnt{0u};
    std::atomic<uint64_t> force_full_cnt{0u};
    std::atomic<uint64_t> zc_cnt{0u};
    std::atomic<uint64_t> not_p2p_cnt{0u};
    std::atomic<uint64_t> not_early_cnt{0u};
    std::atomic<uint32_t> miss_mask{0u};
    std::atomic<uint32_t> force_full_mask{0u};

    static constexpr uint32_t kMissZcPath       = 0x01u;
    static constexpr uint32_t kMissNoPiecedSlot = 0x02u;
    static constexpr uint32_t kMissForceFull    = 0x04u;
    static constexpr uint32_t kMissNextNotP2p   = 0x08u;
    static constexpr uint32_t kMissModeNotEarly = 0x10u;

    void record_hit() noexcept {
        hits.fetch_add(1u, std::memory_order_relaxed);
    }

    void record_miss(uint32_t bits) noexcept {
        misses.fetch_add(1u, std::memory_order_relaxed);
        if (bits != 0u) {
            miss_mask.fetch_or(bits, std::memory_order_relaxed);
            if (bits & kMissZcPath)       zc_cnt.fetch_add(1u, std::memory_order_relaxed);
            if (bits & kMissNoPiecedSlot) no_slot_cnt.fetch_add(1u, std::memory_order_relaxed);
            if (bits & kMissForceFull)    force_full_cnt.fetch_add(1u, std::memory_order_relaxed);
            if (bits & kMissNextNotP2p)   not_p2p_cnt.fetch_add(1u, std::memory_order_relaxed);
            if (bits & kMissModeNotEarly) not_early_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void note_force_mask(uint32_t fmask) noexcept {
        if (fmask != 0u) force_full_mask.fetch_or(fmask, std::memory_order_relaxed);
    }

    void log_summary(const char* where) const noexcept {
        if (!pf_pp4_async_tail_sync_enabled()) return;
        const uint64_t h = hits.load(std::memory_order_relaxed);
        const uint64_t m = misses.load(std::memory_order_relaxed);
        const uint32_t mask = miss_mask.load(std::memory_order_relaxed);
        const uint32_t fmask = force_full_mask.load(std::memory_order_relaxed);
        if (h == 0u && m == 0u && mask == 0u && fmask == 0u) return;
        std::fprintf(stderr,
                     "strata-agx prefill: PP4 async tail sync stats (%s): "
                     "pieced_tail_hits=%llu pieced_tail_misses=%llu "
                     "no_slot_cnt=%llu force_full_cnt=%llu "
                     "miss_mask=0x%02x (zc=%llu no_slot=%llu force_full=%llu not_p2p=%llu not_early=%llu) "
                     "force_full_mask=0x%03x (pt=%u kv=%u exp=%u tap=%u n_gt_c=%u ple=%u mrope=%u on_chunk=%u on_mchunk=%u ckpt=%u)\n",
                     where,
                     static_cast<unsigned long long>(h),
                     static_cast<unsigned long long>(m),
                     static_cast<unsigned long long>(no_slot_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(force_full_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned>(mask),
                     static_cast<unsigned long long>(zc_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(no_slot_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(force_full_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(not_p2p_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(not_early_cnt.load(std::memory_order_relaxed)),
                     static_cast<unsigned>(fmask),
                     (fmask & 0x001u) ? 1u : 0u,
                     (fmask & 0x002u) ? 1u : 0u,
                     (fmask & 0x004u) ? 1u : 0u,
                     (fmask & 0x008u) ? 1u : 0u,
                     (fmask & 0x010u) ? 1u : 0u,
                     (fmask & 0x020u) ? 1u : 0u,
                     (fmask & 0x040u) ? 1u : 0u,
                     (fmask & 0x080u) ? 1u : 0u,
                     (fmask & 0x100u) ? 1u : 0u,
                     (fmask & 0x200u) ? 1u : 0u);
        std::fflush(stderr);
    }

    ~PfPiecedTailTelemetry() noexcept {
        log_summary("exit");
    }
};

inline PfPiecedTailTelemetry& pf_pieced_tail_telemetry() noexcept {
    static PfPiecedTailTelemetry tel;
    return tel;
}

inline void pf_handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) noexcept {
    r0 = (T * i) / P;
    nr = (T * (i + 1)) / P - r0;
}

class AsyncCkptWorker {
public:
    AsyncCkptWorker() = default;
    ~AsyncCkptWorker() { stop(); }
    AsyncCkptWorker(const AsyncCkptWorker&) = delete;
    AsyncCkptWorker& operator=(const AsyncCkptWorker&) = delete;

    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) {
                started_ = true;
                stop_ = false;
                th_ = std::thread([this] { loop(); });
            }
            queue_.push_back(std::move(job));
        }
        cv_.notify_one();
        return f;
    }

    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
        }
        cv_.notify_one();
        if (th_.joinable()) th_.join();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        stop_ = false;
        queue_.clear();
    }

private:
    void loop() {
        for (;;) {
            std::packaged_task<bool()> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            job();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<bool()>> queue_;
    bool stop_ = false;
    bool started_ = false;
    std::thread th_;
};

}  // namespace

constexpr int kPfSendModePiecedP2pEarly = 8;  // disjoint from modes 1..7 (host-staged, P2P, BAR1, WC)
constexpr int kPfSendModeZcP2pEarly = 9;      // zero-copy double-buffered R_slot[0..1] P2P early-enqueued in begin_agx
constexpr int kPfSendModeZcP2pDefer = 10;     // zero-copy double-buffered R_slot[0..1] P2P deferred to finish_agx (first slot-1 alloc)

struct PrefillExt {
    int device = 0;
    int stage_idx = 0;
    int64_t lb = 0;
    int64_t le = 0;
    int64_t chunk = 0;

    // Symmetric stage chain links (maintained by producer on wiring and unlinked on teardown).
    PrefillExt* prev_stage = nullptr;
    PrefillExt* next_stage = nullptr;

    void link_next_stage(PrefillExt* nxt) noexcept {
        if (next_stage == nxt && (nxt == nullptr || nxt->prev_stage == this)) return;
        if (next_stage != nullptr && next_stage != nxt) {
            if (next_stage->prev_stage == this) next_stage->prev_stage = nullptr;
            next_stage = nullptr;
        }
        if (nxt != nullptr) {
            if (nxt->prev_stage != nullptr && nxt->prev_stage != this) {
                if (nxt->prev_stage->next_stage == nxt) nxt->prev_stage->next_stage = nullptr;
            }
            nxt->prev_stage = this;
        }
        next_stage = nxt;
    }

    // Disjoint draft scratch (`STRATA_DISJOINT_DRAFT_SCRATCH=1`)
    void* d_draft_scratch = nullptr;
    size_t draft_scratch_bytes = 0;

    // Opt-in CUDA-Graph fixed micro-chunk prefill cache (`STRATA_PF_CUDA_GRAPH=1`, default 0)
    PrefillGraphStageState* graph_state = nullptr;

    // ---- Opt-in Inter-Stage Prefill Handoff (`STRATA_PF_HANDOFF_BF16=0|1|2`, `P2P_DIRECT`, `ASYNC_H2D`) ----
    // Strictly disjoint incoming (`d_bf16_in[2]`) and outgoing (`d_bf16_out[2]`) byte buffers so
    // an incoming P2P write or double-buffered async H2D prefetch from prev_stage can never
    // overwrite an in-flight outgoing async D2H or active consumer unpack. On P2P paths only
    // `d_bf16_out[0]` is allocated (`+0 B` extra); on host-staged async-H2D links `d_bf16_out[0..1]`
    // double-buffers outgoing D2H when free VRAM allows.
    uint8_t* h_bf16[2] = {nullptr, nullptr};
    bool h_bf16_borrowed = false;
    uint8_t* d_bf16_in[2] = {nullptr, nullptr};
    uint8_t* d_bf16_out[2] = {nullptr, nullptr};
    size_t bf16_host_cap_bytes = 0;
    size_t bf16_in_dev_cap_bytes[2] = {0, 0};
    size_t bf16_out_dev_cap_bytes[2] = {0, 0};
    cudaStream_t d2h_stream = nullptr;
    cudaStream_t h2d_stream = nullptr;
    cudaEvent_t pack_done[2] = {nullptr, nullptr};
    cudaEvent_t d2h_done[2] = {nullptr, nullptr};
    cudaEvent_t h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t unpack_done[2] = {nullptr, nullptr};
    cudaEvent_t piece_ev[2][kPfHandoffPiecesMax] = {};
    cudaEvent_t p2p_ev[2] = {nullptr, nullptr};
    cudaEvent_t pieced_tail_ev[2] = {nullptr, nullptr};
    bool pack_done_rec[2] = {false, false};
    bool d2h_in_flight[2] = {false, false};
    bool unpack_done_rec[2] = {false, false};
    int last_d2h_buf = -1;
    bool p2p_in_flight[2] = {false, false};
    int last_p2p_slot = -1;
    int cur_hand_slot = -1;
    bool pieced_tail_rec[2] = {false, false};
    int pieced_active_slot = -1;
    int last_finished_send_mode = 0;
    int pending_send_mode = 0;   // 0=none, 1=host-staged, 2=direct-p2p, 3=bar1-p2p-async, 4=bar1-p2p-zerocopy, 5=sm86-pf-wc, 7=sm86-pf-wc-defer, 8=pieced-p2p-early
    int pending_hp = 0;
    int pending_fmt_mode = kPfFmtFp32;  // 0=0-ULP fp32, 1=raw bf16, 2=diagnostic pow2-fp16
    size_t pending_row_bytes = 0;

    // Dedicated incoming descriptor for packed-conveyor pieced DMA CE handoff
    // (`STRATA_PREFILL_PACKED_HANDOFF_CE=1`, FP32 0-ULP default; `STRATA_PREFILL_PACKED_HANDOFF_BF16=1` BF16).
    bool packed_ce_in_active = false;
    int packed_ce_in_slot = 0;
    int packed_ce_in_mode = kPfFmtFp32;
    size_t packed_ce_in_row_bytes = 0u;
    int64_t packed_ce_in_total_n = 0;
    int packed_ce_in_pieces = 0;
    const cudaEvent_t* packed_ce_in_piece_ev = nullptr;
    cudaEvent_t packed_ce_in_ev = nullptr;
    bool packed_ce_used = false;

    // Cross-thread guard for consumer-side async H2D prefetch (`STRATA_PF_HANDOFF_ASYNC_H2D=1`).
    std::mutex h2d_mu;
    bool h2d_prefetched[2] = {false, false};
    bool h2d_done_rec[2] = {false, false};
    int64_t h2d_prefetched_T[2] = {0, 0};
    int64_t h2d_prefetched_D[2] = {0, 0};
    int h2d_prefetched_mode[2] = {0, 0};
    size_t h2d_prefetched_row_bytes[2] = {0, 0};

    // ---- Zero-Copy Double-Buffered R_slot[0..1] Event-Only BAR1-P2P (`+0.0 MiB` on S1..S3) ----
    // R_slot[0] = r_slot0_ptr (upstream m.R_orig, 0 MiB extra);
    // R_slot[1] = d_bf16_in[1] (64 MiB at C=2048, replacing d_bf16_in[0] -> +0.0 MiB net on S1..S3).
    float* r_slot0_ptr = nullptr;
    int64_t r_slot0_cap_T = 0;
    int64_t r_slot0_D = 0;
    int64_t r_run_max_T = 0;
    bool zc_layout_eligible = false;
    bool zc_run_eligible = false;
    cudaStream_t last_cs = nullptr;
    bool shadow_flush_issued = false;
    cudaEvent_t zc_compute_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t zc_p2p_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t zc_stage_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t mtp_prefill_order_ev = nullptr;
    bool zc_compute_done_rec[2] = {false, false};
    bool zc_p2p_done_rec[2] = {false, false};
    bool zc_stage_done_rec[2] = {false, false};
    bool zc_p2p_in_flight = false;
    bool zc_in_active = false;
    int zc_in_slot = 0;
    cudaEvent_t zc_in_ready_ev = nullptr;
    int64_t zc_in_total_n = 0;
    int zc_active_slot = -1;
    int zc_h2d_active_slot = -1;
    int zc_pending_slot = 0;
    bool zc_pending_use_ce = false;
    size_t zc_pending_alloc_bytes = 0;

    // ---- Opt-In Zero-Sync Stage-3 Double-Buffered m.R + Cross-Stream MTP Events (`STRATA_PF_ZERO_SYNC_S3=1`) ----
    float* d_s3_r_alt = nullptr;
    size_t s3_r_alt_bytes = 0u;
    cudaEvent_t s3_stage_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t s3_mtp_done_ev[2] = {nullptr, nullptr};
    bool s3_stage_done_rec[2] = {false, false};
    bool s3_mtp_done_rec[2] = {false, false};
    int s3_r_next_slot = 0;
    int s3_r_active_slot = -1;
    bool s3_r_dbl_active = false;
    bool s3_r_floor_warned = false;

    // ---- Opt-In Fused Stage-Exit gr_write + BF16 Pack (`STRATA_PF_EXIT_FUSE_PACK=1`) ----
    bool fused_exit_packed = false;
    int fused_exit_packed_slot = 0;
    int64_t fused_exit_packed_T = 0;
    int64_t fused_exit_packed_D = 0;
    const float* fused_exit_packed_R = nullptr;

    // ---- Opt-in Native BAR1-P2P Direct-Store + Release/Acquire Semaphores (`STRATA_PF_P2P_DIRECT=1|2`) ----
    cudaStream_t p2p_stream = nullptr;
    uint32_t* d_p2p_ready_sem = nullptr;       // Consumer's OWN local VRAM ready generation semaphore
    uint32_t* d_p2p_free_sem = nullptr;        // Producer's OWN local VRAM reverse in_buf_free credit semaphore
    uint32_t* d_p2p_push_cta_ctr = nullptr;    // Local VRAM CTA arrival counter for outgoing p2p_push/direct_publish (never remote BAR1)
    uint32_t* d_p2p_unpack_cta_ctr = nullptr;  // Local VRAM CTA arrival counter for incoming unpack_signal_free on compute stream cs
    Bar1P2pHostCtrl* h_p2p_ctrl = nullptr;
    Bar1P2pHostCtrl* d_p2p_ctrl = nullptr;
    Bar1P2pChannelState p2p_chan{};
    const float* pending_src_R = nullptr;

    // Consumer-side incoming descriptor (written by producer after next_run_.get()).
    bool bf16_in_active = false;
    bool bf16_in_p2p = false;
    bool bf16_in_p2p_sem = false;
    uint32_t bf16_in_p2p_gen = 0u;
    uint32_t* bf16_in_p2p_free_sem = nullptr;
    int bf16_in_slot = 0;
    int bf16_in_mode = kPfFmtFp32;  // 0=0-ULP fp32, 1=raw bf16, 2=diagnostic pow2-fp16
    size_t bf16_in_row_bytes = 0;
    const uint8_t* bf16_in_host = nullptr;
    const cudaEvent_t* bf16_in_piece_ev = nullptr;
    int bf16_in_pieces = 0;
    cudaEvent_t bf16_in_ev = nullptr;
    int64_t bf16_in_total_n = 0;

    // ---- Opt-In Double-Buffered Streaming Non-P2P Prefill Handoff (`STRATA_SM86_PF_HANDOFF_WC=1..4`) ----
    std::unique_ptr<Sm86PfHandoffWcChannel> sm86_pf_wc_chan;
    int sm86_pf_wc_pending_slot = 0;
    uint32_t sm86_pf_wc_pending_gen = 0u;
    bool sm86_pf_wc_in_active = false;
    Sm86PfHandoffWcChannel* sm86_pf_wc_in_chan = nullptr;
    int sm86_pf_wc_in_slot = 0;
    uint32_t sm86_pf_wc_in_gen = 0u;
    int64_t sm86_pf_wc_in_T = 0;
    int64_t sm86_pf_wc_in_D = 0;

    ~PrefillExt() noexcept {
        (void) global_pf_p2p_pieced_dma_ce_router().sync_device(device);
        if (sm86_pf_wc_chan) {
            sm86_pf_wc_chan->destroy();
            sm86_pf_wc_chan.reset();
        }
    }

    // ---- Opt-in Non-Blocking Per-Stage Periodic Checkpoints (`STRATA_PF_ASYNC_CKPT=1`) ----
    static constexpr size_t kCkptRingSliceBytes = size_t(4) << 20;  // 2 x 4 MiB portable pinned ring/stage (32 MiB / 4 GPUs)
    uint8_t* d_shadow_arena = nullptr;
    size_t shadow_arena_bytes = 0;
    strata::core::ConversationStateSizes shadow_sizes{};
    size_t shadow_qsa_layers = 0;
    bool shadow_active = false;
    bool drain_commit_shadow = true;
    strata::core::SessionState* bound_real_ss = nullptr;
    strata::core::SessionState work_ss{};
    std::vector<strata::core::QsaState> work_qsa;
    cudaStream_t ckpt_d2h_stream = nullptr;
    cudaEvent_t ckpt_ready_ev = nullptr;
    cudaEvent_t ckpt_ver_ev = nullptr;
    cudaEvent_t ckpt_slice_ev[2] = {nullptr, nullptr};
    uint8_t* h_ckpt_ring[2] = {nullptr, nullptr};
    std::atomic<bool> ckpt_snap_pending{false};
    std::atomic<bool> ckpt_ver_ev_pending{false};
    AsyncCkptWorker ckpt_worker;
    std::mutex ckpt_mu;
    std::future<bool> ckpt_future;
    std::string ckpt_err;
    int64_t ckpt_in_flight_done = -1;
    int64_t ckpt_pending_next_due = -1;

    // ---- Opt-in Borrowed Upstream Pinned Host Handoff Slots (`m.hand[0..1]`, +0 MiB cudaHostAlloc) ----
    void* upstream_hand[2] = {nullptr, nullptr};
    size_t upstream_hand_bytes = 0u;

    // ---- Opt-in Multi-Stage Green Context Prefill Streams (`STRATA_SM86_GREEN_CTX` / `STRATA_GREEN_PREFILL_SMS`) ----
    const strata::core::GreenPartition* green_part = nullptr;
    cudaStream_t green_pf_cs = nullptr;
    cudaStream_t green_pf_side = nullptr;
    cudaStream_t green_saved_cs = nullptr;
    int64_t green_min_tokens = 512;
    bool green_run_active = false;

    bool create_p2p_stream_on_prefill_ctx() noexcept {
        if (p2p_stream != nullptr) return true;
#if STRATA_HAVE_CUDA_GREEN_CTX
        if (green_part != nullptr && green_part->active() && green_part->device() == device) {
            int plo = 0, phi = 0;
            if (cudaDeviceGetStreamPriorityRange(&plo, &phi) != cudaSuccess) {
                (void) cudaGetLastError();
                plo = 0;
            }
            (void) phi;
            if (green_part->create_prefill_stream(&p2p_stream, plo) && p2p_stream != nullptr) {
                return true;
            }
            p2p_stream = nullptr;
            (void) cudaGetLastError();
        }
#endif
        if (cudaStreamCreateWithFlags(&p2p_stream, cudaStreamNonBlocking) == cudaSuccess &&
            p2p_stream != nullptr) {
            return true;
        }
        p2p_stream = nullptr;
        return false;
    }

    bool ensure_bar1_p2p_sem_resources(bool need_stream, std::string& err) noexcept {
        const strata::core::OnDevice on(device);
        if (d_p2p_ready_sem == nullptr) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_p2p_ready_sem), sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(d_p2p_ready_sem, 0, sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P ready semaphore alloc failed";
                return false;
            }
        }
        if (d_p2p_free_sem == nullptr) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_p2p_free_sem), sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(d_p2p_free_sem, 0, sizeof(uint32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P free-credit semaphore alloc failed";
                return false;
            }
        }
        if (d_p2p_push_cta_ctr == nullptr) {
            uint32_t* p = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&p), sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(p, 0, sizeof(uint32_t)) != cudaSuccess) {
                if (p != nullptr) (void) cudaFree(p);
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P push CTA counter alloc failed";
                return false;
            }
            d_p2p_push_cta_ctr = p;
        }
        if (d_p2p_unpack_cta_ctr == nullptr) {
            uint32_t* p = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&p), sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(p, 0, sizeof(uint32_t)) != cudaSuccess) {
                if (p != nullptr) (void) cudaFree(p);
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P unpack CTA counter alloc failed";
                return false;
            }
            d_p2p_unpack_cta_ctr = p;
        }
        if (h_p2p_ctrl == nullptr) {
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, sizeof(Bar1P2pHostCtrl), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
                if (hp != nullptr) (void) cudaFreeHost(hp);
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P mapped abort/fault control alloc failed";
                return false;
            }
            h_p2p_ctrl = static_cast<Bar1P2pHostCtrl*>(hp);
            d_p2p_ctrl = static_cast<Bar1P2pHostCtrl*>(dp);
            h_p2p_ctrl->abort_flag = 0u;
            h_p2p_ctrl->fault_flag = 0u;
        }
        for (int b = 0; b < 2; ++b) {
            if (pack_done[b] == nullptr && cudaEventCreateWithFlags(&pack_done[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P pack_done event creation failed";
                return false;
            }
            if (p2p_ev[b] == nullptr && cudaEventCreateWithFlags(&p2p_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: BAR1-P2P p2p_ev creation failed";
                return false;
            }
        }
        if (need_stream && p2p_stream == nullptr && !create_p2p_stream_on_prefill_ctx()) {
            (void) cudaGetLastError();
            err = "prefill_agx: BAR1-P2P async side stream creation failed";
            return false;
        }
        return true;
    }

    bool ensure_zc_events(std::string& err) noexcept {
        const strata::core::OnDevice on(device);
        for (int b = 0; b < 2; ++b) {
            if (zc_compute_done_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&zc_compute_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: zero-copy zc_compute_done_ev creation failed";
                return false;
            }
            if (zc_p2p_done_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&zc_p2p_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: zero-copy zc_p2p_done_ev creation failed";
                return false;
            }
            if (zc_stage_done_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&zc_stage_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: zero-copy zc_stage_done_ev creation failed";
                return false;
            }
        }
        return true;
    }

    bool ensure_pieced_tail_events(std::string& err) noexcept {
        const strata::core::OnDevice on(device);
        for (int b = 0; b < 2; ++b) {
            if (pieced_tail_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&pieced_tail_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: pieced P2P pieced_tail_ev creation failed";
                return false;
            }
        }
        return true;
    }

    bool ensure_s3_events(std::string& err) noexcept {
        const strata::core::OnDevice on(device);
        for (int b = 0; b < 2; ++b) {
            if (s3_stage_done_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&s3_stage_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: Stage-3 s3_stage_done_ev creation failed";
                return false;
            }
            if (s3_mtp_done_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&s3_mtp_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: Stage-3 s3_mtp_done_ev creation failed";
                return false;
            }
        }
        return true;
    }

    bool ensure_s3_r_alt(size_t alloc_bytes, bool& floor_blocked) noexcept {
        floor_blocked = false;
        if (d_s3_r_alt != nullptr && s3_r_alt_bytes >= alloc_bytes) return true;
        if (!pf_fp32_vram_floor_ok(device, alloc_bytes)) {
            floor_blocked = true;
            return false;
        }
        const strata::core::OnDevice on(device);
        if (d_s3_r_alt != nullptr) {
            for (int b = 0; b < 2; ++b) {
                if (s3_stage_done_rec[b] && s3_stage_done_ev[b] != nullptr) {
                    (void) cudaEventSynchronize(s3_stage_done_ev[b]);
                    s3_stage_done_rec[b] = false;
                }
                if (s3_mtp_done_rec[b] && s3_mtp_done_ev[b] != nullptr) {
                    (void) cudaEventSynchronize(s3_mtp_done_ev[b]);
                    s3_mtp_done_rec[b] = false;
                }
            }
            (void) cudaFree(d_s3_r_alt);
            d_s3_r_alt = nullptr;
            s3_r_alt_bytes = 0u;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_s3_r_alt), alloc_bytes) != cudaSuccess || d_s3_r_alt == nullptr) {
            (void) cudaGetLastError();
            d_s3_r_alt = nullptr;
            s3_r_alt_bytes = 0u;
            floor_blocked = true;
            return false;
        }
        s3_r_alt_bytes = alloc_bytes;
        return true;
    }

    bool ensure_zc_slot1(size_t alloc_bytes, bool& floor_blocked) noexcept {
        floor_blocked = false;
        std::lock_guard<std::mutex> lk(h2d_mu);
        if (d_bf16_in[1] != nullptr && bf16_in_dev_cap_bytes[1] >= alloc_bytes) return true;
        if (!pf_fp32_vram_floor_ok(device, alloc_bytes)) {
            floor_blocked = true;
            return false;
        }
        const strata::core::OnDevice on(device);
        if (d_bf16_in[1] != nullptr) {
            if (zc_p2p_done_rec[1] && zc_p2p_done_ev[1] != nullptr) {
                (void) cudaEventSynchronize(zc_p2p_done_ev[1]);
                zc_p2p_done_rec[1] = false;
            }
            if (zc_stage_done_rec[1] && zc_stage_done_ev[1] != nullptr) {
                (void) cudaEventSynchronize(zc_stage_done_ev[1]);
                zc_stage_done_rec[1] = false;
            }
            if (h2d_stream != nullptr) (void) cudaStreamSynchronize(h2d_stream);
            drain_prev_stage_p2p_before_in_free();
            (void) cudaFree(d_bf16_in[1]);
            d_bf16_in[1] = nullptr;
            bf16_in_dev_cap_bytes[1] = 0;
            h2d_prefetched[1] = false;
            h2d_done_rec[1] = false;
            unpack_done_rec[1] = false;
        }
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_bf16_in[1]), alloc_bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            floor_blocked = true;
            return false;
        }
        bf16_in_dev_cap_bytes[1] = alloc_bytes;
        return true;
    }

    void drain_prev_stage_p2p_before_in_free() noexcept {
        if (prev_stage == nullptr) return;
        (void) global_pf_p2p_pieced_dma_ce_router().sync_device(prev_stage->device);
        {
            const strata::core::OnDevice on_prev(prev_stage->device);
            if (prev_stage->p2p_stream != nullptr) {
                (void) cudaStreamSynchronize(prev_stage->p2p_stream);
            }
            for (int b = 0; b < 2; ++b) {
                if (prev_stage->p2p_in_flight[b] && prev_stage->p2p_ev[b] != nullptr) {
                    (void) cudaEventSynchronize(prev_stage->p2p_ev[b]);
                    prev_stage->p2p_in_flight[b] = false;
                }
            }
            prev_stage->last_p2p_slot = -1;
            if (prev_stage->zc_p2p_in_flight) {
                for (int b = 0; b < 2; ++b) {
                    if (prev_stage->zc_p2p_done_rec[b] && prev_stage->zc_p2p_done_ev[b] != nullptr) {
                        (void) cudaEventSynchronize(prev_stage->zc_p2p_done_ev[b]);
                        prev_stage->zc_p2p_done_rec[b] = false;
                    }
                }
                prev_stage->zc_p2p_in_flight = false;
            }
            if (prev_stage->p2p_chan.in_buf_busy) {
                (void) cudaDeviceSynchronize();
            }
            (void) cudaGetLastError();
        }
        prev_stage->p2p_chan.mark_idle_after_sync();
    }

    size_t presize_handoff_bytes(size_t bytes, size_t row_bytes_hint = 0u) const noexcept {
        const int64_t cap_t = (r_slot0_cap_T > 0) ? r_slot0_cap_T : chunk;
        const int64_t D = (r_slot0_D > 0) ? r_slot0_D : int64_t(8192);
        if (cap_t <= 0 || D <= 0) return bytes;
        size_t row_b = row_bytes_hint;
        if (row_b == 0u) {
            const int64_t ho = prefill_env().pf_handoff_bf16;
            row_b = (ho == kPfFmtRawBf16) ? (static_cast<size_t>(D) * sizeof(uint16_t))
                  : (ho == kPfFmtPow2Fp16) ? static_cast<size_t>(cuda::pf_handoff_layout_pow2_fp16(D).row_bytes)
                                           : (static_cast<size_t>(D) * sizeof(float));
        }
        const size_t want = static_cast<size_t>(cap_t) * row_b;
        if (want <= bytes) return bytes;
        return pf_fp32_vram_floor_ok(device, want) ? want : bytes;
    }

    bool ensure_bf16_in(int slot, size_t bytes, std::string& err) noexcept {
        slot = (slot & 1);
        std::lock_guard<std::mutex> lk(h2d_mu);
        if (bf16_in_dev_cap_bytes[slot] >= bytes && d_bf16_in[slot] != nullptr) return true;
        const size_t alloc_bytes = presize_handoff_bytes(bytes, bf16_in_row_bytes);
        const strata::core::OnDevice on(device);
        if (d_bf16_in[slot] != nullptr) {
            if (h2d_stream != nullptr) (void) cudaStreamSynchronize(h2d_stream);
            (void) cudaDeviceSynchronize();
            drain_prev_stage_p2p_before_in_free();
            (void) cudaFree(d_bf16_in[slot]);
            d_bf16_in[slot] = nullptr;
            bf16_in_dev_cap_bytes[slot] = 0;
            h2d_prefetched[slot] = false;
        }
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_bf16_in[slot]), alloc_bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("prefill_agx: handoff incoming device buffer alloc failed: ") +
                  cudaGetErrorString(e);
            return false;
        }
        bf16_in_dev_cap_bytes[slot] = alloc_bytes;
        return true;
    }

    // Ensure one incoming P2P slot + unpack_done event exist (safe to call while peer is busy on slot^1).
    bool ensure_bf16_in_p2p_slot(int slot, size_t bytes, std::string& err, size_t row_bytes_hint = 0u) noexcept {
        std::lock_guard<std::mutex> lk(h2d_mu);
        const strata::core::OnDevice on(device);
        if (unpack_done[slot] == nullptr &&
            cudaEventCreateWithFlags(&unpack_done[slot], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill_agx: P2P handoff unpack_done event creation failed";
            return false;
        }
        if (bf16_in_dev_cap_bytes[slot] >= bytes && d_bf16_in[slot] != nullptr) return true;
        const size_t rb_hint = (row_bytes_hint > 0u) ? row_bytes_hint : bf16_in_row_bytes;
        const size_t alloc_bytes = presize_handoff_bytes(bytes, rb_hint);
        if (d_bf16_in[slot] != nullptr) {
            if (unpack_done_rec[slot] && unpack_done[slot] != nullptr) {
                (void) cudaEventSynchronize(unpack_done[slot]);
            }
            drain_prev_stage_p2p_before_in_free();
            (void) cudaFree(d_bf16_in[slot]);
            d_bf16_in[slot] = nullptr;
            bf16_in_dev_cap_bytes[slot] = 0;
            unpack_done_rec[slot] = false;
        }
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_bf16_in[slot]), alloc_bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("prefill_agx: P2P double-buf incoming alloc failed: ") +
                  cudaGetErrorString(e);
            return false;
        }
        bf16_in_dev_cap_bytes[slot] = alloc_bytes;
        return true;
    }

    bool ensure_p2p_piece_events(int hp, std::string& err) noexcept {
        const strata::core::OnDevice on(device);
        const int np = std::clamp(hp, 0, kPfP2pPiecedMaxPieces);
        for (int b = 0; b < 2; ++b) {
            for (int i = 0; i < np; ++i) {
                if (piece_ev[b][i] == nullptr &&
                    cudaEventCreateWithFlags(&piece_ev[b][i], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "prefill_agx: P2P pieced handoff piece_ev creation failed";
                    return false;
                }
            }
        }
        return true;
    }

    // Called ONLY while this stage is idle (`!next_run_.valid()` or after `next_run_.get()`)
    // with `h2d_mu` held so both double-buffered incoming slots + async `h2d_stream` are ready.
    bool ensure_bf16_in_async_locked(size_t bytes, size_t row_bytes_hint, std::string& err) noexcept {
        const strata::core::OnDevice on(device);
        if (h2d_stream == nullptr &&
            cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill_agx: handoff async H2D side stream creation failed";
            return false;
        }
        const size_t rb_hint = (row_bytes_hint > 0u) ? row_bytes_hint : bf16_in_row_bytes;
        for (int b = 0; b < 2; ++b) {
            if (h2d_done[b] == nullptr &&
                cudaEventCreateWithFlags(&h2d_done[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: handoff h2d_done event creation failed";
                return false;
            }
            if (unpack_done[b] == nullptr &&
                cudaEventCreateWithFlags(&unpack_done[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: handoff unpack_done event creation failed";
                return false;
            }
            if (bf16_in_dev_cap_bytes[b] < bytes || d_bf16_in[b] == nullptr) {
                const size_t alloc_bytes = presize_handoff_bytes(bytes, rb_hint);
                if (d_bf16_in[b] != nullptr) {
                    (void) cudaStreamSynchronize(h2d_stream);
                    (void) cudaDeviceSynchronize();
                    drain_prev_stage_p2p_before_in_free();
                    (void) cudaFree(d_bf16_in[b]);
                    d_bf16_in[b] = nullptr;
                    bf16_in_dev_cap_bytes[b] = 0;
                    h2d_prefetched[b] = false;
                    h2d_done_rec[b] = false;
                    unpack_done_rec[b] = false;
                }
                const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_bf16_in[b]), alloc_bytes);
                if (e != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = std::string("prefill_agx: async handoff incoming buffer alloc failed: ") +
                          cudaGetErrorString(e);
                    return false;
                }
                bf16_in_dev_cap_bytes[b] = alloc_bytes;
            }
        }
        return true;
    }

    bool ensure_bf16_in_async(size_t bytes, std::string& err, size_t row_bytes_hint = 0u) noexcept {
        std::lock_guard<std::mutex> lk(h2d_mu);
        return ensure_bf16_in_async_locked(bytes, row_bytes_hint, err);
    }

    bool ensure_bf16_out(int out_slot, size_t bytes, std::string& err, size_t row_bytes_hint = 0u) noexcept {
        out_slot &= 1;
        if (bf16_out_dev_cap_bytes[out_slot] >= bytes && d_bf16_out[out_slot] != nullptr) return true;
        const size_t rb_hint = (row_bytes_hint > 0u) ? row_bytes_hint : pending_row_bytes;
        const size_t alloc_bytes = presize_handoff_bytes(bytes, rb_hint);
        const strata::core::OnDevice on(device);
        if (d_bf16_out[out_slot] != nullptr) {
            if (d2h_stream) (void) cudaStreamSynchronize(d2h_stream);
            if (p2p_stream) (void) cudaStreamSynchronize(p2p_stream);
            for (int b = 0; b < 2; ++b) {
                if (pack_done_rec[b] && pack_done[b] != nullptr) {
                    (void) cudaEventSynchronize(pack_done[b]);
                    pack_done_rec[b] = false;
                }
                d2h_in_flight[b] = false;
            }
            if (p2p_in_flight[0] || p2p_in_flight[1] || packed_ce_used) {
                (void) global_pf_p2p_pieced_dma_ce_router().sync_device(device);
                for (int b = 0; b < 2; ++b) {
                    if (p2p_in_flight[b] && p2p_ev[b] != nullptr) {
                        (void) cudaEventSynchronize(p2p_ev[b]);
                    }
                    p2p_in_flight[b] = false;
                }
                last_p2p_slot = -1;
            }
            (void) cudaFree(d_bf16_out[out_slot]);
            d_bf16_out[out_slot] = nullptr;
            bf16_out_dev_cap_bytes[out_slot] = 0;
        }
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&d_bf16_out[out_slot]), alloc_bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("prefill_agx: handoff outgoing device buffer alloc failed: ") +
                  cudaGetErrorString(e);
            return false;
        }
        bf16_out_dev_cap_bytes[out_slot] = alloc_bytes;
        return true;
    }

    bool ensure_bf16_producer(int out_slot, size_t bytes, int hp, bool need_host, std::string& err,
                              size_t row_bytes_hint = 0u) noexcept {
        if (!ensure_bf16_out(out_slot, bytes, err, row_bytes_hint)) return false;
        const strata::core::OnDevice on(device);
        for (int b = 0; b < 2; ++b) {
            if (pack_done[b] == nullptr && cudaEventCreateWithFlags(&pack_done[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: handoff pack_done event creation failed";
                return false;
            }
            if (p2p_ev[b] == nullptr && cudaEventCreateWithFlags(&p2p_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: handoff p2p_ev creation failed";
                return false;
            }
        }
        if (!need_host) return true;
        if (d2h_stream == nullptr &&
            cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill_agx: handoff D2H side stream creation failed";
            return false;
        }
        if (bf16_host_cap_bytes < bytes) {
            (void) cudaStreamSynchronize(d2h_stream);
            d2h_in_flight[0] = false;
            d2h_in_flight[1] = false;
            for (int b = 0; b < 2; ++b) {
                if (h_bf16[b] != nullptr) {
                    if (!h_bf16_borrowed) {
                        (void) cudaFreeHost(h_bf16[b]);
                    }
                    h_bf16[b] = nullptr;
                }
            }
            h_bf16_borrowed = false;
            bf16_host_cap_bytes = 0;
            if (prefill_can_borrow_upstream_hand_agx(
                    pf_borrow_upstream_hand_enabled(),
                    upstream_hand[0], upstream_hand[1], upstream_hand_bytes, bytes)) {
                h_bf16[0] = static_cast<uint8_t*>(upstream_hand[0]);
                h_bf16[1] = static_cast<uint8_t*>(upstream_hand[1]);
                h_bf16_borrowed = true;
                bf16_host_cap_bytes = upstream_hand_bytes;
                static std::atomic<bool> logged_borrow{false};
                if (!logged_borrow.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                                 "strata-agx prefill: STRATA_PF_BORROW_UPSTREAM_HAND=1 active "
                                 "(borrowing 2x%.2f MiB upstream pinned host slots, +0 MiB extra pinned RAM)\n",
                                 static_cast<double>(upstream_hand_bytes) / (1024.0 * 1024.0));
                }
            } else {
                for (int b = 0; b < 2; ++b) {
                    if (cudaHostAlloc(reinterpret_cast<void**>(&h_bf16[b]), bytes, cudaHostAllocPortable) != cudaSuccess) {
                        (void) cudaGetLastError();
                        for (int k = 0; k < b; ++k) {
                            (void) cudaFreeHost(h_bf16[k]);
                            h_bf16[k] = nullptr;
                        }
                        err = "prefill_agx: handoff pinned host alloc failed";
                        return false;
                    }
                }
                bf16_host_cap_bytes = bytes;
            }
        }
        const int np = std::clamp(hp, 0, kPfHandoffPiecesMax);
        for (int b = 0; b < 2; ++b) {
            if (d2h_done[b] == nullptr && cudaEventCreateWithFlags(&d2h_done[b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "prefill_agx: BF16 handoff d2h_done event creation failed";
                return false;
            }
            for (int i = 0; i < np; ++i) {
                if (piece_ev[b][i] == nullptr &&
                    cudaEventCreateWithFlags(&piece_ev[b][i], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "prefill_agx: BF16 handoff piece_ev creation failed";
                    return false;
                }
            }
        }
        return true;
    }

    bool ensure_shadow_state(const strata::core::SessionState& real_ss,
                             const strata::core::ModelGeometry& g) noexcept {
        strata::core::ConversationStateSizes z{};
        std::string ignored;
        if (!strata::core::conversation_session_sizes(g, real_ss, z, ignored)) return false;
        const size_t n_qsa = static_cast<size_t>(std::max<int64_t>(real_ss.qsa_alloc, 0));
        auto a256 = [](size_t b) noexcept -> size_t { return (b + 255u) & ~size_t(255u); };
        const size_t ple_b = (real_ss.ple_hist != nullptr) ? z.ple : 0u;
        const size_t need =
            a256(z.gdn) + a256(ple_b) +
            n_qsa * (a256(z.tail) + a256(z.dead) + a256(z.block_pos));
        if (need == 0u) return false;

        const strata::core::OnDevice on(device);
        if (ckpt_ready_ev == nullptr &&
            cudaEventCreateWithFlags(&ckpt_ready_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (shadow_arena_bytes < need || d_shadow_arena == nullptr) {
            if (d_shadow_arena != nullptr) {
                (void) cudaFree(d_shadow_arena);
                d_shadow_arena = nullptr;
                shadow_arena_bytes = 0;
            }
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
                !prefill_shadow_vram_floor_ok_agx(free_b, need)) {
                (void) cudaGetLastError();
                return false;
            }
            if (cudaMalloc(reinterpret_cast<void**>(&d_shadow_arena), need) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            shadow_arena_bytes = need;
        }

        shadow_sizes = z;
        shadow_qsa_layers = n_qsa;

        work_ss = real_ss;
        const size_t qsa_arr_len = static_cast<size_t>(std::max<int64_t>(g.n_qsa_layers(), real_ss.qsa_ord0 + real_ss.qsa_alloc));
        work_qsa.assign(qsa_arr_len, strata::core::QsaState{});
        for (size_t j = 0; j < n_qsa; ++j) {
            work_qsa[static_cast<size_t>(real_ss.qsa_ord0) + j] =
                real_ss.qsa_states[static_cast<size_t>(real_ss.qsa_ord0) + j];
        }

        uint8_t* p = d_shadow_arena;
        if (z.gdn > 0u) {
            work_ss.gdn_state = reinterpret_cast<float*>(p);
            p += a256(z.gdn);
        }
        if (ple_b > 0u) {
            work_ss.ple_hist = reinterpret_cast<float*>(p);
            if (work_ss.ple.ready()) work_ss.ple.hist = work_ss.ple_hist;
            p += a256(ple_b);
        }
        for (size_t j = 0; j < n_qsa; ++j) {
            auto& q = work_qsa[static_cast<size_t>(real_ss.qsa_ord0) + j];
            if (z.tail > 0u) { q.idx_tail = reinterpret_cast<float*>(p); p += a256(z.tail); }
            if (z.dead > 0u) { q.idx_dead = reinterpret_cast<float*>(p); p += a256(z.dead); }
            if (z.block_pos > 0u) { q.idx_block_pos = reinterpret_cast<int32_t*>(p); p += a256(z.block_pos); }
        }
        work_ss.qsa_states = qsa_arr_len > 0u ? work_qsa.data() : nullptr;
        return true;
    }

    bool ensure_ckpt_pinned_ring() noexcept {
        const strata::core::OnDevice on(device);
        if (ckpt_d2h_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&ckpt_d2h_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (ckpt_ready_ev == nullptr &&
            cudaEventCreateWithFlags(&ckpt_ready_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int b = 0; b < 2; ++b) {
            if (ckpt_slice_ev[b] == nullptr &&
                cudaEventCreateWithFlags(&ckpt_slice_ev[b], cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (h_ckpt_ring[b] == nullptr) {
                void* p = nullptr;
                if (cudaHostAlloc(&p, kCkptRingSliceBytes, cudaHostAllocPortable) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                h_ckpt_ring[b] = static_cast<uint8_t*>(p);
            }
        }
        return true;
    }

    bool copy_running_state_d2d(const strata::core::SessionState& src,
                                const strata::core::SessionState& dst,
                                cudaStream_t cs) const noexcept {
        if (shadow_sizes.gdn > 0u) {
            if (cudaMemcpyAsync(dst.gdn_state, src.gdn_state, shadow_sizes.gdn,
                                cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                return false;
            }
        }
        if (src.ple_hist != nullptr && dst.ple_hist != nullptr && shadow_sizes.ple > 0u) {
            if (cudaMemcpyAsync(dst.ple_hist, src.ple_hist, shadow_sizes.ple,
                                cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                return false;
            }
        }
        for (size_t j = 0; j < shadow_qsa_layers; ++j) {
            const auto& sq = src.qsa_states[static_cast<size_t>(src.qsa_ord0) + j];
            const auto& dq = dst.qsa_states[static_cast<size_t>(dst.qsa_ord0) + j];
            if (shadow_sizes.tail > 0u &&
                cudaMemcpyAsync(dq.idx_tail, sq.idx_tail, shadow_sizes.tail, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                return false;
            }
            if (shadow_sizes.dead > 0u &&
                cudaMemcpyAsync(dq.idx_dead, sq.idx_dead, shadow_sizes.dead, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                return false;
            }
            if (shadow_sizes.block_pos > 0u &&
                cudaMemcpyAsync(dq.idx_block_pos, sq.idx_block_pos, shadow_sizes.block_pos, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    bool join_ckpt_locked(std::string& err) noexcept {
        if (!ckpt_future.valid()) return true;
        const bool ok = ckpt_future.get();
        ckpt_in_flight_done = -1;
        ckpt_pending_next_due = -1;
        if (!ok && err.empty()) err = ckpt_err.empty() ? "prefill_agx: async stage checkpoint failed" : ckpt_err;
        ckpt_err.clear();
        return ok;
    }

    void free_all() noexcept {
        {
            std::string ignored;
            std::lock_guard<std::mutex> lk(ckpt_mu);
            (void) join_ckpt_locked(ignored);
        }
        ckpt_worker.stop();

        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            return;
        }

        prefill_graph_stage_destroy_agx(graph_state);

        // Anti-Xid cross-GPU teardown protocol:
        // 1. Signal mapped abort_flag = 1 + seq_cst fence on this, prev_stage, AND next_stage so any
        //    blocked BAR1 or host-staged semaphore wait on either peer GPU exits immediately (< 5 ms).
        if (sm86_pf_wc_chan) {
            sm86_pf_wc_chan->signal_abort();
        }
        if (prev_stage != nullptr && prev_stage->sm86_pf_wc_chan) {
            prev_stage->sm86_pf_wc_chan->signal_abort();
        }
        if (next_stage != nullptr && next_stage->sm86_pf_wc_chan) {
            next_stage->sm86_pf_wc_chan->signal_abort();
        }
        if (h_p2p_ctrl != nullptr) {
            h_p2p_ctrl->abort_flag = 1u;
        }
        if (prev_stage != nullptr && prev_stage->h_p2p_ctrl != nullptr) {
            prev_stage->h_p2p_ctrl->abort_flag = 1u;
        }
        if (next_stage != nullptr && next_stage->h_p2p_ctrl != nullptr) {
            next_stage->h_p2p_ctrl->abort_flag = 1u;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // 2. Sync peer GPUs/streams BEFORE cudaFreeing any BAR1-targeted buffers (d_bf16_in,
        //    d_p2p_ready_sem, d_p2p_free_sem) or pinned host handoff buffers (h_bf16, sm86_pf_wc_chan).
        if (prev_stage != nullptr) {
            (void) global_pf_p2p_pieced_dma_ce_router().sync_device(prev_stage->device);
            {
                const strata::core::OnDevice on_self(device);
                (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
            }
            const strata::core::OnDevice on_prev(prev_stage->device);
            if (prev_stage->p2p_stream != nullptr) {
                (void) cudaStreamSynchronize(prev_stage->p2p_stream);
            }
            if (prev_stage->d2h_stream != nullptr) {
                (void) cudaStreamSynchronize(prev_stage->d2h_stream);
            }
            (void) cudaDeviceSynchronize();
            prev_stage->p2p_in_flight[0] = false;
            prev_stage->p2p_in_flight[1] = false;
            prev_stage->last_p2p_slot = -1;
            prev_stage->p2p_chan.mark_idle_after_sync();
            if (prev_stage->sm86_pf_wc_chan) {
                prev_stage->sm86_pf_wc_chan->destroy();
                prev_stage->sm86_pf_wc_chan.reset();
            }
            (void) cudaGetLastError();
        }
        if (next_stage != nullptr) {
            {
                std::lock_guard<std::mutex> lk(next_stage->h2d_mu);
                const strata::core::OnDevice on_next(next_stage->device);
                if (next_stage->h2d_stream != nullptr) {
                    (void) cudaStreamSynchronize(next_stage->h2d_stream);
                }
                (void) cudaDeviceSynchronize();
                next_stage->h2d_prefetched[0] = false;
                next_stage->h2d_prefetched[1] = false;
                next_stage->unpack_done_rec[0] = false;
                next_stage->unpack_done_rec[1] = false;
                (void) cudaGetLastError();
            }
            next_stage->bf16_in_active = false;
            next_stage->bf16_in_p2p = false;
            next_stage->bf16_in_p2p_sem = false;
            next_stage->bf16_in_p2p_free_sem = nullptr;
            next_stage->bf16_in_host = nullptr;
            next_stage->bf16_in_piece_ev = nullptr;
            next_stage->bf16_in_ev = nullptr;
            next_stage->zc_in_active = false;
            next_stage->zc_in_ready_ev = nullptr;
            next_stage->zc_in_total_n = 0;
            next_stage->h2d_done_rec[0] = false;
            next_stage->h2d_done_rec[1] = false;
            next_stage->sm86_pf_wc_in_active = false;
            next_stage->sm86_pf_wc_in_chan = nullptr;
            next_stage->sm86_pf_wc_in_slot = 0;
            next_stage->sm86_pf_wc_in_gen = 0u;
            next_stage->sm86_pf_wc_in_T = 0;
            next_stage->sm86_pf_wc_in_D = 0;
        }

        // Clear own incoming streaming-handoff descriptor and destroy own channel before driver teardown.
        sm86_pf_wc_in_active = false;
        sm86_pf_wc_in_chan = nullptr;
        sm86_pf_wc_in_slot = 0;
        sm86_pf_wc_in_gen = 0u;
        sm86_pf_wc_in_T = 0;
        sm86_pf_wc_in_D = 0;
        if (sm86_pf_wc_chan) {
            sm86_pf_wc_chan->destroy();
            sm86_pf_wc_chan.reset();
        }

        // 3. Unlink symmetric prev_stage / next_stage pointers so no dangling peer pointers remain.
        if (prev_stage != nullptr) {
            if (prev_stage->next_stage == this) {
                prev_stage->next_stage = nullptr;
            }
            prev_stage = nullptr;
        }
        if (next_stage != nullptr) {
            if (next_stage->prev_stage == this) {
                next_stage->prev_stage = nullptr;
            }
            next_stage = nullptr;
        }

        // 4. Sync and tear down this device's own streams, L2 persistence state, semaphores, and buffers.
        (void) global_pf_p2p_pieced_dma_ce_router().sync_device(device);
        const strata::core::OnDevice on(device);
        if (ckpt_d2h_stream != nullptr) {
            (void) cudaStreamSynchronize(ckpt_d2h_stream);
            (void) cudaStreamDestroy(ckpt_d2h_stream);
            ckpt_d2h_stream = nullptr;
        }
        if (p2p_stream != nullptr) {
            (void) cudaStreamSynchronize(p2p_stream);
            (void) cudaStreamDestroy(p2p_stream);
            p2p_stream = nullptr;
        }
        if (d2h_stream != nullptr) {
            (void) cudaStreamSynchronize(d2h_stream);
            (void) cudaStreamDestroy(d2h_stream);
            d2h_stream = nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(h2d_mu);
            if (h2d_stream != nullptr) {
                (void) cudaStreamSynchronize(h2d_stream);
                (void) cudaStreamDestroy(h2d_stream);
                h2d_stream = nullptr;
            }
        }
        (void) cudaDeviceSynchronize();
        sm86_l2_reset_window_agx(device, nullptr);
        if (d_p2p_ready_sem != nullptr)      { (void) cudaFree(d_p2p_ready_sem);      d_p2p_ready_sem = nullptr; }
        if (d_p2p_free_sem != nullptr)       { (void) cudaFree(d_p2p_free_sem);       d_p2p_free_sem = nullptr; }
        if (d_p2p_push_cta_ctr != nullptr)   { (void) cudaFree(d_p2p_push_cta_ctr);   d_p2p_push_cta_ctr = nullptr; }
        if (d_p2p_unpack_cta_ctr != nullptr) { (void) cudaFree(d_p2p_unpack_cta_ctr); d_p2p_unpack_cta_ctr = nullptr; }
        if (h_p2p_ctrl != nullptr) {
            (void) cudaFreeHost(h_p2p_ctrl);
            h_p2p_ctrl = nullptr;
            d_p2p_ctrl = nullptr;
        }
        p2p_chan.reset();
        pending_src_R = nullptr;
        for (int b = 0; b < 2; ++b) {
            if (pack_done[b] != nullptr) { (void) cudaEventDestroy(pack_done[b]); pack_done[b] = nullptr; }
            if (p2p_ev[b] != nullptr) { (void) cudaEventDestroy(p2p_ev[b]); p2p_ev[b] = nullptr; }
            if (pieced_tail_ev[b] != nullptr) { (void) cudaEventDestroy(pieced_tail_ev[b]); pieced_tail_ev[b] = nullptr; }
            p2p_in_flight[b] = false;
            pieced_tail_rec[b] = false;
        }
        last_p2p_slot = -1;
        cur_hand_slot = -1;
        pieced_active_slot = -1;
        last_finished_send_mode = 0;
        if (ckpt_ready_ev != nullptr) { (void) cudaEventDestroy(ckpt_ready_ev); ckpt_ready_ev = nullptr; }
        if (ckpt_ver_ev != nullptr) { (void) cudaEventDestroy(ckpt_ver_ev); ckpt_ver_ev = nullptr; }
        if (mtp_prefill_order_ev != nullptr) { (void) cudaEventDestroy(mtp_prefill_order_ev); mtp_prefill_order_ev = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (s3_stage_done_ev[b] != nullptr) { (void) cudaEventDestroy(s3_stage_done_ev[b]); s3_stage_done_ev[b] = nullptr; }
            if (s3_mtp_done_ev[b] != nullptr) { (void) cudaEventDestroy(s3_mtp_done_ev[b]); s3_mtp_done_ev[b] = nullptr; }
            s3_stage_done_rec[b] = false;
            s3_mtp_done_rec[b] = false;
            if (zc_compute_done_ev[b] != nullptr) { (void) cudaEventDestroy(zc_compute_done_ev[b]); zc_compute_done_ev[b] = nullptr; }
            if (zc_p2p_done_ev[b] != nullptr) { (void) cudaEventDestroy(zc_p2p_done_ev[b]); zc_p2p_done_ev[b] = nullptr; }
            if (zc_stage_done_ev[b] != nullptr) { (void) cudaEventDestroy(zc_stage_done_ev[b]); zc_stage_done_ev[b] = nullptr; }
            zc_compute_done_rec[b] = false;
            zc_p2p_done_rec[b] = false;
            zc_stage_done_rec[b] = false;
            h2d_done_rec[b] = false;
            if (ckpt_slice_ev[b] != nullptr) { (void) cudaEventDestroy(ckpt_slice_ev[b]); ckpt_slice_ev[b] = nullptr; }
            if (h_ckpt_ring[b] != nullptr) { (void) cudaFreeHost(h_ckpt_ring[b]); h_ckpt_ring[b] = nullptr; }
        }
        if (d_s3_r_alt != nullptr) { (void) cudaFree(d_s3_r_alt); d_s3_r_alt = nullptr; s3_r_alt_bytes = 0u; }
        s3_r_next_slot = 0;
        s3_r_active_slot = -1;
        s3_r_dbl_active = false;
        fused_exit_packed = false;
        fused_exit_packed_T = 0;
        fused_exit_packed_D = 0;
        fused_exit_packed_R = nullptr;
        zc_p2p_in_flight = false;
        zc_in_active = false;
        zc_in_ready_ev = nullptr;
        zc_active_slot = -1;
        zc_h2d_active_slot = -1;
        ckpt_snap_pending.store(false, std::memory_order_release);
        ckpt_ver_ev_pending.store(false, std::memory_order_release);
        for (int b = 0; b < 2; ++b) {
            if (d2h_done[b] != nullptr) { (void) cudaEventDestroy(d2h_done[b]); d2h_done[b] = nullptr; }
            if (h2d_done[b] != nullptr) { (void) cudaEventDestroy(h2d_done[b]); h2d_done[b] = nullptr; }
            if (unpack_done[b] != nullptr) { (void) cudaEventDestroy(unpack_done[b]); unpack_done[b] = nullptr; }
            for (int i = 0; i < kPfHandoffPiecesMax; ++i) {
                if (piece_ev[b][i] != nullptr) { (void) cudaEventDestroy(piece_ev[b][i]); piece_ev[b][i] = nullptr; }
            }
            if (h_bf16[b] != nullptr) {
                if (!h_bf16_borrowed) {
                    (void) cudaFreeHost(h_bf16[b]);
                }
                h_bf16[b] = nullptr;
            }
            if (d_bf16_in[b] != nullptr) { (void) cudaFree(d_bf16_in[b]); d_bf16_in[b] = nullptr; }
            if (d_bf16_out[b] != nullptr) { (void) cudaFree(d_bf16_out[b]); d_bf16_out[b] = nullptr; }
            bf16_in_dev_cap_bytes[b] = 0;
            bf16_out_dev_cap_bytes[b] = 0;
            pack_done_rec[b] = false;
            d2h_in_flight[b] = false;
            unpack_done_rec[b] = false;
            h2d_prefetched[b] = false;
        }
        h_bf16_borrowed = false;
        last_d2h_buf = -1;
        p2p_in_flight[0] = false;
        p2p_in_flight[1] = false;
        last_p2p_slot = -1;
        packed_ce_in_active = false;
        packed_ce_in_slot = 0;
        packed_ce_in_mode = kPfFmtFp32;
        packed_ce_in_row_bytes = 0u;
        packed_ce_in_total_n = 0;
        packed_ce_in_pieces = 0;
        packed_ce_in_piece_ev = nullptr;
        packed_ce_in_ev = nullptr;
        packed_ce_used = false;
        bf16_host_cap_bytes = 0;
        if (d_shadow_arena != nullptr) { (void) cudaFree(d_shadow_arena); d_shadow_arena = nullptr; shadow_arena_bytes = 0; }
        shadow_active = false;
        bound_real_ss = nullptr;
        work_qsa.clear();

        if (d_draft_scratch != nullptr) {
            (void) cudaFree(d_draft_scratch);
            d_draft_scratch = nullptr;
            draft_scratch_bytes = 0;
        }
        (void) cudaGetLastError();
    }
};

template <>
void ExtDeleter<PrefillExt>::operator()(PrefillExt* p) const noexcept {
    if (p != nullptr) {
        p->free_all();
        delete p;
    }
}

void prefill_on_init_agx(ExtPtr<PrefillExt>& ext, int device, int64_t lb, int64_t le,
                         const strata::core::WeightTable& wt, int64_t chunk, std::string& err) {
    if (!ext) ext.reset(new PrefillExt());
    ext->device = device;
    ext->lb = lb;
    ext->le = le;
    ext->chunk = chunk;
    if (lb == 0) ext->stage_idx = 0;
    global_stage_hop_registry().register_stage(lb, device);

    // Prepare stage LoRA BEFORE pack_l2_persist() so static-merged BF16 weights land merged in L2 slabs.
    if (LoraRuntime::instance().loaded()) {
        std::string lora_err;
        if (!LoraRuntime::instance().prepare_stage(wt, device, lb, le, lora_err)) {
            err = lora_err;
            return;
        }
    }

    // prefill-opt Part C: Boot-time pre-quantized K_GRP=256 HC (down/up) & K_GRP=128 ssm_out/attn_output
    // (runs AFTER static LoRA merge; opt-in via STRATA_PF_HC_K256_PREQUANT / STRATA_PF_KGRP128_OUT_SM89).
    if (prefill_env().pf_hc_k256_prequant || prefill_env().pf_kgrp128_out_sm89) {
        cuda::pf_hc_k256_prequant_init_stage_agx(device, lb, le, wt);
    }
}

int64_t prefill_resolve_draft_kv_batch_agx(
    int64_t B,
    int64_t m_T,
    int64_t hc,
    bool q8,
    bool pf_gemm_w8a8_on,
    bool uncap_opt_in) noexcept {
    if (B <= 0 || hc <= 0) return 0;
    // Mandatory OOB guard: when q8 (MMQ) OR dense W8A8 is active, draft_kv projects nb * hc rows
    // through activation scratch sized for m_T rows. NEVER allow B * hc > m_T (prevents Xid 31).
    if (q8 || pf_gemm_w8a8_on) {
        if (m_T <= 0) return 0;
        const int64_t safe_b = (m_T / hc) & ~int64_t(63);
        if (safe_b < 64) return 0;
        return std::min<int64_t>(B, safe_b);
    }
    // !q8 && !pf_gemm_w8a8_on: FP16 Gemm::native uses pre-allocated scratch_/workspace_ (zero W8A8 alloc).
    if (uncap_opt_in) {
        return std::min<int64_t>(B, int64_t(2048));
    }
    return B;
}

int64_t prefill_cap_draft_kv_batch_agx(int64_t B, int64_t m_T, int64_t hc, bool q8) noexcept {
    const auto& penv = prefill_env();
    return prefill_resolve_draft_kv_batch_agx(B, m_T, hc, q8, penv.pf_gemm_w8a8_on, penv.pf_draft_kv_uncap);
}

void prefill_register_r_base_agx(
    ExtPtr<PrefillExt>& ext,
    float* r_ptr,
    int64_t cap_T,
    int64_t D,
    bool layout_eligible) noexcept {
    if (!ext) return;
    std::lock_guard<std::mutex> lk(ext->h2d_mu);
    ext->r_slot0_ptr = r_ptr;
    ext->r_slot0_cap_T = cap_T > 0 ? cap_T : 0;
    ext->r_slot0_D = D > 0 ? D : 0;
    ext->zc_layout_eligible = layout_eligible && (r_ptr != nullptr) && (cap_T > 0) &&
                              (prefill_env().pf_cuda_graph == 0);
    ext->zc_run_eligible = ext->zc_layout_eligible;
}

void prefill_zc_begin_run_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>* next_ext,
    float* r_orig,
    int64_t cap_T,
    int64_t run_max_T,
    int64_t D,
    void* stream,
    bool is_downstream,
    bool run_eligible) noexcept {
    if (!ext) return;
    if (next_ext != nullptr && *next_ext) {
        ext->link_next_stage(next_ext->get());
        if (ext->lb == 0) ext->stage_idx = 0;
        (*next_ext)->stage_idx = ext->stage_idx + 1;
    }
    std::lock_guard<std::mutex> lk(ext->h2d_mu);
    ext->r_slot0_ptr = r_orig;
    ext->r_slot0_cap_T = cap_T > 0 ? cap_T : 0;
    ext->r_slot0_D = D > 0 ? D : 0;
    ext->last_cs = static_cast<cudaStream_t>(stream);
    ext->shadow_flush_issued = false;
    ext->zc_active_slot = -1;
    ext->zc_h2d_active_slot = -1;
    ext->s3_r_active_slot = -1;
    ext->s3_r_dbl_active = false;
    ext->fused_exit_packed = false;
    ext->pieced_active_slot = -1;
    ext->last_finished_send_mode = 0;
    ext->cur_hand_slot = -1;
    const bool ok = run_eligible && (r_orig != nullptr) && (cap_T > 0) &&
                    (prefill_env().pf_cuda_graph == 0);
    ext->zc_layout_eligible = ok;
    ext->zc_run_eligible = ok;
    if (!is_downstream) {
        ext->r_run_max_T = std::clamp<int64_t>(run_max_T, 0, ext->r_slot0_cap_T);
    } else if (ext->prev_stage != nullptr && ext->prev_stage->r_run_max_T > 0) {
        ext->r_run_max_T = std::clamp<int64_t>(
            std::max<int64_t>(run_max_T, ext->prev_stage->r_run_max_T), 0, ext->r_slot0_cap_T);
    } else {
        ext->r_run_max_T = std::clamp<int64_t>(run_max_T, 0, ext->r_slot0_cap_T);
    }
}

void prefill_zc_leave_run_agx(
    ExtPtr<PrefillExt>& ext,
    float*& r_ref,
    float* r_orig,
    void* stream) noexcept {
    r_ref = r_orig;
    if (!ext) return;
    if (ext->zc_h2d_active_slot >= 0) {
        const int hslot = ext->zc_h2d_active_slot & 1;
        ext->zc_h2d_active_slot = -1;
        if (stream != nullptr && ext->unpack_done[hslot] != nullptr) {
            const strata::core::OnDevice on(ext->device);
            const cudaStream_t cs = static_cast<cudaStream_t>(stream);
            cudaEvent_t mtp_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                if (ext->s3_mtp_done_rec[hslot] && ext->s3_mtp_done_ev[hslot] != nullptr) {
                    mtp_ev = ext->s3_mtp_done_ev[hslot];
                }
            }
            if (mtp_ev != nullptr) (void) cudaStreamWaitEvent(cs, mtp_ev, 0);
            if (cudaEventRecord(ext->unpack_done[hslot], cs) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->unpack_done_rec[hslot] = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (ext->next_stage == nullptr && ext->zc_active_slot >= 0 && stream != nullptr) {
        const int s = ext->zc_active_slot & 1;
        const strata::core::OnDevice on(ext->device);
        if (ext->zc_stage_done_ev[s] != nullptr) {
            if (cudaEventRecord(ext->zc_stage_done_ev[s], static_cast<cudaStream_t>(stream)) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->zc_stage_done_rec[s] = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (ext->next_stage == nullptr && ext->s3_r_active_slot >= 0 && stream != nullptr) {
        const int s = ext->s3_r_active_slot & 1;
        const strata::core::OnDevice on(ext->device);
        if (ext->s3_stage_done_ev[s] != nullptr) {
            if (cudaEventRecord(ext->s3_stage_done_ev[s], static_cast<cudaStream_t>(stream)) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->s3_stage_done_rec[s] = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    ext->zc_active_slot = -1;
    ext->s3_r_active_slot = -1;
    ext->s3_r_dbl_active = false;
    ext->fused_exit_packed = false;
    ext->pieced_active_slot = -1;
    ext->last_finished_send_mode = 0;
    ext->cur_hand_slot = -1;
}

int prefill_s3_begin_chunk_agx(
    ExtPtr<PrefillExt>& ext,
    float*& dst_R,
    const float* hand_in,
    int64_t T,
    int64_t D,
    void* stream,
    std::string& err) noexcept {
    if (!ext || !prefill_env().pf_zero_sync_s3) return 0;
    ext->s3_r_active_slot = -1;
    ext->s3_r_dbl_active = false;
    if (ext->next_stage != nullptr || ext->prev_stage == nullptr || !ext->zc_run_eligible ||
        ext->zc_in_active || stream == nullptr || T <= 0 || D <= 0 || ext->r_slot0_ptr == nullptr) {
        return 0;
    }
    // Never flip m.R if upstream NVLink P2P wrote directly into r_slot0_ptr (`hand_in == r_slot0_ptr`).
    if (hand_in != nullptr && hand_in == ext->r_slot0_ptr && !ext->bf16_in_active) {
        return 0;
    }
    const int64_t alloc_T = std::min<int64_t>(
        std::max<int64_t>(T, ext->r_run_max_T),
        ext->r_slot0_cap_T > 0 ? ext->r_slot0_cap_T : T);
    if (alloc_T < T) return 0;
    const size_t alloc_bytes = static_cast<size_t>(alloc_T) * static_cast<size_t>(D) * sizeof(float);
    bool floor_blocked = false;
    if (!ext->ensure_s3_events(err)) return -1;
    if (!ext->ensure_s3_r_alt(alloc_bytes, floor_blocked)) {
        if (floor_blocked && !ext->s3_r_floor_warned) {
            ext->s3_r_floor_warned = true;
            std::fprintf(stderr,
                         "strata-agx prefill: STRATA_PF_ZERO_SYNC_S3=1 double-buffered Stage-3 m.R skipped on GPU%d "
                         "(free VRAM below 600 MiB floor for %.2f MiB); keeping synchronous Stage-3\n",
                         ext->device, static_cast<double>(alloc_bytes) / (1024.0 * 1024.0));
        }
        return 0;
    }

    const int slot = ext->s3_r_next_slot & 1;
    ext->s3_r_next_slot ^= 1;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const strata::core::OnDevice on(ext->device);
    {
        cudaEvent_t mtp_ev = nullptr;
        {
            std::lock_guard<std::mutex> lk(ext->h2d_mu);
            if (ext->s3_mtp_done_rec[slot] && ext->s3_mtp_done_ev[slot] != nullptr) {
                mtp_ev = ext->s3_mtp_done_ev[slot];
            }
        }
        if (mtp_ev != nullptr && cudaStreamWaitEvent(cs, mtp_ev, 0) != cudaSuccess) {
            err = std::string("prefill_agx: Stage-3 s3_mtp_done_ev wait failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
    }
    dst_R = (slot == 0) ? ext->r_slot0_ptr : ext->d_s3_r_alt;
    ext->s3_r_active_slot = slot;
    ext->s3_r_dbl_active = true;
    return 1;
}

bool prefill_mark_mtp_prefill_done_agx(
    ExtPtr<PrefillExt>& ext,
    void* mtp_stream,
    int64_t p0,
    int64_t T,
    int64_t first_needed,
    std::string& err) noexcept {
    if (!ext || mtp_stream == nullptr) return true;
    int slot = -1;
    if (ext->s3_r_dbl_active && ext->s3_r_active_slot >= 0) {
        slot = ext->s3_r_active_slot & 1;
    } else if (ext->zc_h2d_active_slot >= 0) {
        slot = ext->zc_h2d_active_slot & 1;
    } else {
        return true;
    }
    if (p0 + T <= first_needed) return true;
    const strata::core::OnDevice on(ext->device);
    if (!ext->ensure_s3_events(err)) return false;
    if (cudaEventRecord(ext->s3_mtp_done_ev[slot], static_cast<cudaStream_t>(mtp_stream)) != cudaSuccess) {
        err = std::string("prefill_agx: Stage-3 s3_mtp_done_ev record failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        ext->s3_mtp_done_rec[slot] = true;
    }
    return true;
}

bool prefill_try_fused_exit_pack_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    float* R,
    const float* bo,
    const float* inj,
    int64_t inj_ld,
    int64_t T,
    int64_t N,
    int64_t HC,
    void* stream) noexcept {
    if (!ext || !next_ext || R == nullptr || bo == nullptr || inj == nullptr || stream == nullptr ||
        T <= 0 || N <= 0 || HC <= 0) {
        return false;
    }
    const auto& penv = prefill_env();
    // Strict gate: opt-in only, NEVER under P2P_DIRECT=2 (0 MiB d_bf16_out) or non-BF16 handoff or SM86 WC.
    if (!penv.pf_exit_fuse_pack || penv.pf_p2p_direct == 2 ||
        penv.pf_handoff_bf16 != kPfFmtRawBf16 || penv.sm86_pf_handoff_wc > 0) {
        return false;
    }
    const int64_t D = N * HC;
    const size_t total_bytes = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(uint16_t);
    constexpr int kOutSlot = 0;
    const strata::core::OnDevice on(ext->device);
    if (ext->d_bf16_out[kOutSlot] == nullptr || ext->bf16_out_dev_cap_bytes[kOutSlot] < total_bytes) {
        if (!pf_fp32_vram_floor_ok(ext->device, total_bytes)) return false;
        std::string alloc_err;
        if (!ext->ensure_bf16_producer(kOutSlot, total_bytes, /*pieces=*/0, /*need_host=*/false, alloc_err)) {
            return false;
        }
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (ext->last_d2h_buf >= 0 && ext->d2h_in_flight[ext->last_d2h_buf] &&
        ext->d2h_done[ext->last_d2h_buf] != nullptr) {
        if (cudaStreamWaitEvent(cs, ext->d2h_done[ext->last_d2h_buf], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const int prev_p2p = (ext->cur_hand_slot >= 0) ? (ext->cur_hand_slot ^ 1) : ext->last_p2p_slot;
    if (prev_p2p >= 0 && ext->p2p_in_flight[prev_p2p] && ext->p2p_ev[prev_p2p] != nullptr) {
        if (cudaStreamWaitEvent(cs, ext->p2p_ev[prev_p2p], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (ext->last_p2p_slot >= 0 && ext->last_p2p_slot != prev_p2p &&
        ext->p2p_in_flight[ext->last_p2p_slot] && ext->p2p_ev[ext->last_p2p_slot] != nullptr) {
        if (cudaStreamWaitEvent(cs, ext->p2p_ev[ext->last_p2p_slot], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (!cuda::try_gr_write_and_pack_bf16_agx(
            R, bo, inj, inj_ld, reinterpret_cast<uint16_t*>(ext->d_bf16_out[kOutSlot]), T, N, HC, stream)) {
        return false;
    }
    ext->fused_exit_packed = true;
    ext->fused_exit_packed_slot = kOutSlot;
    ext->fused_exit_packed_T = T;
    ext->fused_exit_packed_D = D;
    ext->fused_exit_packed_R = R;
    return true;
}

bool prefill_arm_ckpt_stream_ev_agx(
    ExtPtr<PrefillExt>& ext,
    void* pf_stream,
    void* ver_stream,
    std::string& err) noexcept {
    if (!ext) return false;
    {
        // Prevent ckpt_ready_ev aliasing if an async stage checkpoint worker is still draining.
        std::lock_guard<std::mutex> lk(ext->ckpt_mu);
        if (!ext->join_ckpt_locked(err)) return false;
    }
    const strata::core::OnDevice on(ext->device);
    if (ext->ckpt_ready_ev == nullptr) {
        const cudaError_t ce = cudaEventCreateWithFlags(&ext->ckpt_ready_ev, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: ckpt_ready_ev creation failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(ce), cudaGetErrorString(ce));
            err = buf;
            return false;
        }
    }
    if (pf_stream != nullptr) {
        const cudaStream_t pf_cs = static_cast<cudaStream_t>(pf_stream);
        const cudaError_t re = cudaEventRecord(ext->ckpt_ready_ev, pf_cs);
        if (re != cudaSuccess) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: ckpt_ready_ev record failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(re), cudaGetErrorString(re));
            err = buf;
            return false;
        }
        (void) cudaStreamQuery(pf_cs);
        ext->ckpt_snap_pending.store(true, std::memory_order_release);
    } else {
        ext->ckpt_snap_pending.store(false, std::memory_order_release);
    }
    if (ver_stream != nullptr && ver_stream != pf_stream) {
        if (ext->ckpt_ver_ev == nullptr) {
            const cudaError_t ce = cudaEventCreateWithFlags(&ext->ckpt_ver_ev, cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                char buf[192];
                std::snprintf(buf, sizeof(buf),
                              "prefill_agx: ckpt_ver_ev creation failed: dev=%d err=%d (%s)",
                              ext->device, static_cast<int>(ce), cudaGetErrorString(ce));
                err = buf;
                return false;
            }
        }
        const cudaStream_t ver_cs = static_cast<cudaStream_t>(ver_stream);
        const cudaError_t re = cudaEventRecord(ext->ckpt_ver_ev, ver_cs);
        if (re != cudaSuccess) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: ckpt_ver_ev record failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(re), cudaGetErrorString(re));
            err = buf;
            return false;
        }
        (void) cudaStreamQuery(ver_cs);
        ext->ckpt_ver_ev_pending.store(true, std::memory_order_release);
    } else {
        ext->ckpt_ver_ev_pending.store(false, std::memory_order_release);
    }
    return true;
}

void prefill_note_tail_force_mask_agx(uint32_t mask) noexcept {
    if (!pf_pp4_async_tail_sync_enabled() || mask == 0u) return;
    pf_pieced_tail_telemetry().note_force_mask(mask);
}

int prefill_zc_tail_sync_agx(
    ExtPtr<PrefillExt>& ext,
    bool is_downstream,
    bool has_next,
    bool force_full_sync,
    void* stream,
    std::string& err) noexcept {
    if (!ext || stream == nullptr) return 0;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    // Record deferred non-P2P zero-copy H2D consumer-done event now that chunk compute + draft_kv finished.
    // Under STRATA_PF_PP4_ASYNC_TAIL_SYNC=1 on the final stage, sync only unpack_done[hslot^1]
    // (1-chunk-deep async consumer tail sync) and return 1 so the consumer worker overlaps immediately.
    if (ext->zc_h2d_active_slot >= 0) {
        const int hslot = ext->zc_h2d_active_slot & 1;
        ext->zc_h2d_active_slot = -1;
        if (ext->unpack_done[hslot] != nullptr) {
            const strata::core::OnDevice on(ext->device);
            cudaEvent_t mtp_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                if (ext->s3_mtp_done_rec[hslot] && ext->s3_mtp_done_ev[hslot] != nullptr) {
                    mtp_ev = ext->s3_mtp_done_ev[hslot];
                }
            }
            if (mtp_ev != nullptr && cudaStreamWaitEvent(cs, mtp_ev, 0) != cudaSuccess) {
                err = std::string("prefill_agx: async H2D mtp wait before unpack_done failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (cudaEventRecord(ext->unpack_done[hslot], cs) != cudaSuccess) {
                err = std::string("prefill_agx: async H2D unpack_done record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            (void) cudaStreamQuery(cs);
            const int prev_h = hslot ^ 1;
            cudaEvent_t prev_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->unpack_done_rec[hslot] = true;
                if (ext->unpack_done_rec[prev_h] && ext->unpack_done[prev_h] != nullptr) {
                    prev_ev = ext->unpack_done[prev_h];
                }
            }
            if (prefill_should_async_h2d_tail_sync_agx(
                    pf_pp4_async_tail_sync_enabled(), is_downstream, has_next, force_full_sync, true)) {
                if (prev_ev != nullptr && cudaEventSynchronize(prev_ev) != cudaSuccess) {
                    err = std::string("prefill_agx: async H2D prev-slot tail sync failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return -1;
                }
                ext->s3_r_active_slot = -1;
                ext->s3_r_dbl_active = false;
                static std::atomic<bool> logged_h2d_tail{false};
                if (!logged_h2d_tail.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                                 "strata-agx prefill: async H2D 1-chunk consumer tail sync active "
                                 "(STRATA_PF_PP4_ASYNC_TAIL_SYNC=1, stage=%d, GPU%d)\n",
                                 ext->stage_idx, ext->device);
                }
                return 1;
            }
        }
    }

    if (ext->zc_active_slot < 0) {
        // Opt-in Stage-3 double-buffered m.R zero-sync tail (`STRATA_PF_ZERO_SYNC_S3=1`):
        // Record s3_stage_done_ev[slot] AFTER layers + on_chunk/draft_kv, then sync ONLY prev_slot (slot^1).
        if (!has_next && ext->s3_r_dbl_active && ext->s3_r_active_slot >= 0) {
            const int s3_slot = ext->s3_r_active_slot & 1;
            const strata::core::OnDevice on(ext->device);
            if (!ext->ensure_s3_events(err)) return -1;
            if (cudaEventRecord(ext->s3_stage_done_ev[s3_slot], cs) != cudaSuccess) {
                err = std::string("prefill_agx: Stage-3 s3_stage_done_ev record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            (void) cudaStreamQuery(cs);
            cudaEvent_t prev_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->s3_stage_done_rec[s3_slot] = true;
                const int prev_s = s3_slot ^ 1;
                if (ext->s3_stage_done_rec[prev_s] && ext->s3_stage_done_ev[prev_s] != nullptr) {
                    prev_ev = ext->s3_stage_done_ev[prev_s];
                }
            }
            ext->s3_r_active_slot = -1;
            ext->s3_r_dbl_active = false;
            if (!is_downstream || force_full_sync) {
                return 0;
            }
            if (prev_ev != nullptr && cudaEventSynchronize(prev_ev) != cudaSuccess) {
                err = std::string("prefill_agx: Stage-3 prev-slot tail sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            return 1;
        }
        // Opt-in PP4 1-chunk async tail sync for 4-piece P2P DMA CE (`STRATA_PF_PP4_ASYNC_TAIL_SYNC=1`):
        // Uses ext->pieced_active_slot recorded in begin_agx (NEVER post-toggle hand_buf_), records
        // pieced_tail_ev[pslot] on m.cs, and syncs ONLY pieced_tail_ev[pslot^1] (chunk k-2).
        const bool pieced_enabled = pf_pp4_async_tail_sync_enabled();
        if (has_next && ext->pieced_active_slot >= 0) {
            const int pslot = ext->pieced_active_slot & 1;
            const int finished_mode = ext->last_finished_send_mode;
            ext->pieced_active_slot = -1;
            ext->last_finished_send_mode = 0;
            const bool next_p2p = (ext->next_stage != nullptr && ext->next_stage->bf16_in_p2p);
            const bool mode_early = (finished_mode == kPfSendModePiecedP2pEarly ||
                                     ext->pending_send_mode == kPfSendModePiecedP2pEarly);
            const bool pieced_ok =
                pieced_enabled && is_downstream && !force_full_sync && next_p2p && mode_early;
            if (!pieced_ok) {
                if (pieced_enabled && is_downstream) {
                    uint32_t mbits = 0u;
                    if (force_full_sync) mbits |= PfPiecedTailTelemetry::kMissForceFull;
                    if (!next_p2p) mbits |= PfPiecedTailTelemetry::kMissNextNotP2p;
                    if (!mode_early) mbits |= PfPiecedTailTelemetry::kMissModeNotEarly;
                    pf_pieced_tail_telemetry().record_miss(mbits);
                }
                return 0;
            }
            const strata::core::OnDevice on(ext->device);
            if (!ext->ensure_pieced_tail_events(err)) return -1;
            if (cudaEventRecord(ext->pieced_tail_ev[pslot], cs) != cudaSuccess) {
                err = std::string("prefill_agx: pieced P2P pieced_tail_ev record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            (void) cudaStreamQuery(cs);
            const int prev_s = pslot ^ 1;
            cudaEvent_t prev_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->pieced_tail_rec[pslot] = true;
                if (ext->pieced_tail_rec[prev_s] && ext->pieced_tail_ev[prev_s] != nullptr) {
                    prev_ev = ext->pieced_tail_ev[prev_s];
                }
            }
            if (prev_ev != nullptr && cudaEventSynchronize(prev_ev) != cudaSuccess) {
                err = std::string("prefill_agx: pieced P2P prev-slot tail sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            pf_pieced_tail_telemetry().record_hit();
            static std::atomic<bool> logged_pieced_tail{false};
            if (!logged_pieced_tail.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-agx prefill: PP4 1-chunk async tail sync active "
                             "(STRATA_PF_PP4_ASYNC_TAIL_SYNC=1, pieced P2P DMA CE, stage=%d, GPU%d)\n",
                             ext->stage_idx, ext->device);
            }
            return 1;
        }
        if (pieced_enabled && is_downstream && has_next) {
            uint32_t mbits = PfPiecedTailTelemetry::kMissNoPiecedSlot;
            if (force_full_sync) mbits |= PfPiecedTailTelemetry::kMissForceFull;
            pf_pieced_tail_telemetry().record_miss(mbits);
        }
        return 0;
    }
    if (pf_pp4_async_tail_sync_enabled() && is_downstream && has_next) {
        pf_pieced_tail_telemetry().record_miss(PfPiecedTailTelemetry::kMissZcPath);
    }
    const int slot = ext->zc_active_slot & 1;

    // On Stage N-1 (last stage), record zc_stage_done_ev[slot] AFTER layers + on_chunk/draft_kv.
    if (!has_next) {
        const strata::core::OnDevice on(ext->device);
        if (!ext->ensure_zc_events(err)) return -1;
        if (cudaEventRecord(ext->zc_stage_done_ev[slot], cs) != cudaSuccess) {
            err = std::string("prefill_agx: zero-copy stage_done record failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        (void) cudaStreamQuery(cs);
        {
            std::lock_guard<std::mutex> lk(ext->h2d_mu);
            ext->zc_stage_done_rec[slot] = true;
        }
    }

    // 1-chunk-deep async tail sync on downstream stages (S1, S2, S3):
    // Sync ONLY the previous chunk's (slot ^ 1) completion event instead of blocking on the current
    // chunk's m.cs. Keeps GPU queue depth bounded to <= 1 chunk ahead (zero event overwrite, zero
    // CPU runaway) while eliminating the ~1-2 ms inter-chunk CPU launch bubble on S1/S2/S3.
    const bool allow_tail_async =
        is_downstream && !force_full_sync &&
        (has_next || prefill_env().pf_async_ckpt_mode >= 2);
    if (!allow_tail_async) {
        // Clear zc_active_slot so ~PfZcRGuard doesn't double-record; fall back to upstream stream sync.
        ext->zc_active_slot = -1;
        return 0;
    }

    const int prev_slot = slot ^ 1;
    cudaEvent_t prev_ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        if (has_next) {
            if (ext->zc_compute_done_rec[prev_slot] && ext->zc_compute_done_ev[prev_slot] != nullptr) {
                prev_ev = ext->zc_compute_done_ev[prev_slot];
            }
        } else {
            if (ext->zc_stage_done_rec[prev_slot] && ext->zc_stage_done_ev[prev_slot] != nullptr) {
                prev_ev = ext->zc_stage_done_ev[prev_slot];
            }
        }
    }
    ext->zc_active_slot = -1;
    if (prev_ev != nullptr) {
        const strata::core::OnDevice on(ext->device);
        if (cudaEventSynchronize(prev_ev) != cudaSuccess) {
            err = std::string("prefill_agx: zero-copy prev-slot tail sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
    }
    return 1;
}

bool prefill_can_skip_final_sync_agx(
    const ExtPtr<PrefillExt>& ext,
    int64_t done,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due) noexcept {
    if (!ext || ext->prev_stage == nullptr || ext->next_stage != nullptr) return false;
    const bool mode_ok =
        (prefill_env().pf_async_ckpt_mode >= 2) ||
        (prefill_env().pf_zero_sync_s3 && ext->s3_r_dbl_active);
    if (!mode_ok) return false;
    // When shadow_active is true, prefill_final_stage_ckpt_agx snapshots on GPU via D2D + event.
    // When shadow_active is false (e.g. prompt_cache_every==0 or no checkpoint due yet), skip sync
    // iff no synchronous checkpoint is due at `done`.
    if (!ext->shadow_active && on_stage_ckpt_due && on_stage_ckpt_due(done) != 0) return false;
    return true;
}

bool prefill_can_skip_draft_sync_agx(const ExtPtr<PrefillExt>& ext) noexcept {
    if (!ext || ext->prev_stage == nullptr || ext->next_stage != nullptr) return false;
    return prefill_env().pf_async_ckpt_mode >= 2 ||
           (prefill_env().pf_zero_sync_s3 && ext->s3_r_dbl_active);
}

bool prefill_order_mtp_prefill_agx(
    ExtPtr<PrefillExt>& ext,
    void* pf_stream,
    void* mtp_stream,
    int64_t p0,
    int64_t T,
    int64_t first_needed,
    std::string& err) noexcept {
    if (!ext || mtp_stream == nullptr) return true;
    if (prefill_env().pf_async_ckpt_mode < 2 &&
        !(prefill_env().pf_zero_sync_s3 && ext->s3_r_dbl_active)) return true;
    cudaStream_t pf_s = (ext->last_cs != nullptr) ? ext->last_cs : static_cast<cudaStream_t>(pf_stream);
    if (pf_s == nullptr || pf_s == static_cast<cudaStream_t>(mtp_stream)) return true;
    // On early chunks where cur_mtp.prefill reads zero R_rows cells, no GPU cross-stream wait is needed.
    if (p0 + T <= first_needed) return true;
    const strata::core::OnDevice on(ext->device);
    if (ext->mtp_prefill_order_ev == nullptr &&
        cudaEventCreateWithFlags(&ext->mtp_prefill_order_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = std::string("prefill_agx: mtp_prefill_order_ev creation failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaEventRecord(ext->mtp_prefill_order_ev, pf_s) != cudaSuccess ||
        cudaStreamWaitEvent(static_cast<cudaStream_t>(mtp_stream), ext->mtp_prefill_order_ev, 0) != cudaSuccess) {
        err = std::string("prefill_agx: mtp_prefill GPU event ordering failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool prefill_final_stage_ckpt_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t done,
    void* stream,
    const std::function<bool(int64_t, std::string&)>& on_stage_chunk,
    std::string& err,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due) noexcept {
    if (prefill_env().pf_async_ckpt_mode >= 2) {
        return !on_stage_chunk || prefill_async_ckpt_submit_agx(ext, done, stream, on_stage_chunk, err, on_stage_ckpt_due);
    }
    if (!prefill_async_ckpt_barrier_up_to_agx(ext, done, err, on_stage_ckpt_due, stream)) return false;
    return !on_stage_chunk || on_stage_chunk(done, err);
}

void prefill_register_host_hand_agx(
    ExtPtr<PrefillExt>& ext,
    void* hand0,
    void* hand1,
    size_t slot_bytes) noexcept {
    if (!ext) return;
    if (ext->h_bf16_borrowed && (ext->upstream_hand[0] != hand0 || ext->upstream_hand[1] != hand1)) {
        ext->h_bf16[0] = nullptr;
        ext->h_bf16[1] = nullptr;
        ext->h_bf16_borrowed = false;
        ext->bf16_host_cap_bytes = 0u;
    }
    ext->upstream_hand[0] = hand0;
    ext->upstream_hand[1] = hand1;
    ext->upstream_hand_bytes = (hand0 != nullptr && hand1 != nullptr) ? slot_bytes : 0u;
}

void prefill_on_destroy_agx(ExtPtr<PrefillExt>& ext) noexcept {
    ext.reset();
}

int64_t prefill_guard_read_win_max_t_agx(int n_stages, int ver_max_t, int spec_s, int64_t requested) noexcept {
    // Multi-stage --layer-split invariant: keep STRATA_READ_WIN_MAX_T=0 when ver.max_t() > S
    // so read_windows never emits T > S and misaligns turn_at across stage boundaries.
    if (n_stages > 1 && ver_max_t > spec_s) return 0;
    return requested;
}

int64_t prefill_resolve_pp4_micro_chunk_agx(const ExtPtr<PrefillExt>& ext, int64_t n_tokens,
                                            int64_t default_chunk, int n_stages) noexcept {
    (void) ext;
    if (prefill_env().pp4_ramp_chunks > 0 || prefill_env().prefill_tail_balance) return default_chunk;
    int64_t cfg = prefill_env().pp4_micro_chunk_val;
    if (cfg <= 0 && env().pp4_micro_chunk) cfg = 1;
    if (cfg <= 0 || n_stages < 2 || default_chunk <= 512) return default_chunk;

    // Auto PP4 mode (cfg == 1): require 4+ stages, n_tokens > 2048, and default_chunk >= 4096;
    // return 2048 directly (no ceil(n/4) shatter below 2048; short prompts n <= 2048 stay untouched).
    // Explicit mode (cfg >= 512): require n_tokens > cfg and cap at align64(cfg), snapped when
    // prefill CUDA graphs are enabled.
    int64_t resolved = default_chunk;
    if (cfg == 1) {
        if (n_stages < 4 || n_tokens <= 2048 || default_chunk < 4096) return default_chunk;
        resolved = 2048;
    } else if (cfg >= 512) {
        if (n_tokens <= cfg) return default_chunk;
        resolved = std::min(default_chunk, ((cfg + 63) / 64) * 64);
    } else {
        return default_chunk;
    }
    if (prefill_env().pf_cuda_graph > 0) {
        resolved = prefill_graph_snap_chunk_t(resolved);
    }

    if (resolved < default_chunk) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-agx prefill: PP4 micro-chunk active (STRATA_PP4_MICRO_CHUNK=%lld, "
                         "stages=%d, n=%lld: chunk %lld -> %lld)\n",
                         static_cast<long long>(cfg), n_stages, static_cast<long long>(n_tokens),
                         static_cast<long long>(default_chunk), static_cast<long long>(resolved));
        }
    }
    return resolved;
}

inline size_t pf_handoff_row_bytes_for(int fmt_mode, int64_t D) noexcept {
    if (fmt_mode == kPfFmtFp32) {
        return static_cast<size_t>(D) * sizeof(float);
    }
    if (fmt_mode == kPfFmtRawBf16) {
        return static_cast<size_t>(D) * sizeof(uint16_t);
    }
    return static_cast<size_t>(cuda::pf_handoff_layout_pow2_fp16(D).row_bytes);
}

inline bool pf_handoff_unpack_dispatch(int fmt_mode, const uint8_t* src_packed, float* dst_R,
                                       int64_t T, int64_t D, void* stream) noexcept {
    if (fmt_mode == kPfFmtFp32) {
        return cudaMemcpyAsync(dst_R, src_packed,
                               static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float),
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)) == cudaSuccess;
    }
    if (fmt_mode == kPfFmtRawBf16) {
        return cuda::try_handoff_unpack_bf16(reinterpret_cast<const uint16_t*>(src_packed), dst_R, T * D, stream);
    }
    return cuda::try_handoff_unpack_pow2_fp16_prefill(src_packed, dst_R, T, D, stream);
}

inline bool pf_handoff_pack_dispatch(int fmt_mode, const float* src_R, uint8_t* dst_packed,
                                     int64_t T, int64_t D, void* stream) noexcept {
    if (fmt_mode == kPfFmtFp32) {
        return cudaMemcpyAsync(dst_packed, src_R,
                               static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float),
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)) == cudaSuccess;
    }
    if (fmt_mode == kPfFmtRawBf16) {
        return cuda::try_handoff_pack_bf16(src_R, reinterpret_cast<uint16_t*>(dst_packed), T * D, stream);
    }
    return cuda::try_handoff_pack_pow2_fp16_prefill(src_R, dst_packed, T, D, stream);
}

namespace {

bool enqueue_zc_p2p_transfer_agx(
    PrefillExt* ext,
    PrefillExt* next_ext,
    const float* src_r,
    void* dst_ptr,
    int src_slot,
    int dst_slot,
    int64_t T,
    int64_t D,
    size_t total_bytes,
    bool prefer_ce,
    bool& out_used_ce,
    std::string& err) noexcept {
    out_used_ce = false;
    cudaEvent_t dst_free_ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
        if (next_ext->zc_p2p_done_rec[dst_slot] && next_ext->zc_p2p_done_ev[dst_slot] != nullptr) {
            dst_free_ev = next_ext->zc_p2p_done_ev[dst_slot];
        } else if (next_ext->zc_stage_done_rec[dst_slot] && next_ext->zc_stage_done_ev[dst_slot] != nullptr) {
            dst_free_ev = next_ext->zc_stage_done_ev[dst_slot];
        }
    }

    const strata::core::OnDevice on_s(ext->device);
    cudaStream_t p2p_s = nullptr;
    bool use_ce = prefer_ce;
    if (use_ce) {
        std::string ce_init_err;
        if (global_pf_p2p_pieced_dma_ce_router().ensure_device(ext->device, ce_init_err)) {
            p2p_s = static_cast<cudaStream_t>(global_pf_p2p_pieced_dma_ce_router().get_p2p_stream(ext->device));
        }
        if (p2p_s == nullptr) use_ce = false;
    }
    if (!use_ce) {
        if (ext->p2p_stream == nullptr && !ext->create_p2p_stream_on_prefill_ctx()) {
            err = std::string("prefill_agx: zero-copy BAR1-P2P p2p_stream creation failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        p2p_s = ext->p2p_stream;
    }

    if (cudaStreamWaitEvent(p2p_s, ext->zc_compute_done_ev[src_slot], 0) != cudaSuccess) {
        err = std::string("prefill_agx: zero-copy P2P compute_done wait failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (dst_free_ev != nullptr && cudaStreamWaitEvent(p2p_s, dst_free_ev, 0) != cudaSuccess) {
        err = std::string("prefill_agx: zero-copy P2P dst_free wait failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }

    bool copy_ok = false;
    if (use_ce) {
        copy_ok = (cudaMemcpyPeerAsync(dst_ptr, next_ext->device, src_r, ext->device, total_bytes, p2p_s) == cudaSuccess);
    } else {
        copy_ok = cuda::try_bar1_p2p_push_fp32_publish_agx(
            src_r, static_cast<float*>(dst_ptr), T * D,
            nullptr, nullptr, 0u, nullptr, p2p_s);
    }
    if (!copy_ok || cudaEventRecord(ext->zc_p2p_done_ev[src_slot], p2p_s) != cudaSuccess) {
        err = std::string("prefill_agx: zero-copy BAR1-P2P transfer/event failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(p2p_s);
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        ext->zc_p2p_done_rec[src_slot] = true;
    }
    ext->zc_p2p_in_flight = true;
    out_used_ce = use_ce;
    return true;
}

}  // namespace

int prefill_bf16_handoff_receive_agx(
    ExtPtr<PrefillExt>& ext,
    int hand_buf,
    float*& dst_R,
    int64_t c0,
    int64_t T,
    int64_t D,
    void* stream,
    std::string& err) noexcept {
    if (!ext) return 0;
    ext->cur_hand_slot = hand_buf & 1;

    // Fast path 0a: Zero-copy double-buffered BAR1-P2P consumer (Stages 1..3, +0.0 MiB VRAM, 0 D2D copies).
    if (ext->zc_in_active) {
        const int slot = ext->zc_in_slot & 1;
        const size_t row_bytes = static_cast<size_t>(D) * sizeof(float);
        const size_t need_bytes = static_cast<size_t>(c0 + T) * row_bytes;
        float* slot_base = nullptr;
        bool slot_ok = false;
        {
            std::lock_guard<std::mutex> lk(ext->h2d_mu);
            if (slot == 0) {
                slot_base = ext->r_slot0_ptr;
                slot_ok = (slot_base != nullptr) && (c0 >= 0) && (T > 0) &&
                          ((c0 + T) <= ext->r_slot0_cap_T);
            } else {
                slot_base = reinterpret_cast<float*>(ext->d_bf16_in[1]);
                slot_ok = (slot_base != nullptr) && (c0 >= 0) && (T > 0) &&
                          (ext->bf16_in_dev_cap_bytes[1] >= need_bytes);
            }
        }
        if (!slot_ok || !ext->zc_run_eligible || (c0 + T) > ext->zc_in_total_n) {
            err = "prefill_agx: zero-copy BAR1-P2P incoming slot invalid or out of bounds";
            return -1;
        }
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        if (ext->zc_in_ready_ev != nullptr && cudaStreamWaitEvent(cs, ext->zc_in_ready_ev, 0) != cudaSuccess) {
            err = std::string("prefill_agx: zero-copy BAR1-P2P ready wait failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (ext->next_stage != nullptr && ext->zc_p2p_done_rec[slot] && ext->zc_p2p_done_ev[slot] != nullptr) {
            if (cudaStreamWaitEvent(cs, ext->zc_p2p_done_ev[slot], 0) != cudaSuccess) {
                err = std::string("prefill_agx: zero-copy BAR1-P2P own-slot WAR wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
        dst_R = slot_base + static_cast<size_t>(c0) * static_cast<size_t>(D);
        ext->zc_active_slot = slot;
        if (c0 + T >= ext->zc_in_total_n) {
            ext->zc_in_active = false;
            ext->zc_in_ready_ev = nullptr;
        }
        return 1;
    }

    if (ext->sm86_pf_wc_in_active) {
        Sm86PfHandoffWcChannel* const chan = ext->sm86_pf_wc_in_chan;
        if (chan == nullptr || !chan->initialized() ||
            c0 < 0 || T <= 0 || (c0 + T) > ext->sm86_pf_wc_in_T ||
            D != ext->sm86_pf_wc_in_D) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC receive channel or bounds invalid";
            return -1;
        }
        if (chan->fault_flag() != 0u) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC watchdog fault latched on receive";
            return -1;
        }
        const bool is_last_slice = (c0 + T >= ext->sm86_pf_wc_in_T);
        const bool ok = chan->enqueue_recv_slice(
            dst_R, c0, T, ext->sm86_pf_wc_in_T,
            ext->sm86_pf_wc_in_slot, ext->sm86_pf_wc_in_gen,
            stream, is_last_slice);
        if (is_last_slice) {
            // Keep sm86_pf_wc_in_chan set until prefill_on_drain_agx / clear_in_agx so
            // post-stream-sync drain checks never miss a final-chunk watchdog fault.
            ext->sm86_pf_wc_in_active = false;
            ext->sm86_pf_wc_in_slot = 0;
            ext->sm86_pf_wc_in_gen = 0u;
            ext->sm86_pf_wc_in_T = 0;
            ext->sm86_pf_wc_in_D = 0;
        }
        if (!ok) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC enqueue_recv_slice failed";
            return -1;
        }
        return 1;
    }

    if (!ext->bf16_in_active) {
        // Fast path 0b (Ada zc_p2p): retired in favor of 4-piece STRATA_PF_P2P_PIECED_DMA_CE=1.
        constexpr bool kAdaZcP2pRetired = true;
        const int64_t ho_cfg = prefill_env().pf_handoff_bf16;
        const int p2p_direct_req = prefill_env().pf_p2p_direct;
        const bool p2p_pieced_req = env().pf_p2p_pieced_dma_ce;
        PrefillExt* const nxt = ext->next_stage;
        if (!kAdaZcP2pRetired && ho_cfg == 0 && (p2p_direct_req > 0 || p2p_pieced_req) &&
            ext->prev_stage == nullptr && nxt != nullptr &&
            ext->zc_run_eligible && nxt->zc_run_eligible &&
            ext->device != nxt->device && T > 0 && D > 0 &&
            T <= ext->r_slot0_cap_T && T <= nxt->r_slot0_cap_T &&
            partial_p2p_try_enable_hop(ext->stage_idx, ext->device, nxt->device, "pf-fp32", true)) {
            const int slot = hand_buf & 1;
            const int64_t alloc_T = std::min<int64_t>(
                std::max<int64_t>(T, ext->r_run_max_T), ext->r_slot0_cap_T);
            const size_t alloc_bytes = static_cast<size_t>(alloc_T) * static_cast<size_t>(D) * sizeof(float);
            bool floor_blocked = false;
            if (ext->ensure_zc_events(err) &&
                (slot == 0 || ext->ensure_zc_slot1(alloc_bytes, floor_blocked))) {
                const cudaStream_t cs = static_cast<cudaStream_t>(stream);
                if (ext->zc_p2p_done_rec[slot] && ext->zc_p2p_done_ev[slot] != nullptr) {
                    if (cudaStreamWaitEvent(cs, ext->zc_p2p_done_ev[slot], 0) != cudaSuccess) {
                        err = std::string("prefill_agx: Stage-0 zero-copy WAR wait failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return -1;
                    }
                }
                dst_R = (slot == 0) ? ext->r_slot0_ptr : reinterpret_cast<float*>(ext->d_bf16_in[1]);
                ext->zc_active_slot = slot;
                return 0;
            }
            if (!floor_blocked && !err.empty()) return -1;
            err.clear();
        }
        if (ext->r_slot0_ptr != nullptr && !ext->s3_r_dbl_active) dst_R = ext->r_slot0_ptr;
        ext->zc_active_slot = -1;
        return 0;
    }

    const int slot = ext->bf16_in_slot & 1;
    const int fmt_mode = ext->bf16_in_mode;
    const size_t row_bytes = (ext->bf16_in_row_bytes > 0u) ? ext->bf16_in_row_bytes
                                                           : pf_handoff_row_bytes_for(fmt_mode, D);
    const size_t total_bytes = static_cast<size_t>(T) * row_bytes;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (ext->bf16_in_p2p) {
        const size_t need_p2p_bytes = static_cast<size_t>(c0 + T) * row_bytes;
        if (c0 < 0 || (c0 + T) > ext->bf16_in_total_n ||
            ext->d_bf16_in[slot] == nullptr || ext->bf16_in_dev_cap_bytes[slot] < need_p2p_bytes) {
            err = "prefill_agx: P2P handoff incoming buffer missing or out of bounds";
            return -1;
        }
        if (ext->bf16_in_p2p_sem) {
            const bool last_slice = (c0 + T >= ext->bf16_in_total_n);
            const uint64_t timeout_ns = effective_prefill_spin_timeout_ns(ext->device);
            const uint32_t* d_abort = ext->d_p2p_ctrl
                ? const_cast<const uint32_t*>(&ext->d_p2p_ctrl->abort_flag)
                : nullptr;
            uint32_t* d_fault = ext->d_p2p_ctrl
                ? const_cast<uint32_t*>(&ext->d_p2p_ctrl->fault_flag)
                : nullptr;
            const uint8_t* src_ptr = ext->d_bf16_in[slot] + static_cast<size_t>(c0) * row_bytes;
            bool ok = false;
            if (fmt_mode == kPfFmtFp32) {
                ok = cuda::try_bar1_p2p_wait_copy_fp32_agx(
                    ext->d_p2p_ready_sem, ext->bf16_in_p2p_gen,
                    reinterpret_cast<const float*>(src_ptr),
                    dst_R, T * D, ext->d_p2p_unpack_cta_ctr,
                    last_slice ? ext->bf16_in_p2p_free_sem : nullptr,
                    ext->bf16_in_p2p_gen, d_abort, d_fault, timeout_ns, stream);
            } else if (fmt_mode == kPfFmtRawBf16) {
                ok = cuda::try_bar1_p2p_wait_unpack_bf16_agx(
                    ext->d_p2p_ready_sem, ext->bf16_in_p2p_gen,
                    reinterpret_cast<const uint16_t*>(src_ptr),
                    dst_R, T * D, ext->d_p2p_unpack_cta_ctr,
                    last_slice ? ext->bf16_in_p2p_free_sem : nullptr,
                    ext->bf16_in_p2p_gen, d_abort, d_fault, timeout_ns, stream);
            } else {
                ok = cuda::try_bar1_p2p_wait_unpack_pow2_fp16_prefill_agx(
                    ext->d_p2p_ready_sem, ext->bf16_in_p2p_gen,
                    src_ptr, dst_R, T, D, ext->d_p2p_unpack_cta_ctr,
                    last_slice ? ext->bf16_in_p2p_free_sem : nullptr,
                    ext->bf16_in_p2p_gen, d_abort, d_fault, timeout_ns, stream);
            }
            if (!ok) {
                err = "prefill_agx: BAR1-P2P semaphore wait+unpack failed";
                return -1;
            }
            return 1;
        }
        if (ext->bf16_in_pieces > 1 && ext->bf16_in_piece_ev != nullptr &&
            c0 == 0 && T == ext->bf16_in_total_n) {
            const PfP2pPiecedPlan rplan = pf_p2p_compute_pieced_plan(
                true, true, false, T, row_bytes, ext->bf16_in_pieces, true);
            if (rplan.active && rplan.num_pieces == ext->bf16_in_pieces) {
                for (int i = 0; i < rplan.num_pieces; ++i) {
                    const PfP2pPieceRange& pc = rplan.pieces[static_cast<size_t>(i)];
                    if (ext->bf16_in_piece_ev[i] != nullptr &&
                        cudaStreamWaitEvent(cs, ext->bf16_in_piece_ev[i], 0) != cudaSuccess) {
                        err = std::string("prefill_agx: P2P pieced handoff wait failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return -1;
                    }
                    if (pc.num_rows > 0) {
                        Sm86L2ScopedWindow l2_scope(ext->device, stream,
                                                    ext->d_bf16_in[slot] + pc.byte_offset, pc.byte_len);
                        if (!pf_handoff_unpack_dispatch(fmt_mode,
                                                        ext->d_bf16_in[slot] + pc.byte_offset,
                                                        dst_R + static_cast<size_t>(pc.row_begin) * static_cast<size_t>(D),
                                                        pc.num_rows, D, stream)) {
                            err = "prefill_agx: P2P pieced handoff unpack failed";
                            return -1;
                        }
                    }
                }
                if (ext->unpack_done[slot] != nullptr) {
                    if (cudaEventRecord(ext->unpack_done[slot], cs) == cudaSuccess) {
                        std::lock_guard<std::mutex> lk(ext->h2d_mu);
                        ext->unpack_done_rec[slot] = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                return 1;
            }
        }
        if (ext->bf16_in_ev != nullptr && cudaStreamWaitEvent(cs, ext->bf16_in_ev, 0) != cudaSuccess) {
            err = std::string("prefill_agx: P2P handoff wait failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        {
            Sm86L2ScopedWindow l2_scope(ext->device, stream,
                                        ext->d_bf16_in[slot] + static_cast<size_t>(c0) * row_bytes, total_bytes);
            if (!pf_handoff_unpack_dispatch(fmt_mode,
                                            ext->d_bf16_in[slot] + static_cast<size_t>(c0) * row_bytes,
                                            dst_R, T, D, stream)) {
                err = "prefill_agx: P2P handoff unpack failed";
                return -1;
            }
        }
        if ((c0 + T) >= ext->bf16_in_total_n && ext->unpack_done[slot] != nullptr) {
            if (cudaEventRecord(ext->unpack_done[slot], cs) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->unpack_done_rec[slot] = true;
            } else {
                (void) cudaGetLastError();
            }
        }
        return 1;
    }

    // Fast path: chunk was asynchronously prefetched onto this GPU's h2d_stream while this GPU
    // computed the previous chunk (`STRATA_PF_HANDOFF_ASYNC_H2D=1`). Zero serialized H2D stall on m.cs.
    bool prefetched_hit = false;
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        if (ext->h2d_prefetched[slot] &&
            ext->h2d_done[slot] != nullptr &&
            ext->d_bf16_in[slot] != nullptr &&
            c0 >= 0 && (c0 + T) <= ext->h2d_prefetched_T[slot] &&
            D == ext->h2d_prefetched_D[slot] &&
            fmt_mode == ext->h2d_prefetched_mode[slot] &&
            row_bytes == ext->h2d_prefetched_row_bytes[slot]) {
            prefetched_hit = true;
            if (c0 + T >= ext->h2d_prefetched_T[slot]) {
                ext->h2d_prefetched[slot] = false;
            }
        }
    }

    if (prefetched_hit) {
        if (cudaStreamWaitEvent(cs, ext->h2d_done[slot], 0) != cudaSuccess) {
            err = std::string("prefill_agx: async H2D handoff wait failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        // Zero-copy R_in[slot] pointer-flip for exact 0-ULP FP32 async H2D on final stage (non-P2P sm_86):
        // skips 64 MiB local D2D copy and defers unpack_done[slot] record to chunk exit (WAR-safe).
        if (fmt_mode == kPfFmtFp32 && ext->zc_run_eligible &&
            c0 == 0 && T == ext->bf16_in_total_n && ext->next_stage == nullptr) {
            dst_R = reinterpret_cast<float*>(ext->d_bf16_in[slot]);
            ext->zc_h2d_active_slot = slot;
            return 1;
        }
        {
            Sm86L2ScopedWindow l2_scope(ext->device, stream,
                                        ext->d_bf16_in[slot] + static_cast<size_t>(c0) * row_bytes, total_bytes);
            if (!pf_handoff_unpack_dispatch(fmt_mode,
                                            ext->d_bf16_in[slot] + static_cast<size_t>(c0) * row_bytes,
                                            dst_R, T, D, stream)) {
                err = "prefill_agx: async H2D handoff unpack failed";
                return -1;
            }
        }
        if (ext->unpack_done[slot] != nullptr) {
            if (cudaEventRecord(ext->unpack_done[slot], cs) == cudaSuccess) {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->unpack_done_rec[slot] = true;
            } else {
                (void) cudaGetLastError();
            }
        }
        return 1;
    }

    if (ext->bf16_in_host == nullptr) {
        err = "prefill_agx: host handoff pointer is null";
        return -1;
    }
    const bool direct_fp32_h2d = (fmt_mode == kPfFmtFp32);
    if (!direct_fp32_h2d && !ext->ensure_bf16_in(slot, total_bytes, err)) return -1;
    uint8_t* const upload_dst = direct_fp32_h2d ? reinterpret_cast<uint8_t*>(dst_R) : ext->d_bf16_in[slot];
    bool copy_ok = true;
    const int hp = ext->bf16_in_pieces;
    if (hp > 0 && ext->bf16_in_piece_ev != nullptr) {
        const bool whole = (c0 == 0 && T == ext->bf16_in_total_n);
        for (int i = 0; copy_ok && i < hp; ++i) {
            int64_t r0 = 0, nr = 0;
            pf_handoff_piece(ext->bf16_in_total_n, hp, i, r0, nr);
            copy_ok = cudaStreamWaitEvent(cs, ext->bf16_in_piece_ev[i], 0) == cudaSuccess;
            if (copy_ok && whole && nr > 0) {
                const size_t piece_bytes = static_cast<size_t>(nr) * row_bytes;
                auto x570_lease = x570_maybe_acquire_uplink_lease_agx(ext->prev_stage ? ext->prev_stage->device : -1, ext->device, X570TrafficPriority::LowPrefillSlice, piece_bytes, cs);
                copy_ok = cudaMemcpyAsync(upload_dst + static_cast<size_t>(r0) * row_bytes,
                                          ext->bf16_in_host + static_cast<size_t>(r0) * row_bytes,
                                          piece_bytes, cudaMemcpyHostToDevice, cs) == cudaSuccess;
                if (copy_ok && x570_lease.high_priority_waiting()) (void) cudaStreamSynchronize(cs);
            }
        }
        if (copy_ok && !whole) {
            copy_ok = cudaMemcpyAsync(upload_dst,
                                      ext->bf16_in_host + static_cast<size_t>(c0) * row_bytes,
                                      total_bytes, cudaMemcpyHostToDevice, cs) == cudaSuccess;
        }
    } else {
        if (ext->bf16_in_ev != nullptr && cudaStreamWaitEvent(cs, ext->bf16_in_ev, 0) != cudaSuccess) {
            copy_ok = false;
        }
        if (copy_ok) {
            copy_ok = cudaMemcpyAsync(upload_dst,
                                      ext->bf16_in_host + static_cast<size_t>(c0) * row_bytes,
                                      total_bytes, cudaMemcpyHostToDevice, cs) == cudaSuccess;
        }
    }
    if (!copy_ok) {
        {
            std::lock_guard<std::mutex> lk(ext->h2d_mu);
            ext->h2d_done_rec[slot] = false;
        }
        err = std::string("prefill_agx: handoff H2D upload failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    // Fix stale h2d_done[slot] fallback race: record h2d_done[slot] on cs immediately after the
    // fallback host->device copy (+ WDDM cudaStreamQuery flush) so the producer's next d2h_stream
    // wait on slot fences THIS fallback H2D instead of a stale prior prefetch event.
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        if (ext->h2d_done[slot] == nullptr && prefill_env().pf_handoff_async_h2d) {
            const strata::core::OnDevice on(ext->device);
            if (cudaEventCreateWithFlags(&ext->h2d_done[slot], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                ext->h2d_done[slot] = nullptr;
            }
        }
        if (ext->h2d_done[slot] != nullptr) {
            const strata::core::OnDevice on(ext->device);
            if (cudaEventRecord(ext->h2d_done[slot], cs) != cudaSuccess) {
                ext->h2d_done_rec[slot] = false;
                err = std::string("prefill_agx: fallback H2D h2d_done record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            (void) cudaStreamQuery(cs);
            ext->h2d_done_rec[slot] = true;
        } else {
            ext->h2d_done_rec[slot] = false;
        }
    }
    if (!direct_fp32_h2d) {
        Sm86L2ScopedWindow l2_scope(ext->device, stream, ext->d_bf16_in[slot], total_bytes);
        if (!pf_handoff_unpack_dispatch(fmt_mode, ext->d_bf16_in[slot], dst_R, T, D, stream)) {
            err = "prefill_agx: handoff unpack failed";
            return -1;
        }
    }
    if (ext->unpack_done[slot] != nullptr) {
        if (cudaEventRecord(ext->unpack_done[slot], cs) == cudaSuccess) {
            std::lock_guard<std::mutex> lk(ext->h2d_mu);
            ext->unpack_done_rec[slot] = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    return 1;
}

int prefill_bf16_handoff_begin_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    int hand_buf,
    int hand_pieces,
    const float* src_R,
    int64_t T,
    int64_t D,
    void* src_stream,
    std::string& err,
    bool next_idle) noexcept {
    if (ext && next_ext) {
        ext->link_next_stage(next_ext.get());
        if (ext->lb == 0) ext->stage_idx = 0;
        next_ext->stage_idx = ext->stage_idx + 1;
    }
    if (ext) {
        ext->pieced_active_slot = -1;
        ext->last_finished_send_mode = 0;
    }
    const int64_t ho_cfg = prefill_env().pf_handoff_bf16;
    const int p2p_direct_req = prefill_env().pf_p2p_direct;
    const bool async_h2d_req = prefill_env().pf_handoff_async_h2d;
    const int wc_cfg = prefill_env().sm86_pf_handoff_wc;
    const bool p2p_pieced_req = env().pf_p2p_pieced_dma_ce;

    if ((ho_cfg <= 0 && p2p_direct_req <= 0 && !async_h2d_req && wc_cfg <= 0 && !p2p_pieced_req) ||
        !ext || !next_ext || src_R == nullptr || T <= 0 || D <= 0) {
        if (ext) {
            ext->pending_send_mode = 0;
            ext->pending_src_R = nullptr;
        }
        return 0;
    }

    // Restored compatibility mapping (never silently forces compression when HANDOFF_BF16=0):
    //   0 = exact 0-ULP FP32 (default)
    //   1 = raw 7-bit BF16
    //   2 = diagnostic pow2-FP16
    const int fmt_mode = (ho_cfg == 2) ? kPfFmtPow2Fp16
                       : (ho_cfg == 1) ? kPfFmtRawBf16
                                       : kPfFmtFp32;
    const size_t row_bytes = pf_handoff_row_bytes_for(fmt_mode, D);
    const size_t total_bytes = static_cast<size_t>(T) * row_bytes;
    const int slot = hand_buf & 1;

    // When STRATA_SEGPOOL_V2=1 or STRATA_PF_HANDOFF_ASYNC_H2D=1 and caller left hand_pieces==0
    // on a non-P2P link (e.g. dual-GPU x16<->x4 bounce), auto-enable 4-piece event-pipelined
    // D2H||H2D overlap for T>=512.
    int hp = std::clamp(hand_pieces, 0, kPfHandoffPiecesMax);
    const int hop_bit = ext->stage_idx;
    const bool allow_p2p_probe = (fmt_mode != kPfFmtFp32) || (p2p_direct_req > 0) || p2p_pieced_req;
    const bool use_p2p = allow_p2p_probe &&
                         (ext->device != next_ext->device) &&
                         partial_p2p_try_enable_hop(
                             hop_bit, ext->device, next_ext->device,
                             fmt_mode == kPfFmtFp32 ? "pf-fp32" : "pf-bf16",
                             env().partial_p2p || (p2p_direct_req > 0) || p2p_pieced_req);

    // Opt-in double-buffered streaming non-P2P prefill handoff (`STRATA_SM86_PF_HANDOFF_WC=1..4`).
    // Strictly isolated to `!use_p2p` host-staged hops; leaves all P2P paths untouched.
    if (!use_p2p && wc_cfg > 0) {
        const Sm86PfHandoffWcMode wc_mode = sm86_pf_handoff_resolve_mode(wc_cfg);
        const Sm86PfHandoffTransport wc_transport = sm86_pf_handoff_resolve_transport(wc_cfg);
        if (wc_mode != Sm86PfHandoffWcMode::kOff) {
            constexpr int kWcSlices = kSm86PfHandoffDefSlices;
            const bool need_wc_init =
                (!ext->sm86_pf_wc_chan || !ext->sm86_pf_wc_chan->initialized() ||
                 T > ext->sm86_pf_wc_chan->config().max_rows ||
                 D != ext->sm86_pf_wc_chan->config().dim ||
                 ext->sm86_pf_wc_chan->config().mode != wc_mode ||
                 ext->sm86_pf_wc_chan->config().transport != wc_transport ||
                 ext->sm86_pf_wc_chan->config().prod_dev != ext->device ||
                 ext->sm86_pf_wc_chan->config().cons_dev != next_ext->device);
            if (need_wc_init) {
                const int64_t alloc_max_rows = std::max<int64_t>({T, ext->chunk, int64_t(4096)});
                const size_t wc_row_bytes = sm86_pf_handoff_row_bytes(wc_mode, D);
                const int64_t max_slice_rows = (alloc_max_rows + kWcSlices - 1) / kWcSlices;
                const size_t need_stage_vram =
                    (wc_transport == Sm86PfHandoffTransport::kPipelinedDma &&
                     wc_mode == Sm86PfHandoffWcMode::kPow2Fp16)
                        ? (size_t(2) * static_cast<size_t>(max_slice_rows) * wc_row_bytes + size_t(4096))
                        : size_t(4096);
                if (!pf_fp32_vram_floor_ok(ext->device, need_stage_vram) ||
                    !pf_fp32_vram_floor_ok(next_ext->device, need_stage_vram)) {
                    static std::atomic<bool> logged_wc_floor{false};
                    if (!logged_wc_floor.exchange(true, std::memory_order_relaxed)) {
                        std::fprintf(stderr,
                                     "strata-agx prefill: STRATA_SM86_PF_HANDOFF_WC=%d skipped "
                                     "(free VRAM below 600 MiB floor), falling back to upstream prefill handoff\n",
                                     wc_cfg);
                    }
                    ext->pending_send_mode = 0;
                    ext->pending_src_R = nullptr;
                    return 0;
                }

                // If the channel is ALREADY initialized, next_ext may still be consuming chunk k-1 on its
                // worker thread (before next_run_.get()). Defer destroy+re-init+send to finish_agx (mode=6)
                // strictly AFTER next_run_.get() completes so we never race or UAF an active consumer.
                if (ext->sm86_pf_wc_chan && ext->sm86_pf_wc_chan->initialized()) {
                    const strata::core::OnDevice on_prod_defer(ext->device);
                    if (ext->pack_done[slot] == nullptr &&
                        cudaEventCreateWithFlags(&ext->pack_done[slot], cudaEventDisableTiming) != cudaSuccess) {
                        err = std::string("prefill_agx: sm86_pf_wc defer pack_done event creation failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        ext->pending_send_mode = 0;
                        ext->pending_src_R = nullptr;
                        return -1;
                    }
                    const cudaStream_t cs_defer = static_cast<cudaStream_t>(src_stream);
                    if (cudaEventRecord(ext->pack_done[slot], cs_defer) != cudaSuccess ||
                        cudaEventSynchronize(ext->pack_done[slot]) != cudaSuccess) {
                        err = std::string("prefill_agx: sm86_pf_wc defer pack_done sync failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        ext->pending_send_mode = 0;
                        ext->pending_src_R = nullptr;
                        return -1;
                    }
                    ext->pending_src_R = src_R;
                    ext->pending_send_mode = 7;
                    return 1;
                }

                if (!ext->sm86_pf_wc_chan) {
                    ext->sm86_pf_wc_chan = std::make_unique<Sm86PfHandoffWcChannel>();
                }
                Sm86PfHandoffConfig wcfg{};
                wcfg.mode = wc_mode;
                wcfg.transport = wc_transport;
                wcfg.max_rows = alloc_max_rows;
                wcfg.dim = D;
                wcfg.n_slices = kWcSlices;
                wcfg.use_wc_host = (wc_transport == Sm86PfHandoffTransport::kZeroD2dKernel);
                wcfg.timeout_ns = effective_prefill_spin_timeout_ns(next_ext->device);
                wcfg.prod_dev = ext->device;
                wcfg.cons_dev = next_ext->device;
                wcfg.ext_payload[0] = ext->upstream_hand[0];
                wcfg.ext_payload[1] = ext->upstream_hand[1];
                wcfg.ext_payload_bytes = ext->upstream_hand_bytes;
                if (!ext->sm86_pf_wc_chan->init(wcfg)) {
                    static std::atomic<bool> logged_wc_fail{false};
                    if (!logged_wc_fail.exchange(true, std::memory_order_relaxed)) {
                        std::fprintf(stderr,
                                     "strata-agx prefill: STRATA_SM86_PF_HANDOFF_WC=%d init failed "
                                     "(GPU%d -> GPU%d), falling back to upstream prefill handoff\n",
                                     wc_cfg, ext->device, next_ext->device);
                    }
                    ext->pending_send_mode = 0;
                    ext->pending_src_R = nullptr;
                    return 0;
                }
            }

            if (ext->sm86_pf_wc_chan->fault_flag() != 0u) {
                err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC watchdog fault latched";
                ext->pending_send_mode = 0;
                ext->pending_src_R = nullptr;
                return -1;
            }

            const strata::core::OnDevice on_prod(ext->device);
            if (ext->pack_done[slot] == nullptr &&
                cudaEventCreateWithFlags(&ext->pack_done[slot], cudaEventDisableTiming) != cudaSuccess) {
                err = std::string("prefill_agx: sm86_pf_wc pack_done event creation failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                ext->pending_send_mode = 0;
                ext->pending_src_R = nullptr;
                return -1;
            }
            const cudaStream_t cs_wc = static_cast<cudaStream_t>(src_stream);
            if (cudaEventRecord(ext->pack_done[slot], cs_wc) != cudaSuccess) {
                err = std::string("prefill_agx: sm86_pf_wc pack_done record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                ext->pending_send_mode = 0;
                ext->pending_src_R = nullptr;
                return -1;
            }

            // Enqueue slice 0..3 writes ON src_stream: stream FIFO guarantees zero WAR race on src_R
            // with 0 MiB extra outgoing d_bf16_out VRAM while pack_done returns as soon as compute finishes.
            int wc_slot = 0;
            uint32_t wc_gen = 0u;
            if (!ext->sm86_pf_wc_chan->enqueue_send(src_R, T, src_stream, wc_slot, wc_gen)) {
                err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC enqueue_send failed";
                ext->pending_send_mode = 0;
                ext->pending_src_R = nullptr;
                return -1;
            }
            (void) cudaStreamQuery(cs_wc);
            if (cudaEventSynchronize(ext->pack_done[slot]) != cudaSuccess) {
                err = std::string("prefill_agx: sm86_pf_wc pack_done sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                ext->pending_send_mode = 0;
                ext->pending_src_R = nullptr;
                return -1;
            }

            static std::atomic<bool> logged_wc_active{false};
            if (!logged_wc_active.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-agx prefill: STRATA_SM86_PF_HANDOFF_WC=%d active "
                             "(mode=%s, transport=%s, slices=%d, GPU%d -> GPU%d, %.2f MiB/chunk)\n",
                             wc_cfg,
                             wc_mode == Sm86PfHandoffWcMode::kPow2Fp16 ? "pow2-fp16" : "fp32-0ulp",
                             wc_transport == Sm86PfHandoffTransport::kZeroD2dKernel ? "zero-d2d-kernel" : "pipelined-dma",
                             kWcSlices, ext->device, next_ext->device,
                             static_cast<double>(static_cast<size_t>(T) * sm86_pf_handoff_row_bytes(wc_mode, D)) /
                                 (1024.0 * 1024.0));
            }
            ext->sm86_pf_wc_pending_slot = wc_slot;
            ext->sm86_pf_wc_pending_gen = wc_gen;
            ext->pending_src_R = nullptr;
            ext->pending_send_mode = 5;
            return 1;
        }
    }
    Bar1P2pDirectMode direct_mode = bar1_p2p_resolve_direct_mode(
        p2p_direct_req, use_p2p, /*peer_no_p2p=*/false, /*strict_iommu=*/false, ext->device, next_ext->device);

    // Propagate run_max_T downstream so every stage allocates slot 1 once at full ramp peak (zero reallocs).
    if (ext->r_run_max_T > 0 && next_ext->r_slot0_cap_T > 0) {
        const int64_t prop_T = std::min<int64_t>(ext->r_run_max_T, next_ext->r_slot0_cap_T);
        if (prop_T > next_ext->r_run_max_T) next_ext->r_run_max_T = prop_T;
    }

    // ---- Zero-Copy Double-Buffered Event-Only FP32 BAR1-P2P: retired on Ada so 4-piece
    //      STRATA_PF_P2P_PIECED_DMA_CE=1 owns FP32 BAR1-P2P cleanly without dual-slot contention. ----
    const int zc_slot = (ext->zc_active_slot >= 0) ? (ext->zc_active_slot & 1) : slot;
    const bool zc_p2p_want = false;
    if (zc_p2p_want) {
        const int64_t alloc_T = std::min<int64_t>(
            std::max<int64_t>(T, std::max<int64_t>(ext->r_run_max_T, next_ext->r_run_max_T)),
            next_ext->r_slot0_cap_T);
        const size_t alloc_bytes = static_cast<size_t>(alloc_T) * row_bytes;
        void* dst_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
            if (zc_slot == 0) {
                dst_ptr = next_ext->r_slot0_ptr;
            } else if (next_ext->d_bf16_in[1] != nullptr &&
                       next_ext->bf16_in_dev_cap_bytes[1] >= total_bytes) {
                dst_ptr = next_ext->d_bf16_in[1];
            }
        }
        if (!ext->ensure_zc_events(err) || !next_ext->ensure_zc_events(err)) return -1;
        const cudaStream_t cs_zc = static_cast<cudaStream_t>(src_stream);
        {
            const strata::core::OnDevice on_s(ext->device);
            if (cudaEventRecord(ext->zc_compute_done_ev[zc_slot], cs_zc) != cudaSuccess) {
                err = std::string("prefill_agx: zero-copy compute_done record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            {
                std::lock_guard<std::mutex> lk(ext->h2d_mu);
                ext->zc_compute_done_rec[zc_slot] = true;
            }
        }
        ext->pending_fmt_mode = fmt_mode;
        ext->pending_row_bytes = row_bytes;
        ext->zc_pending_slot = zc_slot;
        ext->zc_pending_use_ce = p2p_pieced_req;
        ext->zc_pending_alloc_bytes = alloc_bytes;
        if (dst_ptr != nullptr) {
            bool used_ce = false;
            if (!enqueue_zc_p2p_transfer_agx(ext.get(), next_ext.get(), src_R, dst_ptr,
                                             zc_slot, zc_slot, T, D, total_bytes,
                                             p2p_pieced_req, used_ce, err)) {
                return -1;
            }
            static std::atomic<bool> logged_zc{false};
            if (!logged_zc.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-agx prefill: double-buffered BAR1-P2P active "
                             "(transport=%s, FP32, %.2f MiB/chunk, slot1=%.2f MiB)\n",
                             used_ce ? "dma-ce" : "bar1-sm32",
                             static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(alloc_bytes) / (1024.0 * 1024.0));
            }
            ext->pending_src_R = nullptr;
            ext->pending_send_mode = kPfSendModeZcP2pEarly;
            return 1;
        }
        // First time zc_slot==1 before next_ext->d_bf16_in[1] is allocated:
        // zero host pack_done sync — finish_agx allocates slot 1 (or degrades to slot 0) and enqueues GPU-fenced.
        ext->pending_src_R = src_R;
        ext->pending_send_mode = kPfSendModeZcP2pDefer;
        return 1;
    }

    const bool fp32_bar1_p2p = (fmt_mode == kPfFmtFp32) && (direct_mode != Bar1P2pDirectMode::kOff);
    const bool fp32_p2p_pieced = (fmt_mode == kPfFmtFp32) && use_p2p && p2p_pieced_req &&
                                 (direct_mode == Bar1P2pDirectMode::kOff);
    const bool fp32_async_h2d = (fmt_mode == kPfFmtFp32) && !use_p2p && async_h2d_req;

    // When STRATA_PF_HANDOFF_BF16=0 and neither BAR1-P2P, pieced P2P DMA CE, nor double-buffered
    // async H2D applies on this hop, stay on upstream FP32 handoff with 0 extra VRAM.
    if (fmt_mode == kPfFmtFp32 && !fp32_bar1_p2p && !fp32_p2p_pieced && !fp32_async_h2d) {
        ext->pending_send_mode = 0;
        ext->pending_src_R = nullptr;
        return 0;
    }

    // Strict 600 MiB free VRAM floor checks for exact 0-ULP FP32 BAR1-P2P & double-buffered async H2D.
    // On P2P paths (`use_p2p`), only `d_bf16_out[0]` is used (`+0 B` extra); on non-P2P async H2D
    // links (`!use_p2p && async_h2d_req`), double-buffer `d_bf16_out[0..1]` when free VRAM permits
    // (falling back to single-buffered `d_bf16_out[0]` fenced on `d2h_done[last_d2h_buf]` if tight).
    bool use_dbl_out = false;
    if (fp32_bar1_p2p) {
        size_t need_in = 0u;
        {
            std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
            if (next_ext->d_bf16_in[0] == nullptr || next_ext->bf16_in_dev_cap_bytes[0] < total_bytes) {
                need_in = total_bytes;
            }
        }
        if (!pf_fp32_vram_floor_ok(next_ext->device, need_in)) {
            static std::atomic<bool> logged_p2p_floor{false};
            if (!logged_p2p_floor.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-agx prefill: 0-ULP FP32 BAR1-P2P skipped (GPU%d free VRAM below 600 MiB floor), "
                             "falling back to upstream FP32 handoff\n", next_ext->device);
            }
            ext->pending_send_mode = 0;
            ext->pending_src_R = nullptr;
            return 0;
        }
        if (direct_mode == Bar1P2pDirectMode::kAsyncSideStream) {
            const size_t need_out =
                (ext->d_bf16_out[0] == nullptr || ext->bf16_out_dev_cap_bytes[0] < total_bytes) ? total_bytes : 0u;
            if (!pf_fp32_vram_floor_ok(ext->device, need_out)) {
                static std::atomic<bool> logged_p2p_deg{false};
                if (!logged_p2p_deg.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                                 "strata-agx prefill: FP32 BAR1-P2P direct=1 degraded to direct=2 "
                                 "(GPU%d free VRAM below 600 MiB floor for outgoing buffer)\n", ext->device);
                }
                direct_mode = Bar1P2pDirectMode::kZeroCopyDirect;
            }
        }
    } else if (fp32_async_h2d || fp32_p2p_pieced) {
        const size_t need_out0 =
            (ext->d_bf16_out[0] == nullptr || ext->bf16_out_dev_cap_bytes[0] < total_bytes) ? total_bytes : 0u;
        const size_t need_out1 =
            (ext->d_bf16_out[1] == nullptr || ext->bf16_out_dev_cap_bytes[1] < total_bytes) ? total_bytes : 0u;
        size_t need_in = 0u;
        {
            std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
            for (int b = 0; b < 2; ++b) {
                if (next_ext->d_bf16_in[b] == nullptr || next_ext->bf16_in_dev_cap_bytes[b] < total_bytes) {
                    need_in += total_bytes;
                }
            }
        }
        if (!pf_fp32_vram_floor_ok(ext->device, need_out0) ||
            !pf_fp32_vram_floor_ok(next_ext->device, need_in)) {
            static std::atomic<bool> logged_h2d_floor{false};
            if (!logged_h2d_floor.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-agx prefill: 0-ULP FP32 async H2D skipped (free VRAM below 600 MiB floor for "
                             "%.2f MiB/slot), falling back to upstream FP32 handoff\n",
                             static_cast<double>(total_bytes) / (1024.0 * 1024.0));
            }
            ext->pending_send_mode = 0;
            ext->pending_src_R = nullptr;
            return 0;
        }
        if (fp32_async_h2d && pf_fp32_vram_floor_ok(ext->device, need_out0 + need_out1)) {
            use_dbl_out = true;
        }
    } else if (!use_p2p && async_h2d_req) {
        const size_t need_out0 =
            (ext->d_bf16_out[0] == nullptr || ext->bf16_out_dev_cap_bytes[0] < total_bytes) ? total_bytes : 0u;
        const size_t need_out1 =
            (ext->d_bf16_out[1] == nullptr || ext->bf16_out_dev_cap_bytes[1] < total_bytes) ? total_bytes : 0u;
        if (pf_fp32_vram_floor_ok(ext->device, need_out0 + need_out1)) {
            use_dbl_out = true;
        }
    }

    if (!use_p2p && hp == 0 && (env().segpool_v2 || async_h2d_req) && T >= 512) {
        hp = 4;
    }
    const size_t elem_stride_approx = (fmt_mode == kPfFmtFp32) ? sizeof(float) : sizeof(uint16_t);
    hp = x570_resolve_prefill_pieces_agx(ext->device, next_ext->device, T, D, elem_stride_approx, hp, use_p2p);
    ext->pending_hp = hp;
    ext->pending_fmt_mode = fmt_mode;
    ext->pending_row_bytes = row_bytes;

    const cudaStream_t cs = static_cast<cudaStream_t>(src_stream);

    // STRATA_PF_P2P_DIRECT=2: Zero-copy direct 128-bit BAR1 push from m.R (0 MiB d_bf16_out VRAM).
    // Honors STRATA_PF_HANDOFF_BF16 (0=exact 0-ULP FP32, 1=raw BF16, 2=diagnostic pow2-FP16).
    if (direct_mode == Bar1P2pDirectMode::kZeroCopyDirect) {
        if (!ext->ensure_bar1_p2p_sem_resources(/*need_stream=*/false, err)) return -1;
        if (cudaEventRecord(ext->pack_done[slot], cs) != cudaSuccess ||
            cudaEventSynchronize(ext->pack_done[slot]) != cudaSuccess) {
            err = std::string("prefill_agx: BAR1-P2P direct=2 compute sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        static std::atomic<bool> logged_z{false};
        if (!logged_z.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-agx prefill: BAR1-P2P zero-copy direct push active "
                         "(STRATA_PF_P2P_DIRECT=2 [%s], %.2f MiB/chunk)\n",
                         pf_handoff_fmt_name(fmt_mode),
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        }
        ext->pending_src_R = src_R;
        ext->pending_send_mode = 4;
        return 1;
    }

    // Before reallocating producer pinned host buffers h_bf16[0..1], unconditionally drain all
    // consumer H2D / compute-stream DMA on next_ext->device so cudaFreeHost can never race an active DMA.
    if (!use_p2p && ext->bf16_host_cap_bytes < total_bytes) {
        std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
        const strata::core::OnDevice on_next(next_ext->device);
        if (next_ext->h2d_stream != nullptr) {
            (void) cudaStreamSynchronize(next_ext->h2d_stream);
        }
        (void) cudaDeviceSynchronize();
        next_ext->h2d_prefetched[0] = false;
        next_ext->h2d_prefetched[1] = false;
        next_ext->unpack_done_rec[0] = false;
        next_ext->unpack_done_rec[1] = false;
        (void) cudaGetLastError();
    }

    const PrefillAsyncH2dOutPlan out_plan = prefill_plan_async_h2d_out_agx(
        slot,
        use_dbl_out,
        ext->last_d2h_buf,
        ext->d2h_in_flight[0],
        ext->d2h_in_flight[1],
        async_h2d_req,
        prefill_env().pf_async_ckpt && ext->shadow_active,
        ext->pack_done_rec[0],
        ext->pack_done_rec[1]);
    const int out_slot = out_plan.out_slot;

    if (!ext->ensure_bf16_producer(out_slot, total_bytes, hp, /*need_host=*/!use_p2p, err, row_bytes)) return -1;
    if (direct_mode == Bar1P2pDirectMode::kAsyncSideStream) {
        if (!ext->ensure_bar1_p2p_sem_resources(/*need_stream=*/true, err)) return -1;
    }

    const bool skip_pack =
        ext->fused_exit_packed &&
        (ext->fused_exit_packed_slot == out_slot) &&
        (fmt_mode == kPfFmtRawBf16) &&
        (direct_mode != Bar1P2pDirectMode::kZeroCopyDirect) &&
        (ext->fused_exit_packed_T == T) &&
        (ext->fused_exit_packed_D == D) &&
        (ext->fused_exit_packed_R == src_R) &&
        (ext->d_bf16_out[out_slot] != nullptr) &&
        (ext->bf16_out_dev_cap_bytes[out_slot] >= total_bytes);
    ext->fused_exit_packed = false;
    if (!skip_pack) {
        // Ensure any prior outgoing read of ext->d_bf16_out[out_slot] (async D2H or peer copy/push)
        // has completed before packing the new chunk into ext->d_bf16_out[out_slot].
        // When double-buffered (`use_dbl_out`), fence only `d2h_done[slot]` so chunk k packs in
        // parallel with chunk k-1's D2H on `slot^1`; when single-buffered, fence `d2h_done[last_d2h_buf]`.
        if (out_plan.d2h_fence_slot >= 0 && ext->d2h_done[out_plan.d2h_fence_slot] != nullptr) {
            if (cudaStreamWaitEvent(cs, ext->d2h_done[out_plan.d2h_fence_slot], 0) != cudaSuccess) {
                err = std::string("prefill_agx: handoff prev-D2H wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
        const int prev_p2p = slot ^ 1;
        if (ext->p2p_in_flight[prev_p2p] && ext->p2p_ev[prev_p2p] != nullptr) {
            if (cudaStreamWaitEvent(cs, ext->p2p_ev[prev_p2p], 0) != cudaSuccess) {
                err = std::string("prefill_agx: handoff prev-P2P wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
        if (ext->last_p2p_slot >= 0 && ext->last_p2p_slot != prev_p2p &&
            ext->p2p_in_flight[ext->last_p2p_slot] && ext->p2p_ev[ext->last_p2p_slot] != nullptr) {
            if (cudaStreamWaitEvent(cs, ext->p2p_ev[ext->last_p2p_slot], 0) != cudaSuccess) {
                err = std::string("prefill_agx: handoff prev-P2P wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
        if (!pf_handoff_pack_dispatch(fmt_mode, src_R, ext->d_bf16_out[out_slot], T, D, src_stream)) {
            err = "prefill_agx: handoff pack failed";
            return -1;
        }
    }
    if (cudaEventRecord(ext->pack_done[slot], cs) != cudaSuccess) {
        err = std::string("prefill_agx: handoff pack_done record failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    ext->pack_done_rec[slot] = true;

    if (direct_mode == Bar1P2pDirectMode::kAsyncSideStream) {
        static std::atomic<bool> logged_a{false};
        if (!logged_a.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-agx prefill: BAR1-P2P async side-stream direct-store + semaphores active "
                         "(STRATA_PF_P2P_DIRECT=1 [%s], %.2f MiB/chunk overlapped off compute stream)\n",
                         pf_handoff_fmt_name(fmt_mode),
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        }
        if (cudaEventSynchronize(ext->pack_done[slot]) != cudaSuccess) {
            err = std::string("prefill_agx: BAR1-P2P direct=1 pack_done sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        ext->pending_send_mode = 3;
        return 1;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx prefill: stage handoffs active (STRATA_PF_HANDOFF_BF16=%d [%s], "
                     "mode=%s, async_h2d=%d, pieces=%d, %.2f MiB/chunk vs %.2f MiB FP32)\n",
                     fmt_mode, pf_handoff_fmt_name(fmt_mode),
                     use_p2p ? "direct-p2p" : "async-side-d2h",
                     async_h2d_req ? 1 : 0, hp,
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float)) / (1024.0 * 1024.0));
    }

    if (use_p2p) {
        if (p2p_pieced_req) {
            const int req_pcs = (hp > 0) ? std::min(hp, kPfP2pPiecedMaxPieces) : kPfP2pPiecedDefaultPieces;
            static std::atomic<bool> logged_pieced{false};
            if (!logged_pieced.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata-agx prefill: pieced P2P DMA CE handoff active "
                             "(STRATA_PF_P2P_PIECED_DMA_CE=1 [%s], pieces=%d, %.2f MiB/chunk)\n",
                             pf_handoff_fmt_name(fmt_mode), req_pcs,
                             static_cast<double>(total_bytes) / (1024.0 * 1024.0));
            }
            if (!ext->ensure_p2p_piece_events(req_pcs, err)) return -1;
            uint8_t* dst_slot_ptr = nullptr;
            void* dst_unpack_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
                if (next_ext->d_bf16_in[slot] != nullptr &&
                    next_ext->bf16_in_dev_cap_bytes[slot] >= total_bytes) {
                    dst_slot_ptr = next_ext->d_bf16_in[slot];
                    if (next_ext->unpack_done_rec[slot] && next_ext->unpack_done[slot] != nullptr) {
                        dst_unpack_ev = static_cast<void*>(next_ext->unpack_done[slot]);
                    }
                }
            }
            if (dst_slot_ptr != nullptr) {
                void* piece_ev_ptrs[kPfP2pPiecedMaxPieces] = {};
                for (int i = 0; i < req_pcs; ++i) piece_ev_ptrs[i] = static_cast<void*>(ext->piece_ev[slot][i]);
                int issued = 0;
                std::string p2p_err;
                if (global_pf_p2p_pieced_dma_ce_router().enqueue_pieced_p2p_async(
                        ext->device, next_ext->device, ext->d_bf16_out[0], dst_slot_ptr,
                        T, row_bytes, req_pcs,
                        static_cast<void*>(ext->pack_done[slot]), dst_unpack_ev,
                        piece_ev_ptrs, req_pcs, static_cast<void*>(ext->p2p_ev[slot]),
                        /*is_early_enqueue=*/true, issued, p2p_err)) {
                    ext->p2p_in_flight[slot] = true;
                    ext->last_p2p_slot = slot;
                    ext->pending_hp = issued;
                    ext->pending_send_mode = kPfSendModePiecedP2pEarly;
                    ext->pieced_active_slot = slot;
                    return 1;
                }
                if (!p2p_err.empty()) {
                    err = p2p_err;
                    return -1;
                }
            }
            // First chunk (or size growth): skip blocking cudaEventSynchronize(pack_done);
            // finish_agx will pre-allocate double-buf slots and enqueue GPU-fenced pieced P2P.
            ext->pending_hp = req_pcs;
            ext->pending_send_mode = 2;
            return 1;
        }
        if (cudaEventSynchronize(ext->pack_done[slot]) != cudaSuccess) {
            err = std::string("prefill_agx: P2P handoff pack sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        ext->pending_send_mode = 2;
        return 1;
    }

    // Host-staged async D2H on dedicated non-blocking side stream (overlaps next chunk & H2D).
    bool ok = cudaStreamWaitEvent(ext->d2h_stream, ext->pack_done[slot], 0) == cudaSuccess;
    if (ok) {
        cudaEvent_t prev_h2d_ev = nullptr;
        {
            std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
            if (next_ext->h2d_done_rec[slot] && next_ext->h2d_done[slot] != nullptr) {
                prev_h2d_ev = next_ext->h2d_done[slot];
            }
        }
        if (prev_h2d_ev != nullptr) {
            ok = cudaStreamWaitEvent(ext->d2h_stream, prev_h2d_ev, 0) == cudaSuccess;
        }
    }
    uint8_t* const hbuf = ext->h_bf16[slot];
    if (ok && hp > 0) {
        for (int i = 0; ok && i < hp; ++i) {
            int64_t r0 = 0, nr = 0;
            pf_handoff_piece(T, hp, i, r0, nr);
            if (nr > 0) {
                ok = cudaMemcpyAsync(hbuf + static_cast<size_t>(r0) * row_bytes,
                                     ext->d_bf16_out[out_slot] + static_cast<size_t>(r0) * row_bytes,
                                     static_cast<size_t>(nr) * row_bytes,
                                     cudaMemcpyDeviceToHost, ext->d2h_stream) == cudaSuccess;
            }
            ok = ok && cudaEventRecord(ext->piece_ev[slot][i], ext->d2h_stream) == cudaSuccess;
        }
    } else if (ok) {
        ok = cudaMemcpyAsync(hbuf, ext->d_bf16_out[out_slot], total_bytes,
                             cudaMemcpyDeviceToHost, ext->d2h_stream) == cudaSuccess;
    }
    ok = ok && cudaEventRecord(ext->d2h_done[slot], ext->d2h_stream) == cudaSuccess;
    if (!ok) {
        err = std::string("prefill_agx: async D2H queue failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    // Kick WDDM/WSL2 command queue immediately so DMA starts without waiting for compute batching.
    (void) cudaStreamQuery(ext->d2h_stream);
    ext->d2h_in_flight[slot] = true;
    ext->last_d2h_buf = slot;

    // Opt-in double-buffered async consumer H2D prefetch (`STRATA_PF_HANDOFF_ASYNC_H2D=1`, also
    // active under X570 micro-slicing with uplink arbitration lease):
    // Queued BEFORE next_run_.get() while next_ext is still computing chunk k-1 on slot (1-slot),
    // pulling chunk k's payload over PCIe Gen4 x4 into next_ext->d_bf16_in[slot] in parallel.
    // When `!next_run_.valid()` (`next_idle`), prewarm consumer buffers under `next_ext->h2d_mu`
    // so Chunk 0 overlaps immediately instead of falling back to synchronous H2D on `cs`.
    if (prefill_env().pf_handoff_async_h2d) {
        std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
        bool slot_ready =
            (next_ext->h2d_stream != nullptr &&
             next_ext->h2d_done[slot] != nullptr &&
             next_ext->d_bf16_in[slot] != nullptr &&
             next_ext->bf16_in_dev_cap_bytes[slot] >= total_bytes);
        if (prefill_should_prewarm_async_h2d_agx(true, next_idle, slot_ready)) {
            if (!next_ext->ensure_bf16_in_async_locked(total_bytes, row_bytes, err)) {
                return -1;
            }
            slot_ready =
                (next_ext->h2d_stream != nullptr &&
                 next_ext->h2d_done[slot] != nullptr &&
                 next_ext->d_bf16_in[slot] != nullptr &&
                 next_ext->bf16_in_dev_cap_bytes[slot] >= total_bytes);
        }
        if (slot_ready) {
            const strata::core::OnDevice on_next(next_ext->device);
            bool h2d_ok = true;
            if (next_ext->unpack_done_rec[slot] && next_ext->unpack_done[slot] != nullptr) {
                h2d_ok = cudaStreamWaitEvent(next_ext->h2d_stream, next_ext->unpack_done[slot], 0) == cudaSuccess;
            }
            if (h2d_ok && hp > 0) {
                for (int i = 0; h2d_ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    pf_handoff_piece(T, hp, i, r0, nr);
                    h2d_ok = cudaStreamWaitEvent(next_ext->h2d_stream, ext->piece_ev[slot][i], 0) == cudaSuccess;
                    if (h2d_ok && nr > 0) {
                        const size_t piece_bytes = static_cast<size_t>(nr) * row_bytes;
                        auto x570_lease = x570_maybe_acquire_uplink_lease_agx(
                            ext->device, next_ext->device, X570TrafficPriority::LowPrefillSlice,
                            piece_bytes, next_ext->h2d_stream);
                        h2d_ok = cudaMemcpyAsync(next_ext->d_bf16_in[slot] + static_cast<size_t>(r0) * row_bytes,
                                                 hbuf + static_cast<size_t>(r0) * row_bytes,
                                                 piece_bytes,
                                                 cudaMemcpyHostToDevice, next_ext->h2d_stream) == cudaSuccess;
                        if (h2d_ok && x570_lease.high_priority_waiting()) {
                            (void) cudaStreamSynchronize(next_ext->h2d_stream);
                        }
                    }
                }
            } else if (h2d_ok) {
                h2d_ok = cudaStreamWaitEvent(next_ext->h2d_stream, ext->d2h_done[slot], 0) == cudaSuccess &&
                         cudaMemcpyAsync(next_ext->d_bf16_in[slot], hbuf, total_bytes,
                                         cudaMemcpyHostToDevice, next_ext->h2d_stream) == cudaSuccess;
            }
            h2d_ok = h2d_ok && cudaEventRecord(next_ext->h2d_done[slot], next_ext->h2d_stream) == cudaSuccess;
            if (h2d_ok) {
                (void) cudaStreamQuery(next_ext->h2d_stream);
                next_ext->h2d_done_rec[slot] = true;
                next_ext->h2d_prefetched[slot] = true;
                next_ext->h2d_prefetched_T[slot] = T;
                next_ext->h2d_prefetched_D[slot] = D;
                next_ext->h2d_prefetched_mode[slot] = fmt_mode;
                next_ext->h2d_prefetched_row_bytes[slot] = row_bytes;
            } else {
                (void) cudaGetLastError();
                next_ext->h2d_prefetched[slot] = false;
            }
        }
    }

    // When STRATA_PF_ASYNC_CKPT>=1 shadow is active, drop blocking pack_done host sync (d2h_stream
    // and next-chunk pack are strictly GPU event-ordered via pack_done / d2h_done / h2d_done).
    // When STRATA_PF_HANDOFF_ASYNC_H2D=1 is active, bound producer queue depth to 1 chunk ahead
    // by syncing only pack_done[slot^1] (after flushing cs for WDDM) with double-buffered d_bf16_out[2]
    // (or single-buffered d2h_done[last_d2h_buf] fence).
    if (async_h2d_req) {
        (void) cudaStreamQuery(cs);
    }
    if (out_plan.sync_pack_host && out_plan.sync_pack_slot >= 0 &&
        ext->pack_done[out_plan.sync_pack_slot] != nullptr) {
        if (cudaEventSynchronize(ext->pack_done[out_plan.sync_pack_slot]) != cudaSuccess) {
            err = std::string("prefill_agx: handoff pack_done sync failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
    }
    ext->pending_send_mode = 1;
    return 1;
}

int prefill_bf16_handoff_finish_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    int hand_buf,
    int hand_pieces,
    int64_t T,
    int64_t D,
    void* src_stream,
    std::string& err) noexcept {
    if (!ext || !next_ext || ext->pending_send_mode == 0) {
        if (next_ext) {
            next_ext->bf16_in_active = false;
            next_ext->zc_in_active = false;
            next_ext->zc_in_ready_ev = nullptr;
            next_ext->sm86_pf_wc_in_active = false;
            next_ext->sm86_pf_wc_in_chan = nullptr;
        }
        return 0;
    }
    const int mode = ext->pending_send_mode;
    const int fmt_mode = ext->pending_fmt_mode;
    const size_t row_bytes = (ext->pending_row_bytes > 0u) ? ext->pending_row_bytes
                                                           : pf_handoff_row_bytes_for(fmt_mode, D);
    const size_t total_bytes = static_cast<size_t>(T) * row_bytes;
    const int slot = hand_buf & 1;
    ext->pending_send_mode = 0;
    ext->last_finished_send_mode = 0;

    if (mode == 5) {
        if (!ext->sm86_pf_wc_chan || !ext->sm86_pf_wc_chan->initialized()) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC channel missing on finish";
            return -1;
        }
        next_ext->sm86_pf_wc_in_active = true;
        next_ext->sm86_pf_wc_in_chan = ext->sm86_pf_wc_chan.get();
        next_ext->sm86_pf_wc_in_slot = ext->sm86_pf_wc_pending_slot;
        next_ext->sm86_pf_wc_in_gen = ext->sm86_pf_wc_pending_gen;
        next_ext->sm86_pf_wc_in_T = T;
        next_ext->sm86_pf_wc_in_D = D;
        next_ext->bf16_in_active = false;
        return 1;
    }

    if (mode == 7) {
        // Deferred resize/re-init strictly AFTER next_run_.get() (next_ext is 100% idle).
        const float* const src_r = ext->pending_src_R;
        ext->pending_src_R = nullptr;
        if (src_r == nullptr) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC deferred resize missing src_R";
            return -1;
        }
        const int wc_cfg = prefill_env().sm86_pf_handoff_wc;
        const Sm86PfHandoffWcMode wc_mode = sm86_pf_handoff_resolve_mode(wc_cfg);
        const Sm86PfHandoffTransport wc_transport = sm86_pf_handoff_resolve_transport(wc_cfg);
        if (wc_mode == Sm86PfHandoffWcMode::kOff) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC disabled during deferred resize";
            return -1;
        }
        {
            std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
            const strata::core::OnDevice on_next(next_ext->device);
            if (next_ext->h2d_stream != nullptr) {
                (void) cudaStreamSynchronize(next_ext->h2d_stream);
            }
            (void) cudaDeviceSynchronize();
            next_ext->sm86_pf_wc_in_active = false;
            next_ext->sm86_pf_wc_in_chan = nullptr;
            next_ext->sm86_pf_wc_in_slot = 0;
            next_ext->sm86_pf_wc_in_gen = 0u;
            next_ext->sm86_pf_wc_in_T = 0;
            next_ext->sm86_pf_wc_in_D = 0;
            (void) cudaGetLastError();
        }
        {
            const strata::core::OnDevice on_prod(ext->device);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(src_stream));
            (void) cudaGetLastError();
        }
        if (ext->sm86_pf_wc_chan && ext->sm86_pf_wc_chan->initialized()) {
            if (ext->sm86_pf_wc_chan->fault_flag() != 0u) {
                ext->sm86_pf_wc_chan->destroy();
                ext->sm86_pf_wc_chan.reset();
                err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC watchdog fault latched before resize";
                return -1;
            }
            ext->sm86_pf_wc_chan->destroy();
        }
        if (!ext->sm86_pf_wc_chan) {
            ext->sm86_pf_wc_chan = std::make_unique<Sm86PfHandoffWcChannel>();
        }
        Sm86PfHandoffConfig wcfg{};
        wcfg.mode = wc_mode;
        wcfg.transport = wc_transport;
        wcfg.max_rows = std::max<int64_t>({T, ext->chunk, int64_t(4096)});
        wcfg.dim = D;
        wcfg.n_slices = kSm86PfHandoffDefSlices;
        wcfg.use_wc_host = (wc_transport == Sm86PfHandoffTransport::kZeroD2dKernel);
        wcfg.timeout_ns = effective_prefill_spin_timeout_ns(next_ext->device);
        wcfg.prod_dev = ext->device;
        wcfg.cons_dev = next_ext->device;
        wcfg.ext_payload[0] = ext->upstream_hand[0];
        wcfg.ext_payload[1] = ext->upstream_hand[1];
        wcfg.ext_payload_bytes = ext->upstream_hand_bytes;
        if (!ext->sm86_pf_wc_chan->init(wcfg)) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC deferred resize init failed";
            return -1;
        }
        int wc_slot = 0;
        uint32_t wc_gen = 0u;
        if (!ext->sm86_pf_wc_chan->enqueue_send(src_r, T, src_stream, wc_slot, wc_gen)) {
            err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC deferred resize enqueue_send failed";
            return -1;
        }
        {
            const strata::core::OnDevice on_prod(ext->device);
            (void) cudaStreamQuery(static_cast<cudaStream_t>(src_stream));
        }
        next_ext->sm86_pf_wc_in_active = true;
        next_ext->sm86_pf_wc_in_chan = ext->sm86_pf_wc_chan.get();
        next_ext->sm86_pf_wc_in_slot = wc_slot;
        next_ext->sm86_pf_wc_in_gen = wc_gen;
        next_ext->sm86_pf_wc_in_T = T;
        next_ext->sm86_pf_wc_in_D = D;
        next_ext->bf16_in_active = false;
        return 1;
    }

    next_ext->sm86_pf_wc_in_active = false;
    next_ext->sm86_pf_wc_in_chan = nullptr;
    next_ext->zc_in_active = false;
    next_ext->zc_in_ready_ev = nullptr;

    if (mode == kPfSendModeZcP2pEarly) {
        const int zslot = ext->zc_pending_slot & 1;
        // Pre-allocate next_ext->d_bf16_in[1] once while next_ext is idle so chunk 1 hits early-enqueue too.
        if (zslot == 0 && ext->zc_pending_alloc_bytes > 0u) {
            bool floor_blocked = false;
            (void) next_ext->ensure_zc_slot1(ext->zc_pending_alloc_bytes, floor_blocked);
        }
        next_ext->bf16_in_active = false;
        next_ext->zc_in_active = true;
        next_ext->zc_in_slot = zslot;
        next_ext->zc_in_ready_ev = ext->zc_p2p_done_ev[zslot];
        next_ext->zc_in_total_n = T;
        return 1;
    }

    if (mode == kPfSendModeZcP2pDefer) {
        const int src_slot = ext->zc_pending_slot & 1;
        const float* const src_r = ext->pending_src_R;
        ext->pending_src_R = nullptr;
        if (src_r == nullptr) {
            err = "prefill_agx: zero-copy BAR1-P2P deferred push missing src_R";
            return -1;
        }
        int dst_slot = src_slot;
        void* dst_ptr = nullptr;
        if (dst_slot == 1) {
            bool floor_blocked = false;
            const size_t ab = std::max<size_t>(total_bytes, ext->zc_pending_alloc_bytes);
            if (next_ext->ensure_zc_slot1(ab, floor_blocked)) {
                dst_ptr = next_ext->d_bf16_in[1];
            } else {
                // Graceful 600 MiB VRAM-floor fallback: target next_ext's R_slot[0] (0 MiB extra).
                dst_slot = 0;
                dst_ptr = next_ext->r_slot0_ptr;
            }
        } else {
            dst_ptr = next_ext->r_slot0_ptr;
        }
        bool used_ce = false;
        if (!enqueue_zc_p2p_transfer_agx(ext.get(), next_ext.get(), src_r, dst_ptr,
                                         src_slot, dst_slot, T, D, total_bytes,
                                         ext->zc_pending_use_ce, used_ce, err)) {
            return -1;
        }
        next_ext->bf16_in_active = false;
        next_ext->zc_in_active = true;
        next_ext->zc_in_slot = dst_slot;
        next_ext->zc_in_ready_ev = ext->zc_p2p_done_ev[src_slot];
        next_ext->zc_in_total_n = T;
        return 1;
    }

    if (mode == 3 || mode == 4) {
        constexpr int p2p_slot = 0;
        if (!next_ext->ensure_bf16_in(p2p_slot, total_bytes, err) ||
            !next_ext->ensure_bar1_p2p_sem_resources(/*need_stream=*/false, err)) {
            ext->pending_src_R = nullptr;
            return -1;
        }
        uint32_t wait_free_gen = 0u;
        const uint32_t gen = ext->p2p_chan.begin_send(wait_free_gen);
        const uint64_t timeout_ns = effective_prefill_spin_timeout_ns(ext->device);
        const uint32_t* d_abort = ext->d_p2p_ctrl
            ? const_cast<const uint32_t*>(&ext->d_p2p_ctrl->abort_flag)
            : nullptr;
        uint32_t* d_fault = ext->d_p2p_ctrl
            ? const_cast<uint32_t*>(&ext->d_p2p_ctrl->fault_flag)
            : nullptr;

        const strata::core::OnDevice on_s(ext->device);
        if (mode == 3) {
            // STRATA_PF_P2P_DIRECT=1: Async non-blocking p2p_stream overlap (compute stream m.cs returns immediately).
            if (cudaStreamWaitEvent(ext->p2p_stream, ext->pack_done[slot], 0) != cudaSuccess) {
                err = std::string("prefill_agx: BAR1-P2P direct=1 pack_done wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (wait_free_gen > 0u &&
                !cuda::try_bar1_p2p_sem_wait_agx(ext->d_p2p_free_sem, wait_free_gen, d_abort, d_fault, timeout_ns, ext->p2p_stream)) {
                err = "prefill_agx: BAR1-P2P direct=1 free-credit wait launch failed";
                return -1;
            }
            const bool pushed = (fmt_mode == kPfFmtFp32)
                ? cuda::try_bar1_p2p_push_fp32_publish_agx(
                      reinterpret_cast<const float*>(ext->d_bf16_out[0]),
                      reinterpret_cast<float*>(next_ext->d_bf16_in[p2p_slot]),
                      T * D, ext->d_p2p_push_cta_ctr, next_ext->d_p2p_ready_sem, gen, d_abort, ext->p2p_stream)
                : cuda::try_bar1_p2p_push_bf16_publish_agx(
                      reinterpret_cast<const uint16_t*>(ext->d_bf16_out[0]),
                      reinterpret_cast<uint16_t*>(next_ext->d_bf16_in[p2p_slot]),
                      static_cast<int64_t>(total_bytes / sizeof(uint16_t)),
                      ext->d_p2p_push_cta_ctr, next_ext->d_p2p_ready_sem, gen, d_abort, ext->p2p_stream);
            if (!pushed || cudaEventRecord(ext->p2p_ev[slot], ext->p2p_stream) != cudaSuccess) {
                err = std::string("prefill_agx: BAR1-P2P direct=1 push+publish failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            ext->p2p_in_flight[slot] = true;
            ext->last_p2p_slot = slot;
        } else {
            // STRATA_PF_P2P_DIRECT=2: Zero-copy direct push from m.R into peer d_bf16_in + release semaphore.
            const float* src_r = ext->pending_src_R;
            ext->pending_src_R = nullptr;
            if (wait_free_gen > 0u &&
                !cuda::try_bar1_p2p_sem_wait_agx(ext->d_p2p_free_sem, wait_free_gen, d_abort, d_fault, timeout_ns, src_stream)) {
                err = "prefill_agx: BAR1-P2P direct=2 free-credit wait launch failed";
                return -1;
            }
            bool pushed = false;
            if (fmt_mode == kPfFmtFp32) {
                pushed = cuda::try_bar1_p2p_push_fp32_publish_agx(
                    src_r, reinterpret_cast<float*>(next_ext->d_bf16_in[p2p_slot]), T * D,
                    ext->d_p2p_push_cta_ctr, next_ext->d_p2p_ready_sem, gen, d_abort, src_stream);
            } else if (fmt_mode == kPfFmtRawBf16) {
                pushed = cuda::try_bar1_p2p_pack_push_bf16_direct_agx(
                    src_r, reinterpret_cast<uint16_t*>(next_ext->d_bf16_in[p2p_slot]), T * D,
                    ext->d_p2p_push_cta_ctr, next_ext->d_p2p_ready_sem, gen, d_abort, src_stream);
            } else {
                pushed = cuda::try_bar1_p2p_pack_push_pow2_fp16_prefill_direct_agx(
                    src_r, next_ext->d_bf16_in[p2p_slot], T, D,
                    ext->d_p2p_push_cta_ctr, next_ext->d_p2p_ready_sem, gen, d_abort, src_stream);
            }
            if (!pushed) {
                err = "prefill_agx: BAR1-P2P direct=2 push+publish failed";
                return -1;
            }
            ext->p2p_in_flight[slot] = false;
        }

        ext->last_finished_send_mode = mode;
        next_ext->bf16_in_active = true;
        next_ext->bf16_in_p2p = true;
        next_ext->bf16_in_p2p_sem = true;
        next_ext->bf16_in_p2p_gen = gen;
        next_ext->bf16_in_p2p_free_sem = ext->d_p2p_free_sem;
        next_ext->bf16_in_slot = p2p_slot;
        next_ext->bf16_in_mode = fmt_mode;
        next_ext->bf16_in_row_bytes = row_bytes;
        next_ext->bf16_in_host = nullptr;
        next_ext->bf16_in_piece_ev = nullptr;
        next_ext->bf16_in_pieces = 0;
        next_ext->bf16_in_ev = nullptr;
        next_ext->bf16_in_total_n = T;
        return 1;
    }

    if (mode == kPfSendModePiecedP2pEarly) {
        // Early-queued pieced P2P DMA CE already in flight into next_ext->d_bf16_in[slot].
        // Pre-allocate the inactive alternate slot (slot ^ 1) while next_ext is idle.
        if (!next_ext->ensure_bf16_in_p2p_slot(slot ^ 1, total_bytes, err)) return -1;
        const int issued = std::clamp(ext->pending_hp, 0, kPfP2pPiecedMaxPieces);
        next_ext->sm86_pf_wc_in_active = false;
        next_ext->sm86_pf_wc_in_chan = nullptr;
        next_ext->bf16_in_active = true;
        next_ext->bf16_in_p2p = true;
        next_ext->bf16_in_p2p_sem = false;
        next_ext->bf16_in_p2p_gen = 0u;
        next_ext->bf16_in_p2p_free_sem = nullptr;
        next_ext->bf16_in_slot = slot;
        next_ext->bf16_in_mode = fmt_mode;
        next_ext->bf16_in_row_bytes = row_bytes;
        next_ext->bf16_in_host = nullptr;
        next_ext->bf16_in_piece_ev = (issued > 1) ? ext->piece_ev[slot] : nullptr;
        next_ext->bf16_in_pieces = (issued > 1) ? issued : 0;
        next_ext->bf16_in_ev = ext->p2p_ev[slot];
        next_ext->bf16_in_total_n = T;
        ext->last_finished_send_mode = kPfSendModePiecedP2pEarly;
        return 1;
    }

    if (mode == 2) {
        // Safe to allocate/resize next_ext->d_bf16_in[slot] here: next_run_.get() already completed.
        if (env().pf_p2p_pieced_dma_ce) {
            if (!next_ext->ensure_bf16_in_p2p_slot(0, total_bytes, err) ||
                !next_ext->ensure_bf16_in_p2p_slot(1, total_bytes, err)) {
                return -1;
            }
            const int req_pcs = (ext->pending_hp > 0)
                                    ? std::min(ext->pending_hp, kPfP2pPiecedMaxPieces)
                                    : kPfP2pPiecedDefaultPieces;
            if (!ext->ensure_p2p_piece_events(req_pcs, err)) return -1;
            void* piece_ev_ptrs[kPfP2pPiecedMaxPieces] = {};
            for (int i = 0; i < req_pcs; ++i) piece_ev_ptrs[i] = static_cast<void*>(ext->piece_ev[slot][i]);
            void* dst_unpack_ev = nullptr;
            {
                std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
                if (next_ext->unpack_done_rec[slot] && next_ext->unpack_done[slot] != nullptr) {
                    dst_unpack_ev = static_cast<void*>(next_ext->unpack_done[slot]);
                }
            }
            int issued = 0;
            std::string p2p_err;
            if (global_pf_p2p_pieced_dma_ce_router().enqueue_pieced_p2p_async(
                    ext->device, next_ext->device, ext->d_bf16_out[0], next_ext->d_bf16_in[slot],
                    T, row_bytes, req_pcs,
                    static_cast<void*>(ext->pack_done[slot]), dst_unpack_ev,
                    piece_ev_ptrs, req_pcs, static_cast<void*>(ext->p2p_ev[slot]),
                    /*is_early_enqueue=*/false, issued, p2p_err)) {
                ext->p2p_in_flight[slot] = true;
                ext->last_p2p_slot = slot;
                ext->pieced_active_slot = slot;
                ext->last_finished_send_mode = kPfSendModePiecedP2pEarly;
                next_ext->bf16_in_active = true;
                next_ext->bf16_in_p2p = true;
                next_ext->bf16_in_p2p_sem = false;
                next_ext->bf16_in_p2p_gen = 0u;
                next_ext->bf16_in_p2p_free_sem = nullptr;
                next_ext->bf16_in_slot = slot;
                next_ext->bf16_in_mode = fmt_mode;
                next_ext->bf16_in_row_bytes = row_bytes;
                next_ext->bf16_in_host = nullptr;
                next_ext->bf16_in_piece_ev = (issued > 1) ? ext->piece_ev[slot] : nullptr;
                next_ext->bf16_in_pieces = (issued > 1) ? issued : 0;
                next_ext->bf16_in_ev = ext->p2p_ev[slot];
                next_ext->bf16_in_total_n = T;
                return 1;
            }
            if (!p2p_err.empty()) {
                err = p2p_err;
                return -1;
            }
            // Small-tail (<64 KiB) or capture fallback: fence pack_done before legacy mode==2
            // peer copy since begin_agx skipped blocking pack_done sync under pf_p2p_pieced_dma_ce.
            if (ext->pack_done[slot] != nullptr && cudaEventSynchronize(ext->pack_done[slot]) != cudaSuccess) {
                err = std::string("prefill_agx: P2P fallback pack sync failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
        if (!next_ext->ensure_bf16_in(slot, total_bytes, err)) return -1;
        const cudaStream_t cs = static_cast<cudaStream_t>(src_stream);
        const strata::core::OnDevice on_s(ext->device);
        std::string ce_err;
        if (global_vulcan_dma_ce_router().try_copy_p2p_async(
                next_ext->device, next_ext->d_bf16_in[slot], ext->device, ext->d_bf16_out[0],
                total_bytes, src_stream, nullptr, nullptr, 0u, ce_err)) {
            void* ce_st = global_vulcan_dma_ce_router().get_ce_stream(ext->device, VulcanDmaTransferKind::kP2P);
            if (ce_st == nullptr ||
                cudaEventRecord(ext->p2p_ev[slot], static_cast<cudaStream_t>(ce_st)) != cudaSuccess) {
                err = std::string("prefill_agx: P2P DMA CE event record failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        } else {
            if (!ce_err.empty()) {
                err = ce_err;
                return -1;
            }
            if (cudaMemcpyPeerAsync(next_ext->d_bf16_in[slot], next_ext->device, ext->d_bf16_out[0], ext->device, total_bytes, cs) != cudaSuccess ||
                cudaEventRecord(ext->p2p_ev[slot], cs) != cudaSuccess) {
                err = std::string("prefill_agx: P2P handoff peer copy failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
        ext->p2p_in_flight[slot] = true;
        ext->last_p2p_slot = slot;
        ext->last_finished_send_mode = mode;
        next_ext->bf16_in_active = true;
        next_ext->bf16_in_p2p = true;
        next_ext->bf16_in_p2p_sem = false;
        next_ext->bf16_in_p2p_gen = 0u;
        next_ext->bf16_in_p2p_free_sem = nullptr;
        next_ext->bf16_in_slot = slot;
        next_ext->bf16_in_mode = fmt_mode;
        next_ext->bf16_in_row_bytes = row_bytes;
        next_ext->bf16_in_host = nullptr;
        next_ext->bf16_in_piece_ev = nullptr;
        next_ext->bf16_in_pieces = 0;
        next_ext->bf16_in_ev = ext->p2p_ev[slot];
        next_ext->bf16_in_total_n = T;
        return 1;
    }

    // Arm double-buffered async H2D slots while next_ext is idle so subsequent chunks prefetch cleanly.
    if (prefill_env().pf_handoff_async_h2d) {
        if (!next_ext->ensure_bf16_in_async(total_bytes, err, row_bytes)) return -1;
    }

    const int hp = std::clamp(ext->pending_hp > 0 ? ext->pending_hp : hand_pieces, 0, kPfHandoffPiecesMax);
    next_ext->bf16_in_active = true;
    next_ext->bf16_in_p2p = false;
    next_ext->bf16_in_p2p_sem = false;
    next_ext->bf16_in_p2p_gen = 0u;
    next_ext->bf16_in_p2p_free_sem = nullptr;
    next_ext->bf16_in_slot = slot;
    next_ext->bf16_in_mode = fmt_mode;
    next_ext->bf16_in_row_bytes = row_bytes;
    next_ext->bf16_in_host = ext->h_bf16[slot];
    next_ext->bf16_in_piece_ev = (hp > 0) ? ext->piece_ev[slot] : nullptr;
    next_ext->bf16_in_pieces = hp;
    next_ext->bf16_in_ev = ext->d2h_done[slot];
    next_ext->bf16_in_total_n = T;
    return 1;
}

void prefill_bf16_handoff_clear_in_agx(ExtPtr<PrefillExt>& ext) noexcept {
    if (!ext) return;
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        if (ext->h2d_stream != nullptr) {
            const strata::core::OnDevice on(ext->device);
            (void) cudaStreamSynchronize(ext->h2d_stream);
            (void) cudaGetLastError();
        }
        ext->h2d_prefetched[0] = false;
        ext->h2d_prefetched[1] = false;
        ext->h2d_done_rec[0] = false;
        ext->h2d_done_rec[1] = false;
        ext->unpack_done_rec[0] = false;
        ext->unpack_done_rec[1] = false;
    }
    ext->zc_in_active = false;
    ext->zc_in_ready_ev = nullptr;
    ext->zc_in_total_n = 0;
    ext->zc_active_slot = -1;
    ext->zc_h2d_active_slot = -1;
    ext->s3_r_active_slot = -1;
    ext->s3_r_dbl_active = false;
    ext->fused_exit_packed = false;
    ext->pieced_active_slot = -1;
    ext->last_finished_send_mode = 0;
    ext->cur_hand_slot = -1;
    ext->bf16_in_active = false;
    ext->bf16_in_p2p = false;
    ext->bf16_in_p2p_sem = false;
    ext->bf16_in_p2p_gen = 0u;
    ext->bf16_in_p2p_free_sem = nullptr;
    ext->bf16_in_slot = 0;
    ext->bf16_in_mode = kPfFmtFp32;
    ext->bf16_in_row_bytes = 0;
    ext->bf16_in_host = nullptr;
    ext->bf16_in_piece_ev = nullptr;
    ext->bf16_in_pieces = 0;
    ext->bf16_in_ev = nullptr;
    ext->bf16_in_total_n = 0;
    ext->sm86_pf_wc_in_active = false;
    ext->sm86_pf_wc_in_chan = nullptr;
    ext->sm86_pf_wc_in_slot = 0;
    ext->sm86_pf_wc_in_gen = 0u;
    ext->sm86_pf_wc_in_T = 0;
    ext->sm86_pf_wc_in_D = 0;
    ext->packed_ce_in_active = false;
    ext->packed_ce_in_slot = 0;
    ext->packed_ce_in_mode = kPfFmtFp32;
    ext->packed_ce_in_row_bytes = 0u;
    ext->packed_ce_in_total_n = 0;
    ext->packed_ce_in_pieces = 0;
    ext->packed_ce_in_piece_ev = nullptr;
    ext->packed_ce_in_ev = nullptr;
}

int prefill_packed_handoff_enqueue_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    int hand_buf,
    const float* src_R,
    int64_t T,
    int64_t D,
    void* src_stream,
    std::string& err) noexcept {
    if (next_ext) {
        next_ext->packed_ce_in_active = false;
        next_ext->packed_ce_in_piece_ev = nullptr;
        next_ext->packed_ce_in_pieces = 0;
        next_ext->packed_ce_in_ev = nullptr;
    }
    const bool ce_enabled = pf_packed_handoff_ce_enabled();
    if (!ce_enabled || !ext || !next_ext || src_R == nullptr || src_stream == nullptr ||
        T <= 0 || D <= 0 || ext->device == next_ext->device) {
        return 0;
    }

    ext->link_next_stage(next_ext.get());
    const int slot = hand_buf & 1;
    const bool bf16_opt_in = pf_packed_handoff_bf16_enabled();

    // Check active zero-copy R_slot[1] collision and pointer aliasing before touching d_bf16_in[0..1].
    const bool zc_busy =
        ext->zc_in_active || next_ext->zc_in_active ||
        ext->zc_active_slot >= 0 || next_ext->zc_active_slot >= 0 ||
        next_ext->zc_h2d_active_slot >= 0 ||
        ext->zc_p2p_in_flight || next_ext->zc_p2p_in_flight;

    size_t out_cap = ext->bf16_out_dev_cap_bytes[0];
    size_t in_cap_min = 0u;
    bool ptr_alias = false;
    {
        std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
        const size_t c0 = (next_ext->d_bf16_in[0] != nullptr) ? next_ext->bf16_in_dev_cap_bytes[0] : 0u;
        const size_t c1 = (next_ext->d_bf16_in[1] != nullptr) ? next_ext->bf16_in_dev_cap_bytes[1] : 0u;
        in_cap_min = std::min(c0, c1);
        if (next_ext->r_slot0_ptr != nullptr &&
            (reinterpret_cast<const void*>(next_ext->d_bf16_in[0]) == static_cast<const void*>(next_ext->r_slot0_ptr) ||
             reinterpret_cast<const void*>(next_ext->d_bf16_in[1]) == static_cast<const void*>(next_ext->r_slot0_ptr))) {
            ptr_alias = true;
        }
    }
    if (ext->d_bf16_out[0] != nullptr &&
        reinterpret_cast<const void*>(ext->d_bf16_out[0]) == static_cast<const void*>(src_R)) {
        ptr_alias = true;
    }

    const size_t row_bytes_probe = static_cast<size_t>(D) * (bf16_opt_in ? sizeof(uint16_t) : sizeof(float));
    const size_t total_bytes_probe = static_cast<size_t>(T) * row_bytes_probe;
    const size_t need_out = (ext->d_bf16_out[0] == nullptr || out_cap < total_bytes_probe) ? total_bytes_probe : 0u;
    size_t need_in = 0u;
    {
        std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
        for (int b = 0; b < 2; ++b) {
            if (next_ext->d_bf16_in[b] == nullptr || next_ext->bf16_in_dev_cap_bytes[b] < total_bytes_probe) {
                need_in += total_bytes_probe;
            }
        }
    }
    const bool alloc_floor_ok =
        pf_packed_vram_floor_ok(ext->device, need_out) &&
        pf_packed_vram_floor_ok(next_ext->device, need_in);

    const PrefillPackedCeDecision dec = prefill_eval_packed_handoff_ce_agx(
        ce_enabled, bf16_opt_in, T, D, zc_busy, ptr_alias, out_cap, in_cap_min, alloc_floor_ok);
    if (!dec.active) {
        return 0;
    }

    const int fmt_mode = dec.fmt_mode;
    const size_t row_bytes = dec.row_bytes;
    const size_t total_bytes = dec.total_bytes;

    const cudaStream_t cs = static_cast<cudaStream_t>(src_stream);
    const strata::core::OnDevice on_s(ext->device);
    {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return 0;
        }
    }

    // Pre-check pieced DMA CE plan before allocating or packing so tiny/ineligible batches fall back with 0 work.
    const int req_pcs = kPfP2pPiecedDefaultPieces;
    const PfP2pPiecedPlan pre_plan = pf_p2p_compute_pieced_plan(
        /*enabled=*/true, /*p2p_available=*/true, /*is_capturing=*/false, T, row_bytes, req_pcs, true);
    if (!pre_plan.active) {
        return 0;
    }

    if (!ext->ensure_bf16_producer(/*out_slot=*/0, total_bytes, req_pcs, /*need_host=*/false, err, row_bytes) ||
        !ext->ensure_p2p_piece_events(req_pcs, err) ||
        !next_ext->ensure_bf16_in_p2p_slot(0, total_bytes, err, row_bytes) ||
        !next_ext->ensure_bf16_in_p2p_slot(1, total_bytes, err, row_bytes)) {
        return -1;
    }

    // Fence any prior CE P2P read from ext->d_bf16_out[0] before packing this super-batch.
    for (int b = 0; b < 2; ++b) {
        if (ext->p2p_in_flight[b] && ext->p2p_ev[b] != nullptr) {
            if (cudaStreamWaitEvent(cs, ext->p2p_ev[b], 0) != cudaSuccess) {
                err = std::string("prefill_agx: packed CE prev-P2P wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
        }
    }
    if (!pf_handoff_pack_dispatch(fmt_mode, src_R, ext->d_bf16_out[0], T, D, src_stream)) {
        err = "prefill_agx: packed CE handoff pack failed";
        return -1;
    }
    if (cudaEventRecord(ext->pack_done[slot], cs) != cudaSuccess) {
        err = std::string("prefill_agx: packed CE pack_done record failed: ") +
              cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    ext->pack_done_rec[slot] = true;

    uint8_t* dst_slot_ptr = nullptr;
    void* dst_unpack_ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(next_ext->h2d_mu);
        if (next_ext->d_bf16_in[slot] == nullptr || next_ext->bf16_in_dev_cap_bytes[slot] < total_bytes) {
            return 0;
        }
        dst_slot_ptr = next_ext->d_bf16_in[slot];
        if (next_ext->unpack_done_rec[slot] && next_ext->unpack_done[slot] != nullptr) {
            dst_unpack_ev = static_cast<void*>(next_ext->unpack_done[slot]);
        }
    }

    int issued = 0;
    auto& router = global_pf_p2p_pieced_dma_ce_router();
    if (router.enabled()) {
        void* piece_ev_ptrs[kPfP2pPiecedMaxPieces] = {};
        for (int i = 0; i < req_pcs; ++i) piece_ev_ptrs[i] = static_cast<void*>(ext->piece_ev[slot][i]);
        std::string p2p_err;
        if (!router.enqueue_pieced_p2p_async(
                ext->device, next_ext->device, ext->d_bf16_out[0], dst_slot_ptr,
                T, row_bytes, req_pcs,
                static_cast<void*>(ext->pack_done[slot]), dst_unpack_ev,
                piece_ev_ptrs, req_pcs, static_cast<void*>(ext->p2p_ev[slot]),
                /*is_early_enqueue=*/true, issued, p2p_err)) {
            if (!p2p_err.empty()) {
                err = p2p_err;
                return -1;
            }
            return 0;
        }
    } else {
        // Standalone STRATA_PREFILL_PACKED_HANDOFF_CE=1 (without global STRATA_PF_P2P_PIECED_DMA_CE=1):
        // reuse the exact same per-device CE stream from PfP2pPiecedDmaCeRouter.
        std::string ce_err;
        if (!router.ensure_device(ext->device, ce_err)) {
            if (!ce_err.empty()) {
                err = ce_err;
                return -1;
            }
            return 0;
        }
        cudaStream_t ce_st = static_cast<cudaStream_t>(router.get_p2p_stream(ext->device));
        if (ce_st == nullptr) return 0;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ce_st, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return 0;
        }

        cudaError_t ce = cudaStreamWaitEvent(ce_st, ext->pack_done[slot], 0u);
        if (ce == cudaSuccess && dst_unpack_ev != nullptr) {
            ce = cudaStreamWaitEvent(ce_st, static_cast<cudaEvent_t>(dst_unpack_ev), 0u);
        }
        for (int i = 0; ce == cudaSuccess && i < pre_plan.num_pieces; ++i) {
            const PfP2pPieceRange& pc = pre_plan.pieces[static_cast<size_t>(i)];
            if (pc.byte_len == 0u) continue;
            ce = cudaMemcpyPeerAsync(dst_slot_ptr + pc.byte_offset, next_ext->device,
                                     ext->d_bf16_out[0] + pc.byte_offset, ext->device,
                                     pc.byte_len, ce_st);
            if (ce == cudaSuccess && ext->piece_ev[slot][i] != nullptr) {
                ce = cudaEventRecord(ext->piece_ev[slot][i], ce_st);
            }
        }
        if (ce == cudaSuccess) {
            ce = cudaEventRecord(ext->p2p_ev[slot], ce_st);
        }
        if (ce != cudaSuccess) {
            err = std::string("prefill_agx: packed CE peer copy failed: ") + cudaGetErrorString(ce);
            (void) cudaGetLastError();
            return -1;
        }
        (void) cudaStreamQuery(ce_st);
        issued = pre_plan.num_pieces;
    }

    ext->p2p_in_flight[slot] = true;
    ext->last_p2p_slot = slot;
    ext->packed_ce_used = true;

    next_ext->packed_ce_in_active = true;
    next_ext->packed_ce_in_slot = slot;
    next_ext->packed_ce_in_mode = fmt_mode;
    next_ext->packed_ce_in_row_bytes = row_bytes;
    next_ext->packed_ce_in_total_n = T;
    next_ext->packed_ce_in_pieces = (issued > 1) ? issued : 0;
    next_ext->packed_ce_in_piece_ev = (issued > 1) ? ext->piece_ev[slot] : nullptr;
    next_ext->packed_ce_in_ev = ext->p2p_ev[slot];
    next_ext->packed_ce_used = true;

    static std::atomic<bool> logged_packed_ce{false};
    if (!logged_packed_ce.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx prefill: packed-conveyor pieced DMA CE handoff active "
                     "(STRATA_PREFILL_PACKED_HANDOFF_CE=1 [%s], pieces=%d, %.2f MiB/batch, GPU%d -> GPU%d)\n",
                     pf_handoff_fmt_name(fmt_mode), issued,
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                     ext->device, next_ext->device);
    }
    return 1;
}

int prefill_packed_handoff_receive_agx(
    ExtPtr<PrefillExt>& ext,
    float* dst_R,
    int64_t T,
    int64_t D,
    void* stream,
    std::string& err) noexcept {
    if (!ext || !ext->packed_ce_in_active) return 0;
    const int slot = ext->packed_ce_in_slot & 1;
    const int fmt_mode = ext->packed_ce_in_mode;
    const size_t row_bytes = (ext->packed_ce_in_row_bytes > 0u)
                                 ? ext->packed_ce_in_row_bytes
                                 : pf_handoff_row_bytes_for(fmt_mode, D);
    const size_t total_bytes = static_cast<size_t>(T) * row_bytes;
    const int64_t expected_n = ext->packed_ce_in_total_n;
    const int pieces = ext->packed_ce_in_pieces;
    const cudaEvent_t* piece_evs = ext->packed_ce_in_piece_ev;
    const cudaEvent_t done_ev = ext->packed_ce_in_ev;

    // Clear incoming descriptor unconditionally before work so stale state never survives an error.
    ext->packed_ce_in_active = false;
    ext->packed_ce_in_piece_ev = nullptr;
    ext->packed_ce_in_pieces = 0;
    ext->packed_ce_in_ev = nullptr;

    if (dst_R == nullptr || stream == nullptr || T <= 0 || D <= 0 || T != expected_n ||
        ext->d_bf16_in[slot] == nullptr || ext->bf16_in_dev_cap_bytes[slot] < total_bytes) {
        err = "prefill_agx: packed CE incoming buffer missing or out of bounds";
        return -1;
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (pieces > 1 && piece_evs != nullptr) {
        const PfP2pPiecedPlan rplan = pf_p2p_compute_pieced_plan(
            /*enabled=*/true, /*p2p_available=*/true, /*is_capturing=*/false, T, row_bytes, pieces, true);
        if (rplan.active && rplan.num_pieces == pieces) {
            for (int i = 0; i < rplan.num_pieces; ++i) {
                const PfP2pPieceRange& pc = rplan.pieces[static_cast<size_t>(i)];
                if (piece_evs[i] != nullptr &&
                    cudaStreamWaitEvent(cs, piece_evs[i], 0) != cudaSuccess) {
                    err = std::string("prefill_agx: packed CE piece wait failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return -1;
                }
                if (pc.num_rows > 0) {
                    if (!pf_handoff_unpack_dispatch(
                            fmt_mode,
                            ext->d_bf16_in[slot] + pc.byte_offset,
                            dst_R + static_cast<size_t>(pc.row_begin) * static_cast<size_t>(D),
                            pc.num_rows, D, stream)) {
                        err = "prefill_agx: packed CE piece unpack failed";
                        return -1;
                    }
                }
            }
        } else {
            if (done_ev != nullptr && cudaStreamWaitEvent(cs, done_ev, 0) != cudaSuccess) {
                err = std::string("prefill_agx: packed CE done wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (!pf_handoff_unpack_dispatch(fmt_mode, ext->d_bf16_in[slot], dst_R, T, D, stream)) {
                err = "prefill_agx: packed CE unpack failed";
                return -1;
            }
        }
    } else {
        if (done_ev != nullptr && cudaStreamWaitEvent(cs, done_ev, 0) != cudaSuccess) {
            err = std::string("prefill_agx: packed CE done wait failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (!pf_handoff_unpack_dispatch(fmt_mode, ext->d_bf16_in[slot], dst_R, T, D, stream)) {
            err = "prefill_agx: packed CE unpack failed";
            return -1;
        }
    }

    if (ext->unpack_done[slot] != nullptr) {
        if (cudaEventRecord(ext->unpack_done[slot], cs) != cudaSuccess) {
            err = std::string("prefill_agx: packed CE unpack_done record failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        (void) cudaStreamQuery(cs);
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        ext->unpack_done_rec[slot] = true;
    }
    return 1;
}

void prefill_packed_handoff_drain_agx(ExtPtr<PrefillExt>& ext) noexcept {
    if (!ext) return;
    (void) global_pf_p2p_pieced_dma_ce_router().sync_device(ext->device);
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        ext->unpack_done_rec[0] = false;
        ext->unpack_done_rec[1] = false;
    }
    ext->p2p_in_flight[0] = false;
    ext->p2p_in_flight[1] = false;
    ext->last_p2p_slot = -1;
    ext->pack_done_rec[0] = false;
    ext->pack_done_rec[1] = false;
    ext->packed_ce_in_active = false;
    ext->packed_ce_in_slot = 0;
    ext->packed_ce_in_mode = kPfFmtFp32;
    ext->packed_ce_in_row_bytes = 0u;
    ext->packed_ce_in_total_n = 0;
    ext->packed_ce_in_pieces = 0;
    ext->packed_ce_in_piece_ev = nullptr;
    ext->packed_ce_in_ev = nullptr;
    ext->packed_ce_used = false;
}

void prefill_bind_green_streams_agx(
    ExtPtr<PrefillExt>& ext,
    void* green_pf_cs,
    void* green_pf_side,
    int64_t min_tokens) noexcept {
    if (!ext) return;
    ext->green_pf_cs = static_cast<cudaStream_t>(green_pf_cs);
    ext->green_pf_side = static_cast<cudaStream_t>(green_pf_side);
    ext->green_min_tokens = min_tokens > 0 ? min_tokens : 0;
}

bool prefill_enter_green_run_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t n_tokens,
    bool decode_active,
    void* cur_cs,
    void*& out_cs,
    void*& out_side) noexcept {
    if (!ext || !decode_active || ext->green_pf_cs == nullptr || n_tokens < ext->green_min_tokens) return false;
    if (ext->green_run_active) return false;
    if (cur_cs == static_cast<void*>(ext->green_pf_cs)) return false;
    ext->green_saved_cs = static_cast<cudaStream_t>(cur_cs);
    ext->green_run_active = true;
    out_cs = static_cast<void*>(ext->green_pf_cs);
    out_side = static_cast<void*>(ext->green_pf_side);
    return true;
}

void* prefill_leave_green_run_agx(
    ExtPtr<PrefillExt>& ext,
    void* active_cs) noexcept {
    if (!ext || !ext->green_run_active) return nullptr;
    if (active_cs != nullptr) {
        const strata::core::OnDevice on(ext->device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(active_cs));
        (void) cudaGetLastError();
    }
    ext->green_run_active = false;
    void* prev = static_cast<void*>(ext->green_saved_cs);
    ext->green_saved_cs = nullptr;
    return prev;
}

void prefill_bind_green_partition_agx(
    ExtPtr<PrefillExt>& ext,
    const strata::core::GreenPartition* green_part) noexcept {
    if (!ext) return;
    ext->green_part = green_part;
}

int prefill_sync_green_chunk_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t remaining_tokens,
    bool decode_active,
    void* cur_cs,
    void*& out_cs,
    void*& out_side) noexcept {
    if (!ext || ext->green_pf_cs == nullptr) return 0;
    if (!ext->green_run_active) {
        if (cur_cs == static_cast<void*>(ext->green_pf_cs)) return 0;
        if (!decode_active || remaining_tokens < ext->green_min_tokens) return 0;
        if (cur_cs != nullptr) {
            const strata::core::OnDevice on(ext->device);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cur_cs));
            if (ext->p2p_stream != nullptr) (void) cudaStreamSynchronize(ext->p2p_stream);
            (void) cudaGetLastError();
        }
        ext->green_saved_cs = static_cast<cudaStream_t>(cur_cs);
        ext->green_run_active = true;
        out_cs = static_cast<void*>(ext->green_pf_cs);
        out_side = static_cast<void*>(ext->green_pf_side);
        return 1;
    }
    if (decode_active) return 0;
    if (cur_cs != nullptr) {
        const strata::core::OnDevice on(ext->device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cur_cs));
        if (ext->p2p_stream != nullptr) (void) cudaStreamSynchronize(ext->p2p_stream);
        (void) cudaGetLastError();
    }
    ext->green_run_active = false;
    out_cs = static_cast<void*>(ext->green_saved_cs);
    out_side = nullptr;
    ext->green_saved_cs = nullptr;
    return -1;
}

bool prefill_shadow_vram_floor_ok_agx(size_t free_bytes, size_t need_bytes) noexcept {
    constexpr size_t kMinFreeAfterShadow = size_t(600) << 20;
    return need_bytes > 0u && free_bytes >= kMinFreeAfterShadow &&
           (free_bytes - kMinFreeAfterShadow) >= need_bytes;
}

strata::core::SessionState& prefill_working_session_agx(
    ExtPtr<PrefillExt>& ext,
    strata::core::SessionState& real_ss,
    const strata::core::ModelGeometry& g,
    void* stream,
    bool has_on_stage_chunk,
    bool is_intermediate,
    bool is_cyclic,
    bool ckpt_can_fire) noexcept {
    const bool allow_stage = is_intermediate || (prefill_env().pf_async_ckpt_mode >= 2);
    if (!prefill_env().pf_async_ckpt || !has_on_stage_chunk || !allow_stage || !ext ||
        real_ss.gdn_defer != nullptr ||
        (gdn_replay_ssm_or_state16_active_agx() && !gdn_deltalog_split4_enabled_agx()) ||
        env().gdn_cow_fork || is_cyclic) {
        return real_ss;
    }
    if (ext->shadow_active && ext->bound_real_ss == &real_ss) {
        return ext->work_ss;
    }
    // Skip shadow allocation/copy/drain flush when no periodic checkpoint can fire during this run.
    if (!ckpt_can_fire) {
        return real_ss;
    }
    if (!ext->ensure_shadow_state(real_ss, g)) {
        return real_ss;
    }
    const strata::core::OnDevice on(ext->device);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (gdn_deltalog_split4_enabled_agx() && real_ss.gdn_state != nullptr) {
        // Materialize any pending DeltaLog ring entries into real_ss.gdn_state ONCE on prefill entry
        // before copying real_ss -> work_ss (leaves real_ss ring clean with head_len=0).
        real_ss.flush_gdn_deferred(stream);
    }
    if (!ext->copy_running_state_d2d(real_ss, ext->work_ss, cs)) {
        const cudaError_t e = cudaPeekAtLastError();
        if (e != cudaErrorUnknown && e != cudaSuccess) {
            (void) cudaGetLastError();
        }
        std::fprintf(stderr,
                     "strata-agx prefill: working session D2D failed: dev=%d err=%d (%s)\n",
                     ext->device, static_cast<int>(e), cudaGetErrorString(e));
        return real_ss;
    }
    ext->shadow_active = true;
    ext->drain_commit_shadow = true;
    ext->bound_real_ss = &real_ss;
    ext->ckpt_pending_next_due = -1;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx prefill: async stage checkpoints active (STRATA_PF_ASYNC_CKPT=1, "
                     "shadow=%.1f MiB/stage, floor=600 MiB)\n",
                     static_cast<double>(ext->shadow_arena_bytes) / (1024.0 * 1024.0));
    }
    return ext->work_ss;
}

bool prefill_sparse_anchor_can_fire_agx(int64_t pos0, int64_t n, int64_t idx_block) noexcept {
    if (!sparse_gdn_anchors_enabled_env() || env().gdn_cow_fork) return false;
    return sparse_gdn_anchor_has_boundary_in_range(pos0, n, sparse_gdn_anchor_stride_env(), idx_block);
}

bool prefill_async_ckpt_submit_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t done,
    void* stream,
    const std::function<bool(int64_t, std::string&)>& on_stage_chunk,
    std::string& err,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due) noexcept {
    if (!on_stage_chunk) return true;
    const int64_t next_due = on_stage_ckpt_due ? on_stage_ckpt_due(done) : 1;
    if (next_due == 0) return true;
    if (!ext || !ext->shadow_active || ext->bound_real_ss == nullptr) {
        // When zero-copy BAR1-P2P skipped host pack_done sync and shadow_active is false (e.g.
        // STRATA_PF_ASYNC_CKPT=0 with a due periodic checkpoint), sync stream before synchronous save.
        if (stream != nullptr) {
            if (ext) {
                const strata::core::OnDevice on(ext->device);
                if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
                    err = std::string("prefill_agx: sync before stage checkpoint failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
                err = std::string("prefill_agx: sync before stage checkpoint failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (ext && ext->next_stage == nullptr) {
            for (PrefillExt* p = ext->prev_stage; p != nullptr; p = p->prev_stage) {
                std::lock_guard<std::mutex> lk(p->ckpt_mu);
                if (p->ckpt_future.valid() && p->ckpt_in_flight_done <= done) {
                    if (!p->join_ckpt_locked(err)) return false;
                }
            }
        }
        return on_stage_chunk(done, err);
    }

    // 1. Ensure any previous background save on this stage has finished reading frozen real_ss (`A`),
    //    WITHOUT stalling if chunk `c+1` is strictly below the already-known `ckpt_pending_next_due`
    //    while chunk `c`'s worker has not yet advanced `part_next[i]`.
    {
        std::lock_guard<std::mutex> lk(ext->ckpt_mu);
        if (ext->ckpt_in_flight_done >= 0 && done > ext->ckpt_in_flight_done &&
            ext->ckpt_pending_next_due > 0 && done < ext->ckpt_pending_next_due) {
            return true;
        }
        if (!ext->join_ckpt_locked(err)) return false;
    }
    // Re-check boundary gate after join in case an in-flight worker just advanced part_next[i].
    const int64_t next_due2 = on_stage_ckpt_due ? on_stage_ckpt_due(done) : 1;
    if (next_due2 == 0) return true;

    const bool have_ring = ext->ensure_ckpt_pinned_ring();

    // 2. Snapshot working shadow `B` -> frozen real_ss `A` via ~20 us on-GPU D2D (non-blocking).
    {
        const strata::core::OnDevice on(ext->device);
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        const bool d2d_ok = ext->copy_running_state_d2d(ext->work_ss, *ext->bound_real_ss, cs);
        cudaError_t se = cudaSuccess;
        if (!d2d_ok) {
            se = cudaPeekAtLastError();
            if (se != cudaErrorUnknown && se != cudaSuccess) {
                (void) cudaGetLastError();
            }
        } else {
            se = cudaEventRecord(ext->ckpt_ready_ev, cs);
        }
        if (!d2d_ok || se != cudaSuccess) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: async checkpoint shadow D2D failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(se), cudaGetErrorString(se));
            err = buf;
            std::fprintf(stderr, "strata serve: checkpoint submit: %s\n", err.c_str());
            return false;
        }
        (void) cudaStreamQuery(cs);
    }

    // 3. Dispatch on_stage_chunk(done) to this stage's background worker.
    //    When the per-stage pinned ring is active, prefill_save_stage_ckpt_pinned_agx orders
    //    ckpt_d2h_stream after ckpt_ready_ev on GPU via cudaStreamWaitEvent (or host
    //    cudaEventSynchronize on WDDM/WSL2) without stalling before resizing host vectors.
    //    Otherwise sync ckpt_ready_ev off-thread before cb.
    PrefillExt* const self = ext.get();
    auto cb = on_stage_chunk;
    std::lock_guard<std::mutex> lk(ext->ckpt_mu);
    ext->ckpt_err.clear();
    ext->ckpt_in_flight_done = done;
    ext->ckpt_pending_next_due = (next_due2 > done) ? next_due2 : -1;
    ext->ckpt_snap_pending.store(true, std::memory_order_release);
    ext->ckpt_future = ext->ckpt_worker.submit(std::packaged_task<bool()>([self, done, have_ring, cb = std::move(cb)]() mutable -> bool {
        const strata::core::OnDevice on(self->device);
        if (self->next_stage == nullptr) {
            std::string prev_err;
            for (PrefillExt* p = self->prev_stage; p != nullptr; p = p->prev_stage) {
                std::lock_guard<std::mutex> lk(p->ckpt_mu);
                if (p->ckpt_future.valid() && p->ckpt_in_flight_done <= done) {
                    if (!p->join_ckpt_locked(prev_err)) {
                        if (self->ckpt_snap_pending.exchange(false, std::memory_order_acq_rel)) {
                            (void) cudaEventSynchronize(self->ckpt_ready_ev);
                        }
                        self->ckpt_err = std::move(prev_err);
                        return false;
                    }
                }
            }
        }
        if (!have_ring) {
            const cudaError_t we = cudaEventSynchronize(self->ckpt_ready_ev);
            self->ckpt_snap_pending.store(false, std::memory_order_release);
            if (we != cudaSuccess) {
                char buf[192];
                std::snprintf(buf, sizeof(buf),
                              "prefill_agx: async checkpoint ready wait failed: dev=%d err=%d (%s)",
                              self->device, static_cast<int>(we), cudaGetErrorString(we));
                self->ckpt_err = buf;
                return false;
            }
        }
        std::string cb_err;
        if (!cb(done, cb_err)) {
            if (self->ckpt_snap_pending.exchange(false, std::memory_order_acq_rel)) {
                (void) cudaEventSynchronize(self->ckpt_ready_ev);
            }
            self->ckpt_err = std::move(cb_err);
            return false;
        }
        if (self->ckpt_snap_pending.exchange(false, std::memory_order_acq_rel)) {
            (void) cudaEventSynchronize(self->ckpt_ready_ev);
        }
        return true;
    }));
    return true;
}

bool prefill_async_ckpt_barrier_up_to_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t done,
    std::string& err,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due,
    void* stream) noexcept {
    if (!ext || !prefill_env().pf_async_ckpt) return true;
    if (on_stage_ckpt_due && on_stage_ckpt_due(done) == 0) return true;
    for (PrefillExt* p = ext->prev_stage; p != nullptr; p = p->prev_stage) {
        std::lock_guard<std::mutex> lk(p->ckpt_mu);
        if (p->ckpt_future.valid() && p->ckpt_in_flight_done <= done) {
            if (!p->join_ckpt_locked(err)) return false;
        }
    }
    // Arm Stage 3's own snapshot event on m.cs so Stage 3's upcoming on_stage_chunk D2H runs
    // through Stage 3's dedicated ckpt_d2h_stream + 2 x 4 MiB portable pinned ring cleanly.
    if (stream != nullptr && ext->ensure_ckpt_pinned_ring()) {
        const strata::core::OnDevice on(ext->device);
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        const cudaError_t re = cudaEventRecord(ext->ckpt_ready_ev, cs);
        if (re == cudaSuccess) {
            (void) cudaStreamQuery(cs);
            ext->ckpt_snap_pending.store(true, std::memory_order_release);
        } else {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: ckpt_ready_ev record failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(re), cudaGetErrorString(re));
            err = buf;
            std::fprintf(stderr, "strata serve: checkpoint barrier: %s\n", err.c_str());
            return false;
        }
    }
    return true;
}

int prefill_save_stage_ckpt_pinned_agx(
    ExtPtr<PrefillExt>& ext,
    strata::core::ConversationCheckpoint& dst,
    const strata::core::SessionState& ss,
    const strata::core::ModelGeometry& g,
    int64_t lb,
    int64_t le,
    int64_t done,
    std::string& err) noexcept {
    (void) lb;
    (void) le;
    (void) done;
    if ((!prefill_env().pf_async_ckpt && !prefill_env().pf_async_ckpt_pinned) || !ext) return 0;

    auto sync_snap_for_fallback = [&]() noexcept {
        if (ext->ckpt_snap_pending.exchange(false, std::memory_order_acq_rel) && ext->ckpt_ready_ev != nullptr) {
            const strata::core::OnDevice on(ext->device);
            const cudaError_t se = cudaEventSynchronize(ext->ckpt_ready_ev);
            if (se != cudaSuccess) {
                std::fprintf(stderr,
                             "strata serve: checkpoint save: ckpt_ready_ev fallback sync failed: dev=%d err=%d (%s)\n",
                             ext->device, static_cast<int>(se), cudaGetErrorString(se));
            }
        }
        if (ext->ckpt_ver_ev_pending.exchange(false, std::memory_order_acq_rel) && ext->ckpt_ver_ev != nullptr) {
            const strata::core::OnDevice on(ext->device);
            const cudaError_t se = cudaEventSynchronize(ext->ckpt_ver_ev);
            if (se != cudaSuccess) {
                std::fprintf(stderr,
                             "strata serve: checkpoint save: ckpt_ver_ev fallback sync failed: dev=%d err=%d (%s)\n",
                             ext->device, static_cast<int>(se), cudaGetErrorString(se));
            }
        }
    };

    if (ss.gdn_defer != nullptr ||
        (gdn_replay_ssm_or_state16_active_agx() && !gdn_deltalog_split4_enabled_agx()) ||
        env().gdn_cow_fork) {
        sync_snap_for_fallback();
        return 0;
    }

    const strata::core::OnDevice on(ext->device);
    if (!ext->ensure_ckpt_pinned_ring()) {
        sync_snap_for_fallback();
        return 0;
    }

    // Mirror upstream checkpoint_targets() validation line-for-line.
    strata::core::ConversationStateSizes z{};
    if (!strata::core::conversation_session_sizes(g, ss, z, err)) {
        sync_snap_for_fallback();
        std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
        return -1;
    }
    const size_t layers = static_cast<size_t>(std::max<int64_t>(ss.qsa_alloc, 0));
    const size_t tokens = dst.ids.size();
    if (ss.max_cells < 0 || tokens > static_cast<uint64_t>(ss.max_cells) ||
        (z.gdn > 0u && ss.gdn_state == nullptr) ||
        (layers > 0u && ss.qsa_states == nullptr)) {
        sync_snap_for_fallback();
        err = "conversation snapshot: invalid session running-state targets";
        std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
        return -1;
    }
    const auto block = strata::kernels::qsa_real_shapes().idx_block;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j];
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > static_cast<uint64_t>(st.max_cells) ||
            (tokens > 0u && tokens / static_cast<uint64_t>(block) >=
                                static_cast<uint64_t>(std::max<int64_t>(0, st.idx_pooled_rows)))) {
            sync_snap_for_fallback();
            err = "conversation snapshot: invalid indexer running-state target";
            std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
            return -1;
        }
    }

    // Resize destination vectors BEFORE issuing D2H so page faults overlap with GPU D2D completion.
    try {
        dst.shared_payload.reset();
        dst.dev_tag = 0;
        dst.gdn.resize(z.gdn);
        dst.ple.resize(ss.ple_hist ? z.ple : 0u);
        dst.tails.resize(layers * z.tail);
        dst.dead.resize(layers * z.dead);
        dst.block_pos.resize(layers * z.block_pos);
    } catch (const std::exception& ex) {
        sync_snap_for_fallback();
        err = std::string("conversation snapshot host alloc: ") + ex.what();
        std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
        return -1;
    }

    // Strict GPU ordering: wait on ckpt_ready_ev (D2D shadow->real on stages 0..2, or m.cs on stage 3)
    // plus optional verifier stream event (`STRATA_PF_ASYNC_CKPT_PINNED=1`).
    // On WDDM/WSL2, cross-thread cudaStreamWaitEvent on a cudaStreamNonBlocking stream can fail with
    // cudaErrorUnknown; use cudaEventSynchronize directly on WDDM before issuing D2H on ckpt_d2h_stream.
    // On non-WDDM cross-context streams (e.g. Green Context vs primary ckpt_d2h_stream), if
    // cudaStreamWaitEvent fails, clear sticky error and fall back cleanly to cudaEventSynchronize.
    const bool is_wddm = device_profile_agx(ext->device).is_wddm();
    if (ext->ckpt_snap_pending.exchange(false, std::memory_order_acq_rel) && ext->ckpt_ready_ev != nullptr) {
        cudaError_t we = is_wddm
            ? cudaEventSynchronize(ext->ckpt_ready_ev)
            : cudaStreamWaitEvent(ext->ckpt_d2h_stream, ext->ckpt_ready_ev, 0);
        if (!is_wddm && we != cudaSuccess) {
            (void) cudaGetLastError();
            const cudaError_t se = cudaEventSynchronize(ext->ckpt_ready_ev);
            if (se == cudaSuccess) {
                we = cudaSuccess;
            } else {
                if (se != cudaErrorUnknown) (void) cudaGetLastError();
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "prefill_agx: ckpt_d2h_stream wait failed: dev=%d err=%d (%s) (sync fallback: err=%d (%s))",
                              ext->device, static_cast<int>(we), cudaGetErrorString(we),
                              static_cast<int>(se), cudaGetErrorString(se));
                err = buf;
                std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
                return -1;
            }
        }
        if (we != cudaSuccess) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: ckpt_d2h_stream wait failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(we), cudaGetErrorString(we));
            err = buf;
            std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
            return -1;
        }
    }
    if (ext->ckpt_ver_ev_pending.exchange(false, std::memory_order_acq_rel) && ext->ckpt_ver_ev != nullptr) {
        cudaError_t we = is_wddm
            ? cudaEventSynchronize(ext->ckpt_ver_ev)
            : cudaStreamWaitEvent(ext->ckpt_d2h_stream, ext->ckpt_ver_ev, 0);
        if (!is_wddm && we != cudaSuccess) {
            (void) cudaGetLastError();
            const cudaError_t se = cudaEventSynchronize(ext->ckpt_ver_ev);
            if (se == cudaSuccess) {
                we = cudaSuccess;
            } else {
                if (se != cudaErrorUnknown) (void) cudaGetLastError();
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "prefill_agx: ckpt_d2h_stream ver wait failed: dev=%d err=%d (%s) (sync fallback: err=%d (%s))",
                              ext->device, static_cast<int>(we), cudaGetErrorString(we),
                              static_cast<int>(se), cudaGetErrorString(se));
                err = buf;
                std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
                return -1;
            }
        }
        if (we != cudaSuccess) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "prefill_agx: ckpt_d2h_stream ver wait failed: dev=%d err=%d (%s)",
                          ext->device, static_cast<int>(we), cudaGetErrorString(we));
            err = buf;
            std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
            return -1;
        }
    }
    if (gdn_deltalog_split4_enabled_agx() && ss.gdn_state != nullptr) {
        // Materialize any pending DeltaLog ring entries on non-blocking ckpt_d2h_stream before D2H reads gdn_state
        // (no-op ~2 us when already flushed on prefill entry; zero cudaDeviceSynchronize).
        ss.flush_gdn_deferred(ext->ckpt_d2h_stream);
    }

    struct CopySeg {
        const void* dev_src;
        uint8_t* host_dst;
        size_t bytes;
    };
    std::vector<CopySeg> segs;
    segs.reserve(2u + layers * 3u);
    if (z.gdn > 0u) segs.push_back({ss.gdn_state, dst.gdn.data(), z.gdn});
    if (ss.ple_hist != nullptr && z.ple > 0u) segs.push_back({ss.ple_hist, dst.ple.data(), z.ple});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + j];
        if (z.tail > 0u) segs.push_back({st.idx_tail, dst.tails.data() + j * z.tail, z.tail});
        if (z.dead > 0u) segs.push_back({st.idx_dead, dst.dead.data() + j * z.dead, z.dead});
        if (z.block_pos > 0u) segs.push_back({st.idx_block_pos, dst.block_pos.data() + j * z.block_pos, z.block_pos});
    }

    // Stream all segments through the per-stage 2 x 4 MiB portable pinned ping-pong ring.
    struct PendingHostCopy {
        uint8_t* dst;
        size_t ring_off;
        size_t len;
    };
    std::vector<PendingHostCopy> pending[2];
    size_t used[2] = {0u, 0u};
    bool in_flight[2] = {false, false};
    int cur = 0;
    cudaError_t ce = cudaSuccess;

    auto drain_slot = [&](int s) noexcept -> bool {
        if (!in_flight[s]) return true;
        const cudaError_t se = cudaEventSynchronize(ext->ckpt_slice_ev[s]);
        in_flight[s] = false;
        if (se != cudaSuccess) {
            if (ce == cudaSuccess) ce = se;
            pending[s].clear();
            used[s] = 0u;
            return false;
        }
        const uint8_t* ring = ext->h_ckpt_ring[s];
        for (const auto& pc : pending[s]) {
            std::memcpy(pc.dst, ring + pc.ring_off, pc.len);
        }
        pending[s].clear();
        used[s] = 0u;
        return true;
    };

    for (const CopySeg& seg : segs) {
        size_t off = 0u;
        while (off < seg.bytes && ce == cudaSuccess) {
            if (in_flight[cur] && !drain_slot(cur)) break;
            const size_t avail = PrefillExt::kCkptRingSliceBytes - used[cur];
            const size_t take = std::min(avail, seg.bytes - off);
            ce = cudaMemcpyAsync(ext->h_ckpt_ring[cur] + used[cur],
                                 static_cast<const uint8_t*>(seg.dev_src) + off,
                                 take, cudaMemcpyDeviceToHost, ext->ckpt_d2h_stream);
            if (ce != cudaSuccess) break;
            pending[cur].push_back({seg.host_dst + off, used[cur], take});
            used[cur] += take;
            off += take;
            if (used[cur] == PrefillExt::kCkptRingSliceBytes) {
                ce = cudaEventRecord(ext->ckpt_slice_ev[cur], ext->ckpt_d2h_stream);
                if (ce != cudaSuccess) break;
                in_flight[cur] = true;
                cur ^= 1;
            }
        }
        if (ce != cudaSuccess) break;
    }

    if (ce == cudaSuccess && !in_flight[cur] && used[cur] > 0u) {
        ce = cudaEventRecord(ext->ckpt_slice_ev[cur], ext->ckpt_d2h_stream);
        if (ce == cudaSuccess) {
            in_flight[cur] = true;
        }
    }

    if (ce != cudaSuccess) {
        (void) cudaStreamSynchronize(ext->ckpt_d2h_stream);
        if (ce != cudaErrorUnknown) (void) cudaGetLastError();
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "prefill_agx: pinned checkpoint D2H failed: dev=%d err=%d (%s)",
                      ext->device, static_cast<int>(ce), cudaGetErrorString(ce));
        err = buf;
        std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
        return -1;
    }

    const bool d0 = drain_slot(cur ^ 1);
    const bool d1 = drain_slot(cur);
    if (!d0 || !d1 || ce != cudaSuccess) {
        (void) cudaStreamSynchronize(ext->ckpt_d2h_stream);
        if (ce != cudaErrorUnknown) (void) cudaGetLastError();
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "prefill_agx: pinned checkpoint event sync failed: dev=%d err=%d (%s)",
                      ext->device, static_cast<int>(ce), cudaGetErrorString(ce));
        err = buf;
        std::fprintf(stderr, "strata serve: checkpoint save: %s\n", err.c_str());
        return -1;
    }
    return 1;
}

void prefill_set_drain_commit_agx(ExtPtr<PrefillExt>& ext, bool commit_shadow) noexcept {
    if (!ext) return;
    for (PrefillExt* p = ext.get(); p != nullptr; p = p->next_stage) {
        p->drain_commit_shadow = commit_shadow;
    }
}

bool prefill_on_drain_agx(
    ExtPtr<PrefillExt>& ext,
    strata::core::SessionState* real_ss,
    const strata::core::ModelGeometry* g,
    void* stream,
    std::string& err,
    bool commit_shadow) noexcept {
    (void) g;
    if (!ext) return true;
    bool ok = true;

    // 1. Drain any in-flight D2H / async H2D / BAR1-P2P / zero-copy side streams, reset L2 window, and clear incoming marker.
    const strata::core::OnDevice on(ext->device);
    if (ext->zc_p2p_in_flight) {
        (void) global_pf_p2p_pieced_dma_ce_router().sync_device(ext->device);
        if (ext->p2p_stream != nullptr) {
            if (cudaStreamSynchronize(ext->p2p_stream) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: zero-copy BAR1-P2P side-stream drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (ext->zc_p2p_done_rec[b] && ext->zc_p2p_done_ev[b] != nullptr) {
                if (cudaEventSynchronize(ext->zc_p2p_done_ev[b]) != cudaSuccess) {
                    if (err.empty()) {
                        err = std::string("prefill_agx: zero-copy BAR1-P2P event drain failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                    }
                    ok = false;
                }
            }
        }
        ext->zc_p2p_in_flight = false;
    }
    const bool zc_had_async_tail =
        ext->zc_compute_done_rec[0] || ext->zc_compute_done_rec[1] ||
        ext->zc_stage_done_rec[0] || ext->zc_stage_done_rec[1] ||
        ext->s3_stage_done_rec[0] || ext->s3_stage_done_rec[1] ||
        ext->s3_mtp_done_rec[0] || ext->s3_mtp_done_rec[1] ||
        ext->pieced_tail_rec[0] || ext->pieced_tail_rec[1] ||
        ext->unpack_done_rec[0] || ext->unpack_done_rec[1] ||
        ext->pack_done_rec[0] || ext->pack_done_rec[1];
    for (int b = 0; b < 2; ++b) {
        if (ext->s3_stage_done_rec[b] && ext->s3_stage_done_ev[b] != nullptr) {
            if (cudaEventSynchronize(ext->s3_stage_done_ev[b]) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: Stage-3 s3_stage_done_ev drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        if (ext->s3_mtp_done_rec[b] && ext->s3_mtp_done_ev[b] != nullptr) {
            if (cudaEventSynchronize(ext->s3_mtp_done_ev[b]) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: Stage-3 s3_mtp_done_ev drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        if (ext->pieced_tail_rec[b] && ext->pieced_tail_ev[b] != nullptr) {
            if (cudaEventSynchronize(ext->pieced_tail_ev[b]) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: pieced P2P pieced_tail_ev drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        if (ext->pack_done_rec[b] && ext->pack_done[b] != nullptr) {
            if (cudaEventSynchronize(ext->pack_done[b]) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: handoff pack_done drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        if (ext->unpack_done_rec[b] && ext->unpack_done[b] != nullptr) {
            if (cudaEventSynchronize(ext->unpack_done[b]) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: handoff unpack_done drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        ext->zc_compute_done_rec[0] = ext->zc_compute_done_rec[1] = false;
        ext->zc_p2p_done_rec[0] = ext->zc_p2p_done_rec[1] = false;
        ext->zc_stage_done_rec[0] = ext->zc_stage_done_rec[1] = false;
        ext->s3_stage_done_rec[0] = ext->s3_stage_done_rec[1] = false;
        ext->s3_mtp_done_rec[0] = ext->s3_mtp_done_rec[1] = false;
        ext->pieced_tail_rec[0] = ext->pieced_tail_rec[1] = false;
        ext->unpack_done_rec[0] = ext->unpack_done_rec[1] = false;
        ext->h2d_prefetched[0] = ext->h2d_prefetched[1] = false;
        ext->h2d_done_rec[0] = ext->h2d_done_rec[1] = false;
    }
    ext->pack_done_rec[0] = ext->pack_done_rec[1] = false;
    ext->zc_h2d_active_slot = -1;
    ext->s3_r_active_slot = -1;
    ext->s3_r_dbl_active = false;
    ext->fused_exit_packed = false;
    ext->pieced_active_slot = -1;
    ext->last_finished_send_mode = 0;
    ext->cur_hand_slot = -1;
    if (ext->p2p_in_flight[0] || ext->p2p_in_flight[1] || ext->packed_ce_used) {
        (void) global_pf_p2p_pieced_dma_ce_router().sync_device(ext->device);
        ext->packed_ce_used = false;
        if (ext->p2p_stream != nullptr) {
            if (cudaStreamSynchronize(ext->p2p_stream) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: BAR1-P2P side-stream drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (ext->p2p_in_flight[b] && ext->p2p_ev[b] != nullptr) {
                if (cudaEventSynchronize(ext->p2p_ev[b]) != cudaSuccess) {
                    if (err.empty()) {
                        err = std::string("prefill_agx: P2P event drain failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                    }
                    ok = false;
                }
            }
            ext->p2p_in_flight[b] = false;
        }
        ext->last_p2p_slot = -1;
    }
    if (ext->d_p2p_push_cta_ctr != nullptr || ext->d_p2p_unpack_cta_ctr != nullptr) {
        if (stream != nullptr) {
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: BAR1-P2P compute-stream drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        if (ext->d_p2p_push_cta_ctr != nullptr) {
            if (cudaMemset(ext->d_p2p_push_cta_ctr, 0, sizeof(uint32_t)) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: BAR1-P2P push CTA counter reset failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                } else {
                    (void) cudaGetLastError();
                }
                ok = false;
            }
        }
        if (ext->d_p2p_unpack_cta_ctr != nullptr) {
            if (cudaMemset(ext->d_p2p_unpack_cta_ctr, 0, sizeof(uint32_t)) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: BAR1-P2P unpack CTA counter reset failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                } else {
                    (void) cudaGetLastError();
                }
                ok = false;
            }
        }
    }
    if (ext->h_p2p_ctrl != nullptr && ext->h_p2p_ctrl->fault_flag != 0u) {
        if (err.empty()) {
            err = "prefill_agx: BAR1-P2P semaphore watchdog fault detected";
        }
        ext->h_p2p_ctrl->fault_flag = 0u;
        ok = false;
    }
    if (ext->sm86_pf_wc_chan && ext->sm86_pf_wc_chan->initialized()) {
        if (stream != nullptr && cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            if (err.empty()) {
                err = std::string("prefill_agx: STRATA_SM86_PF_HANDOFF_WC stream drain failed: ") +
                      cudaGetErrorString(cudaGetLastError());
            }
            ok = false;
        }
        if (ext->sm86_pf_wc_chan->fault_flag() != 0u) {
            if (err.empty()) {
                err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC watchdog fault detected on drain";
            }
            ok = false;
            // Tear down faulted channel after syncing peer so subsequent prefills recover cleanly.
            ext->sm86_pf_wc_chan->signal_abort();
            if (ext->next_stage != nullptr) {
                const strata::core::OnDevice on_next(ext->next_stage->device);
                (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
                ext->next_stage->sm86_pf_wc_in_active = false;
                ext->next_stage->sm86_pf_wc_in_chan = nullptr;
            }
            ext->sm86_pf_wc_chan->destroy();
            ext->sm86_pf_wc_chan.reset();
        }
    }
    if (ext->sm86_pf_wc_in_chan != nullptr) {
        if (stream != nullptr && cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            if (err.empty()) {
                err = std::string("prefill_agx: STRATA_SM86_PF_HANDOFF_WC incoming stream drain failed: ") +
                      cudaGetErrorString(cudaGetLastError());
            }
            ok = false;
        }
        if (ext->sm86_pf_wc_in_chan->initialized() && ext->sm86_pf_wc_in_chan->fault_flag() != 0u) {
            if (err.empty()) {
                err = "prefill_agx: STRATA_SM86_PF_HANDOFF_WC incoming watchdog fault detected on drain";
            }
            ok = false;
            if (ext->prev_stage != nullptr && ext->prev_stage->sm86_pf_wc_chan.get() == ext->sm86_pf_wc_in_chan) {
                ext->prev_stage->sm86_pf_wc_chan->signal_abort();
                {
                    const strata::core::OnDevice on_prev(ext->prev_stage->device);
                    (void) cudaDeviceSynchronize();
                    (void) cudaGetLastError();
                }
                ext->prev_stage->sm86_pf_wc_chan->destroy();
                ext->prev_stage->sm86_pf_wc_chan.reset();
            }
        }
        ext->sm86_pf_wc_in_chan = nullptr;
    }
    ext->p2p_chan.mark_idle_after_sync();
    ext->pending_src_R = nullptr;
    if (ext->d2h_stream != nullptr && (ext->d2h_in_flight[0] || ext->d2h_in_flight[1])) {
        if (cudaStreamSynchronize(ext->d2h_stream) != cudaSuccess) {
            if (err.empty()) {
                err = std::string("prefill_agx: handoff D2H drain failed: ") +
                      cudaGetErrorString(cudaGetLastError());
            }
            ok = false;
        }
        ext->d2h_in_flight[0] = false;
        ext->d2h_in_flight[1] = false;
        ext->last_d2h_buf = -1;
    }
    {
        std::lock_guard<std::mutex> lk(ext->h2d_mu);
        if (ext->h2d_stream != nullptr) {
            if (cudaStreamSynchronize(ext->h2d_stream) != cudaSuccess) {
                if (err.empty()) {
                    err = std::string("prefill_agx: handoff async H2D drain failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                }
                ok = false;
            }
        }
        ext->h2d_prefetched[0] = false;
        ext->h2d_prefetched[1] = false;
        ext->h2d_done_rec[0] = false;
        ext->h2d_done_rec[1] = false;
        ext->unpack_done_rec[0] = false;
        ext->unpack_done_rec[1] = false;
    }
    ext->zc_in_active = false;
    ext->zc_in_ready_ev = nullptr;
    ext->zc_in_total_n = 0;
    ext->zc_active_slot = -1;
    ext->zc_h2d_active_slot = -1;
    ext->s3_r_active_slot = -1;
    ext->s3_r_dbl_active = false;
    ext->fused_exit_packed = false;
    sm86_l2_reset_window_agx(ext->device, stream);
    ext->pending_send_mode = 0;
    prefill_bf16_handoff_clear_in_agx(ext);

    // 2. Always join any in-flight async checkpoint worker and sync ckpt_d2h_stream (zero UAF on cancel/error).
    {
        std::lock_guard<std::mutex> lk(ext->ckpt_mu);
        if (!ext->join_ckpt_locked(err)) ok = false;
        ext->ckpt_in_flight_done = -1;
        ext->ckpt_pending_next_due = -1;
    }
    if (ext->ckpt_d2h_stream != nullptr) {
        const cudaError_t de = cudaStreamSynchronize(ext->ckpt_d2h_stream);
        if (de != cudaSuccess) {
            if (err.empty()) {
                char buf[192];
                std::snprintf(buf, sizeof(buf),
                              "prefill_agx: ckpt_d2h_stream drain failed: dev=%d err=%d (%s)",
                              ext->device, static_cast<int>(de), cudaGetErrorString(de));
                err = buf;
            }
            ok = false;
        }
    }
    ext->ckpt_snap_pending.store(false, std::memory_order_release);
    ext->ckpt_ver_ev_pending.store(false, std::memory_order_release);

    // 3. Flush final working shadow B -> real_ss A ONLY when the prompt completed cleanly (`commit_shadow`).
    //    On the final stage (first to unwind in drain_pipeline), pre-kick shadow D2D across all idle
    //    predecessor stages concurrently before any stage blocks on cudaStreamSynchronize.
    const bool do_commit = commit_shadow && ext->drain_commit_shadow;
    if (do_commit && ext->next_stage == nullptr) {
        for (PrefillExt* p = ext->prev_stage; p != nullptr; p = p->prev_stage) {
            if (p->shadow_active && p->drain_commit_shadow && !p->shadow_flush_issued &&
                p->bound_real_ss != nullptr && p->last_cs != nullptr) {
                bool ckpt_busy = false;
                {
                    std::lock_guard<std::mutex> lk(p->ckpt_mu);
                    ckpt_busy = p->ckpt_future.valid();
                }
                if (!ckpt_busy) {
                    const strata::core::OnDevice on_p(p->device);
                    if (p->copy_running_state_d2d(p->work_ss, *p->bound_real_ss, p->last_cs)) {
                        (void) cudaStreamQuery(p->last_cs);
                        p->shadow_flush_issued = true;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
    }
    bool stream_synced = false;
    if (ext->shadow_active) {
        if (do_commit) {
            strata::core::SessionState* const dst = (real_ss != nullptr) ? real_ss : ext->bound_real_ss;
            if (dst != nullptr && stream != nullptr) {
                const cudaStream_t cs = static_cast<cudaStream_t>(stream);
                const bool d2d_ok = ext->shadow_flush_issued || ext->copy_running_state_d2d(ext->work_ss, *dst, cs);
                if (!d2d_ok || cudaStreamSynchronize(cs) != cudaSuccess) {
                    if (err.empty()) {
                        err = std::string("prefill_agx: final shadow running-state flush failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                    }
                    ok = false;
                }
                stream_synced = true;
                dst->ple_prev[0] = ext->work_ss.ple_prev[0];
                dst->ple_prev[1] = ext->work_ss.ple_prev[1];
            }
        }
        ext->shadow_active = false;
        ext->shadow_flush_issued = false;
        ext->bound_real_ss = nullptr;
    }
    const bool async_tail_needs_sync =
        zc_had_async_tail || (prefill_env().pf_async_ckpt_mode >= 2 && ext->next_stage == nullptr);
    if (!stream_synced && async_tail_needs_sync && stream != nullptr) {
        const strata::core::OnDevice on_d(ext->device);
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            if (err.empty()) {
                err = std::string("prefill_agx: async compute-stream drain failed: ") +
                      cudaGetErrorString(cudaGetLastError());
            }
            ok = false;
        }
    }
    if (ok) ext->drain_commit_shadow = true;
    if (ext->prev_stage == nullptr) {
        pf_pieced_tail_telemetry().log_summary("drain");
    }
    return ok;
}

namespace {
constexpr int kW8A8MaxDevs = 16;
struct W8A8DevTelemetry {
    std::mutex mu;
    PfW8A8CacheTelemetry stats{};
    bool cap_warned = false;
    bool budget_warned = false;
    bool reserve_warned = false;
    bool alloc_warned = false;
};
W8A8DevTelemetry& w8a8_dev_tel(int dev) noexcept {
    static W8A8DevTelemetry arr[kW8A8MaxDevs];
    const int clamped = (dev >= 0 && dev < kW8A8MaxDevs) ? dev : 0;
    return arr[clamped];
}
}  // namespace

void pf_w8a8_note_cache_attempt_agx(
    bool cached,
    bool cap_active,
    bool budget_ok,
    size_t entry_bytes,
    size_t free_vram,
    int64_t reserve_bytes,
    size_t cached_entries_now,
    int64_t cached_bytes_now) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
    auto& d = w8a8_dev_tel(dev);
    std::lock_guard<std::mutex> lk(d.mu);
    const uint64_t cached_b = static_cast<uint64_t>(std::max<int64_t>(0, cached_bytes_now));
    d.stats.cached_entries = static_cast<uint64_t>(cached_entries_now);
    d.stats.cached_bytes = cached_b;
    if (cached) return;

    const double entry_mib = static_cast<double>(entry_bytes) / (1024.0 * 1024.0);
    const double free_mib = static_cast<double>(free_vram) / (1024.0 * 1024.0);
    const double reserve_mib = static_cast<double>(std::max<int64_t>(0, reserve_bytes)) / (1024.0 * 1024.0);
    const double cached_mib = static_cast<double>(cached_b) / (1024.0 * 1024.0);

    if (cap_active) {
        ++d.stats.capture_skipped;
        if (!d.cap_warned) {
            d.cap_warned = true;
            d.stats.warned = true;
            std::fprintf(stderr,
                         "strata-agx prefill gemm: WARNING: W8A8 dense weight cache partial-miss on dev=%d "
                         "(reason=stream_capturing, entry_mib=%.1f, free_mib=%.1f, reserve_mib=%.1f, "
                         "cached_entries=%zu, cached_mib=%.1f)\n",
                         dev, entry_mib, free_mib, reserve_mib, cached_entries_now, cached_mib);
        }
        return;
    }
    if (!budget_ok) {
        ++d.stats.budget_skipped;
        d.stats.budget_skipped_bytes += static_cast<uint64_t>(entry_bytes);
        if (!d.budget_warned) {
            d.budget_warned = true;
            d.stats.warned = true;
            std::fprintf(stderr,
                         "strata-agx prefill gemm: WARNING: W8A8 dense weight cache partial-miss on dev=%d "
                         "(reason=budget_cap, entry_mib=%.1f, free_mib=%.1f, reserve_mib=%.1f, "
                         "cached_entries=%zu, cached_mib=%.1f)\n",
                         dev, entry_mib, free_mib, reserve_mib, cached_entries_now, cached_mib);
        }
        return;
    }
    const size_t rsv = static_cast<size_t>(std::max<int64_t>(0, reserve_bytes));
    if (free_vram <= entry_bytes + rsv) {
        ++d.stats.reserve_skipped;
        d.stats.reserve_skipped_bytes += static_cast<uint64_t>(entry_bytes);
        if (!d.reserve_warned) {
            d.reserve_warned = true;
            d.stats.warned = true;
            std::fprintf(stderr,
                         "strata-agx prefill gemm: WARNING: W8A8 dense weight cache partial-miss on dev=%d "
                         "(reason=reserve_floor, entry_mib=%.1f, free_mib=%.1f, reserve_mib=%.1f, "
                         "cached_entries=%zu, cached_mib=%.1f — uncached dequant+quant fallback adds ~34-42 ms/chunk)\n",
                         dev, entry_mib, free_mib, reserve_mib, cached_entries_now, cached_mib);
        }
        return;
    }
    ++d.stats.alloc_failed;
    if (!d.alloc_warned) {
        d.alloc_warned = true;
        d.stats.warned = true;
        std::fprintf(stderr,
                     "strata-agx prefill gemm: WARNING: W8A8 dense weight cache partial-miss on dev=%d "
                     "(reason=alloc_fail, entry_mib=%.1f, free_mib=%.1f, reserve_mib=%.1f, "
                     "cached_entries=%zu, cached_mib=%.1f)\n",
                     dev, entry_mib, free_mib, reserve_mib, cached_entries_now, cached_mib);
    }
}

PfW8A8CacheTelemetry pf_w8a8_get_cache_telemetry_agx(int dev) noexcept {
    auto& d = w8a8_dev_tel(dev);
    std::lock_guard<std::mutex> lk(d.mu);
    return d.stats;
}

bool pf_w8a8_reserve_warned_agx(int dev) noexcept {
    auto& d = w8a8_dev_tel(dev);
    std::lock_guard<std::mutex> lk(d.mu);
    return d.reserve_warned;
}

void pf_w8a8_reset_cache_telemetry_agx(int dev) noexcept {
    if (dev < 0) {
        for (int i = 0; i < kW8A8MaxDevs; ++i) {
            auto& d = w8a8_dev_tel(i);
            std::lock_guard<std::mutex> lk(d.mu);
            d.stats = PfW8A8CacheTelemetry{};
            d.cap_warned = false;
            d.budget_warned = false;
            d.reserve_warned = false;
            d.alloc_warned = false;
        }
        return;
    }
    auto& d = w8a8_dev_tel(dev);
    std::lock_guard<std::mutex> lk(d.mu);
    d.stats = PfW8A8CacheTelemetry{};
    d.cap_warned = false;
    d.budget_warned = false;
    d.reserve_warned = false;
    d.alloc_warned = false;
}

bool prefill_try_moe_i8_2cta_agx(const ExtPtr<PrefillExt>& ext, int gate_up_type, int down_type,
                                 const void* x_bf16, const void* gate_up_blobs, const void* down_blobs,
                                 const int32_t* expert_ids, const int32_t* row_offsets,
                                 const int32_t* token_idx, const float* weights,
                                 void* out_fp32, void* scratch, size_t scratch_bytes,
                                 int n_tokens, int n_experts, int top_k,
                                 int n_embd, int n_ff, int cc, void* stream) noexcept {
    (void) ext;
    if (!env().pf_i8_2cta) return false;
    if (!cuda::moe_prefill_i8_pair_supported(gate_up_type, down_type, cc)) return false;

    cuda::MoePrefillI8Args args{};
    args.x_bf16 = x_bf16;
    args.gate_up_blobs = gate_up_blobs;
    args.down_blobs = down_blobs;
    args.expert_ids = expert_ids;
    args.row_offsets = row_offsets;
    args.token_idx = token_idx;
    args.weights = weights;
    args.out_fp32 = out_fp32;
    args.scratch = scratch;
    args.scratch_bytes = scratch_bytes;
    args.n_tokens = n_tokens;
    args.n_experts = n_experts;
    args.top_k = top_k;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gate_up_type = gate_up_type;
    args.down_type = down_type;
    args.cc = cc;
    args.stream = stream;
    return cuda::try_moe_prefill_i8_2cta(args);
}

void prefill_lora_delta_agx(int device, const float* d_x_fp32, float* d_y_fp32,
                            int64_t layer, strata::kernels::LoopTarget tgt,
                            int n_tokens, void* stream) noexcept {
    (void) LoraRuntime::instance().apply_delta_if_needed(device, d_x_fp32, d_y_fp32, layer, tgt, n_tokens, stream);
}

bool prefill_ensure_disjoint_draft_scratch_agx(ExtPtr<PrefillExt>& ext, size_t bytes,
                                               void** out_ptr, std::string& err) {
    if (out_ptr) *out_ptr = nullptr;
    if (!env().disjoint_draft_scratch || !ext || bytes == 0) return false;
    if (ext->draft_scratch_bytes < bytes) {
        const strata::core::OnDevice on(ext->device);
        if (ext->d_draft_scratch != nullptr) {
            (void) cudaFree(ext->d_draft_scratch);
            ext->d_draft_scratch = nullptr;
            ext->draft_scratch_bytes = 0;
        }
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("prefill_agx: disjoint draft scratch cudaMalloc failed: ") + cudaGetErrorString(e);
            return false;
        }
        ext->d_draft_scratch = p;
        ext->draft_scratch_bytes = bytes;
    }
    if (out_ptr) *out_ptr = ext->d_draft_scratch;
    return true;
}

bool prefill_try_fuse_gr_mix_q8_agx(const float* R, const float* rs, const float* w_norm,
                                    const float* gated, float* mixed, uint16_t* mixed_bf,
                                    uint16_t* mixed_h, void* xa_q8, int64_t T,
                                    void* stream) noexcept {
    if (!prefill_env().pf_fuse_rms_q8 || xa_q8 == nullptr || gated == nullptr || T <= 0) return false;
    // Defend against any arena overlap between gated[T, HC*N] and xa_q8[T, (N/64)*80].
    const auto g_beg = reinterpret_cast<uintptr_t>(gated);
    const auto g_end = g_beg + static_cast<size_t>(T) * static_cast<size_t>(strata::core::kCompiledGeometry.hc) *
                                   static_cast<size_t>(strata::core::kCompiledGeometry.n_embd) * sizeof(float);
    const auto x_beg = reinterpret_cast<uintptr_t>(xa_q8);
    const auto x_end = x_beg + static_cast<size_t>(T) *
                                   (static_cast<size_t>(strata::core::kCompiledGeometry.n_embd) / 64u) * 80u;
    if (x_beg < g_end && g_beg < x_end) return false;
    if (!cuda::try_gr_mix_r_to_q8_nat80_agx(R, rs, w_norm, gated, mixed, mixed_bf, mixed_h,
                                            static_cast<uint8_t*>(xa_q8), T, stream)) {
        return false;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx prefill: producer-fused HC-Mix -> Q8_1 active (STRATA_PF_FUSE_RMS_Q8=1)\n");
    }
    return true;
}

bool prefill_try_qsa_gated_attn_agx(const float* q,
                                    const strata::kernels::QsaAttnPools& pools,
                                    const int32_t* ids,
                                    const int32_t* steps,
                                    int64_t cap,
                                    const strata::kernels::QsaShapes& s,
                                    const float* qf,
                                    uint16_t* o16,
                                    int64_t ld16,
                                    int64_t n_q,
                                    bool rot_out,
                                    void* stream) noexcept {
    const int q4_v3_mode = prefill_env().pf_qsa_q4_v3;
    if (q4_v3_mode >= 3 &&
        cuda::try_qsa_prompt_attn_q4_v4_agx(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q,
                                            rot_out, q4_v3_mode, stream)) {
        static std::atomic<bool> logged_v4{false};
        if (!logged_v4.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-agx prefill: QSA Q4_0 V4 2-warp coop 144B + %s gate active "
                         "(STRATA_PF_QSA_Q4_V3=%d, %s)\n",
                         rot_out ? "FWHT-256" : "direct", q4_v3_mode,
                         q4_v3_mode == 3 ? "0-ULP Ozaki" : "asymmetric Ozaki");
        }
        return true;
    }
    if (q4_v3_mode > 0 &&
        cuda::try_qsa_prompt_attn_q4_v3_agx(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q,
                                            rot_out, q4_v3_mode, stream)) {
        static std::atomic<bool> logged_v3{false};
        if (!logged_v3.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-agx prefill: QSA Q4_0 V3 warp-per-query attention + %s gate active "
                         "(STRATA_PF_QSA_Q4_V3=%d, 9x16B cp.async.ca)\n",
                         rot_out ? "FWHT-256" : "direct", q4_v3_mode);
        }
        return true;
    }
    if (!prefill_env().pf_qsa_gate_epilogue) return false;
    if (!cuda::try_qsa_prompt_attn_gated_agx(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q,
                                             rot_out, stream)) {
        return false;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx prefill: QSA attention-gate + %s epilogue fusion active "
                     "(STRATA_PF_QSA_GATE_EPILOGUE=1, shared-KV 3-4 CTAs/SM)\n",
                     rot_out ? "FWHT-256" : "direct");
    }
    return true;
}

bool prefill_mhc_next_half_ok_agx(const strata::core::WeightTable& wt,
                                  int64_t nl,
                                  int next_half,
                                  int64_t D,
                                  int64_t HC,
                                  int64_t LR) noexcept {
    const strata::core::LayerView vn(wt, nl);
    const strata::core::WeightRef* wd = vn.get(next_half == 0 ? "hc_attn_down.weight" : "hc_ffn_down.weight");
    const strata::core::WeightRef* wu = vn.get(next_half == 0 ? "hc_attn_up.weight" : "hc_ffn_up.weight");
    const strata::core::WeightRef* wi = vn.get(next_half == 0 ? "hc_attn_inject.weight" : "hc_ffn_inject.weight");
    if (!wd || !wi) return false;
    const bool wd_has_bf16 = (wd->data != nullptr) ||
                             (wd->hc_q8 != nullptr && wu != nullptr && wu->data == nullptr && wu->hc_q8 != nullptr);
    if (wd->kind != strata::core::WeightKind::Bf16InF32 || !wd_has_bf16 || wd->q8_scale != nullptr ||
        wd->ne0 != D || wd->ne1 != LR) {
        return false;
    }
    if (wi->kind != strata::core::WeightKind::Bf16InF32 || !wi->data || wi->q8_scale != nullptr ||
        wi->ne0 != D || wi->ne1 != HC) {
        return false;
    }
    return true;
}

bool prefill_try_hc_k256_write_agx(const strata::core::WeightTable& wt,
                                   int64_t nl,
                                   int next_half,
                                   float* R,
                                   const float* bo,
                                   float*& inj_cur,
                                   float*& inj_alt,
                                   bool& inj_ready,
                                   int64_t inj_ld,
                                   const float* w_norm_next,
                                   float eps,
                                   float* grs,
                                   int64_t T,
                                   int64_t N,
                                   int64_t HC,
                                   int64_t LR,
                                   bool allow_fuse_inj,
                                   void* stream) noexcept {
    const auto& penv = prefill_env();
    if (!penv.pf_hc_k256_prequant || T < 64 || N != 2048 || HC != 4 || LR != 256) return false;
    const int64_t D = N * HC;
    if (!prefill_mhc_next_half_ok_agx(wt, nl, next_half, D, HC, LR)) return false;

    const strata::core::LayerView vn(wt, nl);
    const auto* wd = vn.get(next_half == 0 ? "hc_attn_down.weight" : "hc_ffn_down.weight");
    const auto* wu = vn.get(next_half == 0 ? "hc_attn_up.weight" : "hc_ffn_up.weight");
    const auto* wi = vn.get(next_half == 0 ? "hc_attn_inject.weight" : "hc_ffn_inject.weight");
    if (!wd || !wu || !wi) return false;
    const void* wd_key = wd->data ? wd->data : wd->hc_q8;
    const void* wu_key = wu->data ? wu->data : wu->hc_q8;
    if (!cuda::pf_hc_k256_has_pair_agx(wd_key, wu_key)) return false;

    const bool do_fuse_inj = allow_fuse_inj && penv.pf_hc_k256_fuse_inj &&
                             (inj_alt != nullptr) && (wi->data != nullptr);
    if (!cuda::try_pf_hc_k256_write_norm_i8_agx(
            R, bo, inj_cur, inj_ld, w_norm_next,
            do_fuse_inj ? static_cast<const uint16_t*>(wi->data) : nullptr,
            do_fuse_inj ? inj_alt : nullptr, eps, grs, T, N, HC, stream)) {
        return false;
    }
    if (do_fuse_inj) {
        std::swap(inj_cur, inj_alt);
        inj_ready = true;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata-agx prefill: fused hc_write -> FP32 R + K_GRP=256 xn_i8 active "
                     "(STRATA_PF_HC_K256_PREQUANT=1, fuse_inj=%d)\n",
                     do_fuse_inj ? 1 : 0);
    }
    return true;
}

bool prefill_try_hc_k256_combine_write_agx(const strata::core::WeightTable& wt,
                                           int64_t nl,
                                           int next_half,
                                           float* R,
                                           const void* dm,
                                           bool dm_is_f16,
                                           const int32_t* slot_dev,
                                           const float* w,
                                           const float* shared,
                                           const float* sg,
                                           float*& inj_cur,
                                           float*& inj_alt,
                                           bool& inj_ready,
                                           int64_t inj_ld,
                                           const float* w_norm_next,
                                           float eps,
                                           float* grs,
                                           int64_t T,
                                           int64_t N,
                                           int64_t HC,
                                           int64_t LR,
                                           int64_t K,
                                           bool allow_fuse_inj,
                                           void* stream) noexcept {
    const auto& penv = prefill_env();
    if (!penv.pf_hc_k256_prequant || T < 64 || N != 2048 || HC != 4 || LR != 256) return false;
    const int64_t D = N * HC;
    if (!prefill_mhc_next_half_ok_agx(wt, nl, next_half, D, HC, LR)) return false;

    const strata::core::LayerView vn(wt, nl);
    const auto* wd = vn.get(next_half == 0 ? "hc_attn_down.weight" : "hc_ffn_down.weight");
    const auto* wu = vn.get(next_half == 0 ? "hc_attn_up.weight" : "hc_ffn_up.weight");
    const auto* wi = vn.get(next_half == 0 ? "hc_attn_inject.weight" : "hc_ffn_inject.weight");
    if (!wd || !wu || !wi) return false;
    const void* wd_key = wd->data ? wd->data : wd->hc_q8;
    const void* wu_key = wu->data ? wu->data : wu->hc_q8;
    if (!cuda::pf_hc_k256_has_pair_agx(wd_key, wu_key)) return false;

    const bool do_fuse_inj = allow_fuse_inj && penv.pf_hc_k256_fuse_inj &&
                             (inj_alt != nullptr) && (wi->data != nullptr);
    if (!cuda::try_pf_hc_k256_combine_write_norm_i8_agx(
            R, dm, dm_is_f16, slot_dev, w, shared, sg, inj_cur, inj_ld, w_norm_next,
            do_fuse_inj ? static_cast<const uint16_t*>(wi->data) : nullptr,
            do_fuse_inj ? inj_alt : nullptr, eps, grs, T, N, HC, K, stream)) {
        return false;
    }
    if (do_fuse_inj) {
        std::swap(inj_cur, inj_alt);
        inj_ready = true;
    }
    return true;
}

bool prefill_try_hc_upmix_q8_agx(const uint16_t* lo16,
                                 const uint16_t* wu_bf16,
                                 const float* R,
                                 const float* grs,
                                 const float* w_norm,
                                 float* mixed_f32,
                                 uint16_t* mixed_bf,
                                 uint16_t* mixed_h,
                                 void* xq_q8_1,
                                 int64_t T,
                                 int64_t N,
                                 int64_t HC,
                                 int64_t LR,
                                 bool can_skip_f32,
                                 void* stream) noexcept {
    if (!prefill_env().pf_hc_upmix_q8 || lo16 == nullptr || xq_q8_1 == nullptr || T <= 0 || N <= 0 || LR <= 0) {
        return false;
    }
    const auto l_beg = reinterpret_cast<uintptr_t>(lo16);
    const auto l_end = l_beg + static_cast<size_t>(T) * static_cast<size_t>(LR) * sizeof(uint16_t);
    const auto x_beg = reinterpret_cast<uintptr_t>(xq_q8_1);
    const auto x_end = x_beg + static_cast<size_t>(T) * (static_cast<size_t>(N) / 64u) * 80u;
    if (x_beg < l_end && l_beg < x_end) return false;
    const bool drop_f32 = can_skip_f32 && !LoraRuntime::instance().needs_runtime_delta();
    return cuda::try_pf_hc_upmix_q8_agx(lo16, wu_bf16, R, grs, w_norm,
                                        drop_f32 ? nullptr : mixed_f32, mixed_bf, mixed_h,
                                        static_cast<uint8_t*>(xq_q8_1), T, N, HC, LR, stream);
}

bool prefill_try_qsa_zs_fused_select_agx(const float* pooled,
                                         const float* dead,
                                         const float* q_idx,
                                         const int32_t* steps,
                                         int64_t nq,
                                         int64_t max_blocks,
                                         int64_t cap,
                                         const strata::kernels::QsaShapes& s,
                                         int32_t* ids,
                                         void* scratch,
                                         size_t scratch_bytes,
                                         int64_t active_blocks,
                                         void* stream) noexcept {
    return cuda::try_qsa_zs_pf_fused_select_agx(pooled, dead, q_idx, steps, nq, max_blocks, cap, s,
                                                ids, scratch, scratch_bytes, active_blocks, stream);
}

int64_t prefill_dynamic_chunk_t_agx(const ExtPtr<PrefillExt>& ext,
                                    int64_t pos0,
                                    int64_t c0,
                                    int64_t n,
                                    int64_t base_chunk,
                                    int n_stages,
                                    bool is_downstream,
                                    int64_t min_floor) noexcept {
    (void) ext;
    const int64_t rem = n - c0;
    if (rem <= 0) return 0;
    const int64_t fallback = std::min(base_chunk, rem);
    if (!prefill_env().pp4_dynamic_shrink || is_downstream || n_stages < 2 || base_chunk <= 512) {
        return fallback;
    }

    // SGLang CPP-style smooth context-length chunk shrinking:
    //   T_dyn(pos) = align64(base_chunk / (1 + 0.5 * (pos / 131072)))
    // Equalizes late-chunk QSA latency against early chunks so PP4 stages stay balanced at 131K-262K
    // while keeping short prompts (<= 16K) at full base_chunk and respecting min_floor >= 512.
    const int64_t eff_pos = std::max<int64_t>(0, pos0 + c0);
    if (eff_pos < 16384) return fallback;

    const double scale = 1.0 + 0.5 * (static_cast<double>(eff_pos) / 131072.0);
    const int64_t floor_t = std::min(base_chunk, std::max<int64_t>(512, ((min_floor + 63) / 64) * 64));
    const int64_t raw_t = static_cast<int64_t>(static_cast<double>(base_chunk) / scale);
    int64_t aligned = std::clamp(((raw_t + 32) / 64) * 64, floor_t, base_chunk);
    if (prefill_env().pf_cuda_graph > 0) {
        aligned = std::max(floor_t, prefill_graph_snap_chunk_t(aligned));
    }
    const int64_t resolved = std::min(aligned, rem);

    if (resolved < fallback) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-agx prefill: PP4 dynamic context-length chunk shrinking active "
                         "(STRATA_PP4_DYNAMIC_SHRINK=1, stages=%d, pos=%lld: chunk %lld -> %lld, floor=%lld)\n",
                         n_stages, static_cast<long long>(eff_pos), static_cast<long long>(base_chunk),
                         static_cast<long long>(resolved), static_cast<long long>(floor_t));
        }
    }
    return resolved;
}

void prefill_graph_begin_chunk_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t chunk_T,
    int64_t pos0,
    const void* r_ptr,
    const strata::core::SessionState& ss,
    const strata::kernels::QsaShapes& s,
    bool has_handoff,
    bool chunk_features_ok,
    void* stream) noexcept {
    if (!ext) return;
    if (prefill_env().pf_cuda_graph <= 0) {
        if (ext->graph_state != nullptr) {
            prefill_graph_stage_invalidate_agx(ext->graph_state, stream);
        }
        return;
    }
    if (ext->graph_state == nullptr) {
        ext->graph_state = prefill_graph_stage_create_agx(ext->device);
        if (ext->graph_state == nullptr) return;
    }

    int32_t kv_mode = 0;
    const void* kv_pt = nullptr;
    if (ss.qsa_states != nullptr && ss.qsa_alloc > 0) {
        const auto& q0 = ss.qsa_states[ss.qsa_primary()];
        kv_pt = q0.page_table;
        if (q0.kv_mode == 1) kv_mode = static_cast<int32_t>(PrefillKvMode::kStaged);
        else if (q0.idx_pooled_shared || ss.shared_kv != nullptr) kv_mode = static_cast<int32_t>(PrefillKvMode::kSharedPaged);
        else kv_mode = static_cast<int32_t>(PrefillKvMode::kResident);
    }

    const auto& lora = LoraRuntime::instance();
    const bool lora_loaded = lora.loaded();
    const bool lora_needs_delta = lora_loaded && lora.needs_runtime_delta();
    const uint64_t w_ep = w8i8_kgrp_weight_epoch().load(std::memory_order_acquire);
    const uint64_t lora_ep = lora_loaded ? (w_ep ^ lora.kv_cache_key_mix()) : 0ull;

    prefill_graph_stage_begin_chunk_agx(
        ext->graph_state,
        ext->stage_idx,
        chunk_T,
        pos0,
        r_ptr,
        ss.gdn_state,
        kv_pt,
        kv_mode,
        has_handoff,
        lora_loaded,
        lora_ep,
        lora_needs_delta,
        /*lora_swap_active=*/false,
        static_cast<int32_t>(s.idx_block),
        static_cast<int32_t>(s.idx_top_k),
        chunk_features_ok && !ext->green_run_active,
        stream);
}

bool prefill_graph_exec_segment_agx(
    ExtPtr<PrefillExt>& ext,
    uint32_t segment_id,
    bool segment_eligible,
    bool is_dynamic_moe,
    void* stream,
    const std::function<bool()>& body,
    uint32_t* segment_flags_inout,
    bool* was_replayed_out,
    std::string& err) noexcept {
    if (was_replayed_out != nullptr) *was_replayed_out = false;
    if (!ext || ext->graph_state == nullptr || !prefill_graph_stage_chunk_active_agx(ext->graph_state)) {
        return body();
    }
    uint32_t flags = (segment_flags_inout != nullptr) ? *segment_flags_inout : 0u;
    bool replayed = false;
    const bool ok = prefill_graph_stage_exec_segment_agx(
        ext->graph_state, segment_id, segment_eligible, is_dynamic_moe, stream, body, flags, replayed, err);
    if (segment_flags_inout != nullptr) *segment_flags_inout = flags;
    if (was_replayed_out != nullptr) *was_replayed_out = replayed;
    return ok;
}

void prefill_graph_invalidate_agx(ExtPtr<PrefillExt>& ext, void* stream) noexcept {
    if (!ext || ext->graph_state == nullptr) return;
    prefill_graph_stage_invalidate_agx(ext->graph_state, stream);
}

void prefill_graph_invalidate_session_agx(ExtPtr<PrefillExt>& ext, void* stream) noexcept {
    if (!ext || ext->graph_state == nullptr) return;
    prefill_graph_stage_invalidate_session_agx(ext->graph_state, stream);
}

bool is_stream_capturing_agx(void* stream) noexcept {
    return prefill_graph_is_stream_capturing_agx(stream);
}

namespace cuda {

void pf_hc_k256_prequant_init_stage_agx(int device, int64_t lb, int64_t le,
                                        const strata::core::WeightTable& wt) noexcept {
    const auto& penv = prefill_env();
    if (!penv.pf_hc_k256_prequant && !penv.pf_kgrp128_out_sm89) return;
    if (device < 0 || lb < 0 || le <= lb) return;

    const strata::core::OnDevice on(device);
    int cc_maj = 0, cc_min = 0;
    const bool sm89_ok =
        (cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess) &&
        (cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess) &&
        ((cc_maj * 10 + cc_min) >= 89);
    if (!sm89_ok) (void) cudaGetLastError();
    if (!penv.pf_hc_k256_prequant && !(penv.pf_kgrp128_out_sm89 && sm89_ok)) return;

    cudaStream_t boot_s = nullptr;
    if (cudaStreamCreateWithFlags(&boot_s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        boot_s = nullptr;
    }

    constexpr int64_t kN = 2048;
    constexpr int64_t kHC = 4;
    constexpr int64_t kD = kN * kHC;  // 8192
    constexpr int64_t kLR = 256;
    size_t hc_ok = 0, k128_ok = 0;

    for (int64_t l = lb; l < le; ++l) {
        const strata::core::LayerView v(wt, l);
        if (penv.pf_hc_k256_prequant) {
            static constexpr const char* kPre[2] = {"hc_attn_", "hc_ffn_"};
            for (int h = 0; h < 2; ++h) {
                const std::string sd = std::string(kPre[h]) + "down.weight";
                const std::string su = std::string(kPre[h]) + "up.weight";
                const auto* wd = v.get(sd.c_str());
                const auto* wu = v.get(su.c_str());
                if (!wd || !wu) continue;
                if (wd->kind != strata::core::WeightKind::Bf16InF32 ||
                    wu->kind != strata::core::WeightKind::Bf16InF32 ||
                    wd->q8_scale != nullptr || wu->q8_scale != nullptr ||
                    wd->ne0 != kD || wd->ne1 != kLR || wu->ne0 != kLR || wu->ne1 != kD) {
                    continue;
                }
                const void* wd_key = wd->data ? wd->data : wd->hc_q8;
                const void* wu_key = wu->data ? wu->data : wu->hc_q8;
                if (!wd_key || !wu_key) continue;
                const uint16_t* wd_bf = static_cast<const uint16_t*>(wd->data);
                const uint16_t* wu_bf = static_cast<const uint16_t*>(wu->data);
                if (!wd_bf && wd->hc_q8) {
                    wd_bf = strata::core::NativeDense::hc_bf16_view(*wd, boot_s, 0, 0);
                }
                if (!wu_bf && wu->hc_q8) {
                    wu_bf = strata::core::NativeDense::hc_bf16_view(*wu, boot_s, 1, 0);
                }
                if (wd_bf && wu_bf &&
                    pf_hc_k256_register_hc_pair_bf16_agx(wd_key, wd_bf, wu_key, wu_bf, kD, kLR, kHC, boot_s)) {
                    ++hc_ok;
                }
                if (boot_s) (void) cudaStreamSynchronize(boot_s);
            }
        }
        if (penv.pf_kgrp128_out_sm89 && sm89_ok) {
            static constexpr const char* kOut[2] = {"ssm_out.weight", "attn_output.weight"};
            for (int oi = 0; oi < 2; ++oi) {
                const auto* wo = v.get(kOut[oi]);
                if (!wo || !wo->native_data || wo->ne0 != 4096 || wo->ne1 != 2048) continue;
                if (pf_hc_k256_register_k128_out_agx(device, wo->native_data, wo->native_type,
                                                     wo->ne1, wo->ne0, boot_s)) {
                    ++k128_ok;
                }
            }
        }
    }

    if (boot_s) {
        (void) cudaStreamSynchronize(boot_s);
        (void) cudaStreamDestroy(boot_s);
    }
    const auto st = pf_hc_k256_prequant_stats_agx(device);
    std::fprintf(stderr,
                 "[strata-agx] s28 boot prequant CUDA%d [%lld,%lld): hc_k256=%zu k128_out=%zu vram=%.1f MiB\n",
                 device, static_cast<long long>(lb), static_cast<long long>(le),
                 hc_ok, k128_ok, static_cast<double>(st.total_vram_bytes) / (1024.0 * 1024.0));
}

bool prefill_gdn_qkvz_bf16_eligible_agx(int64_t T, int64_t C, int64_t ZV, int64_t N,
                                        bool f16_io, bool kva_state_only, bool loop_on,
                                        int64_t ld_y, const void* wqkv_nat, const void* wg_nat) noexcept {
    if (!prefill_env().pf_gdn_qkvz_bf16) return false;
    if (f16_io || kva_state_only || loop_on || ld_y != 0) return false;
    if (T < 256 || !wqkv_nat || !wg_nat || (C & 7) != 0 || (ZV & 7) != 0 || (N & 63) != 0) return false;
    // eligibility-review Guard #1: runtime LoRA delta adds FP32 into m.qkv/m.z -> fail closed when active.
    if (LoraRuntime::instance().loaded() && LoraRuntime::instance().needs_runtime_delta()) return false;
    // eligibility-review Guard #2: require CUDA fused GDN TC path (`STRATA_GDN_FUSE_QK=1`, TC on, no serial/probe).
    const char* fq = std::getenv("STRATA_GDN_FUSE_QK");
    if (fq == nullptr || std::atoi(fq) == 0) return false;
    const char* tc = std::getenv("STRATA_GDN_TC");
    if (tc != nullptr && std::atoi(tc) == 0) return false;
    if (std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr || std::getenv("STRATA_GDN_REC_HEADS") != nullptr) {
        return false;
    }
    if (strata::prefill::gdn_probe_get() != nullptr) return false;
    return true;
}

bool prefill_gdn_qkvz_cat2_eligible_agx(int64_t T, int64_t C, int64_t ZV, int64_t N,
                                        bool f16_io, bool kva_state_only, bool loop_on,
                                        const void* wqkv_nat, const void* wg_nat) noexcept {
    if (!prefill_env().pf_gdn_qkvz_cat2) return false;
    if (f16_io) { pf_gdn_qkvz_cat2_note_bypass_agx("f16_io"); return false; }
    if (kva_state_only) { pf_gdn_qkvz_cat2_note_bypass_agx("kva_state_only"); return false; }
    if (loop_on) { pf_gdn_qkvz_cat2_note_bypass_agx("loop_on"); return false; }
    if (T < 128) { pf_gdn_qkvz_cat2_note_bypass_agx("T_lt_128"); return false; }
    if (C <= 0 || ZV <= 0 || N <= 0) { pf_gdn_qkvz_cat2_note_bypass_agx("nonpositive_dims"); return false; }
    if (!wqkv_nat || !wg_nat) { pf_gdn_qkvz_cat2_note_bypass_agx("null_native_weights"); return false; }
    if ((C & 63) != 0 || (ZV & 7) != 0 || (N & 63) != 0) {
        pf_gdn_qkvz_cat2_note_bypass_agx("unaligned_dims");
        return false;
    }
    // Fail closed when runtime LoRA delta is active so separate prefill_lora_delta_agx hooks run cleanly.
    // Static-merged LoRA (needs_runtime_delta() == false) stays eligible and tracks w8i8_kgrp_weight_epoch().
    if (LoraRuntime::instance().loaded() && LoraRuntime::instance().needs_runtime_delta()) {
        pf_gdn_qkvz_cat2_note_bypass_agx("lora_runtime_delta");
        return false;
    }
    return true;
}

bool prefill_qsa_qkv_cat3_eligible_agx(int64_t T, int64_t kv_w, int64_t q_w, int64_t N,
                                       bool f16_io, bool kva_state_only, bool skip_q,
                                       bool loop_on, bool kv_cat_done,
                                       const void* wk_nat, const void* wv_nat, const void* wq_nat) noexcept {
    const auto& penv = prefill_env();
    if (!penv.pf_qsa_qkv_cat3 && !penv.pf_qsa_qkv_cat3_kgrp32) return false;
    if (f16_io) { pf_qsa_qkv_cat3_note_bypass_agx("f16_io"); return false; }
    if (kva_state_only) { pf_qsa_qkv_cat3_note_bypass_agx("kva_state_only"); return false; }
    if (skip_q) { pf_qsa_qkv_cat3_note_bypass_agx("skip_q_l39"); return false; }
    if (loop_on) { pf_qsa_qkv_cat3_note_bypass_agx("loop_on"); return false; }
    if (kv_cat_done) { pf_qsa_qkv_cat3_note_bypass_agx("kv_cat_done"); return false; }
    if (T < 128) { pf_qsa_qkv_cat3_note_bypass_agx("T_lt_128"); return false; }
    if (kv_w <= 0 || q_w <= 0 || N <= 0) { pf_qsa_qkv_cat3_note_bypass_agx("nonpositive_dims"); return false; }
    if (!wk_nat || !wv_nat || !wq_nat) { pf_qsa_qkv_cat3_note_bypass_agx("null_native_weights"); return false; }
    if ((kv_w & 63) != 0 || (q_w & 3) != 0 || (N & 63) != 0) {
        pf_qsa_qkv_cat3_note_bypass_agx("unaligned_dims");
        return false;
    }
    if (LoraRuntime::instance().loaded() && LoraRuntime::instance().needs_runtime_delta()) {
        pf_qsa_qkv_cat3_note_bypass_agx("lora_runtime_delta");
        return false;
    }
    return true;
}

bool prefill_gdn_ab_cat2_eligible_agx(int64_t T, int64_t HV, int64_t N,
                                      bool f16_io, bool has_mixed_bf_lo, bool loop_on,
                                      const void* wa_data, const void* wb_data,
                                      bool wa_q8_scale, bool wb_q8_scale) noexcept {
    if (!prefill_env().pf_gdn_ab_cat2) return false;
    if (f16_io) { pf_gdn_ab_cat2_note_bypass_agx("f16_io"); return false; }
    if (has_mixed_bf_lo) { pf_gdn_ab_cat2_note_bypass_agx("mixed_bf_lo"); return false; }
    if (loop_on) { pf_gdn_ab_cat2_note_bypass_agx("loop_on"); return false; }
    if (T <= 0 || HV <= 0 || N <= 0) { pf_gdn_ab_cat2_note_bypass_agx("nonpositive_dims"); return false; }
    if (!wa_data || !wb_data) { pf_gdn_ab_cat2_note_bypass_agx("null_weights"); return false; }
    if (wa_q8_scale || wb_q8_scale) { pf_gdn_ab_cat2_note_bypass_agx("q8_scale_weights"); return false; }
    if ((HV & 7) != 0 || (N & 63) != 0) { pf_gdn_ab_cat2_note_bypass_agx("unaligned_dims"); return false; }
    // Fail closed when runtime LoRA delta is active; static-merged LoRA swaps live wa/wb in-place
    // and try_gemm_bf16_ab_cat2_lt_agx reads wa/wb directly (stateless, zero stale-weight risk).
    if (LoraRuntime::instance().loaded() && LoraRuntime::instance().needs_runtime_delta()) {
        pf_gdn_ab_cat2_note_bypass_agx("lora_runtime_delta");
        return false;
    }
    return true;
}

}  // namespace cuda

}  // namespace strata::agx
