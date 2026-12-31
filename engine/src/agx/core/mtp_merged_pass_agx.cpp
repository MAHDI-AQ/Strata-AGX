// src/agx/core/mtp_merged_pass_agx.cpp - Merged Single-Pass blk.40 MTP Verify Catch-Up +
// First Draft Step (`STRATA_MTP_MERGED_CATCHUP_DRAFT=1`, default=0).
//
// Core sidecar driver accessing MtpDrafter internals via `MtpMergedPassFriend`:
//   1. Multi-slot merged single-pass (`draft_slots`, WideLaunchBundle WT=16/WT=32, 2-Pool Group-Dist MTP):
//      Packs all accepted rows `[0 .. keep_i - 1]` of all active slots into ONE flat front pass
//      (`N_front = sum keep_i <= 32`), writes committed KV strictly for `[pos0_i .. pos0_i + keep_i - 1]`,
//      compacts only the `B` final-accepted rows via `mtp_compact_accepted_rows_agx`, runs `record_rest_slots`
//      for first draft `d_1`, and runs chained drafts `d_2, d_3` in ephemeral zero-pollution draft-KV scratch
//      merged via FlashDecoding LSE (`mtp_draft_kv_lse_merge_agx`) — ALL inside ONE static CUDA Graph.
//   2. Single-slot merged single-pass (`draft`, `draft_long`, `prepare_chain`, `chain_launch`, `chain_extend`):
//      Strictly trims `T_acc = a + 1` (fixing rejected-row KV pollution in `chain_launch` and fusing
//      `draft_long` up to `T_acc <= 32` into one pass), prepares `SharedKvPool` strictly for committed
//      `[p .. p + T_acc)`, and isolates chained draft steps `j >= 1` in ephemeral zero-pollution draft-KV
//      scratch with exact RoPE position and coupled Philox RNG counter (`p + a + j + 1`).
//   3. Anti-Xid RAII teardown on `device_` before `MtpDrafter` releases stream/arena.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/agx/mtp_qsa_reuse_slots.hpp"
#include "strata/agx/qsa_flashdec_worksteal.hpp"

#include "strata/core/batch_wide_groups.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/mtp_indirect_contract.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/cpu_relax.hpp"
#include "strata/spec/window_rule.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/kernels/q4s_expert.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <vector>

namespace strata::agx {

namespace {

constexpr float kMtpEps = 1e-6f;
constexpr int kGgmlQ8_0 = 8;
constexpr int kMergedStepMaxJ = kMtpMergedMaxDraftKv + 1;  // 8 (j in 1..7)
constexpr int kMergedFrontArr = kMtpMergedMaxFrontT + 1;   // 33 (T in 1..32)

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

struct MergedBump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T>
    T* take(uint64_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 255ull) & ~255ull;
        return p;
    }
};

bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (strata::core::host_alloc_guarded(
            h, bytes, cudaHostAllocMapped | (strata::core::peer_portable() ? cudaHostAllocPortable : 0)) !=
        cudaSuccess) {
        return false;
    }
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

bool catchup_all_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_CATCHUP_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

bool qfuse_hc_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QFUSE_HC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool fuse_head_gr_env() noexcept {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_MTP_FUSE_HEAD_GR")) return std::atoi(v) != 0;
        if (const char* v = std::getenv("STRATA_FUSE_HEAD_GR")) return std::atoi(v) != 0;
#ifdef STRATA_Q4_OPT
        return strata::core::q4_opt_enabled();
#else
        return false;
#endif
    }();
    return on;
}

bool head_mix_multi_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool fast_prob_sample_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_FAST_PROB_SAMPLE");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}

bool shared_branch_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool no_multi_gr_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NO_MULTI_GR");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

bool no_batch_kv_env() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NO_BATCH_KV_STEP");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

// Respect native_quantize_q8_1's `ncols <= kWindowMaxT` contract across WT=8, WT=16, and WT=32 builds.
void merged_quantize_q8_1(const float* x, uint8_t* xq, int n_in, int ncols, cudaStream_t cs) {
    if (ncols <= 0) return;
    constexpr int kMaxQ = mtp_merged_max_q8_cols(strata::kernels::kWindowMaxT);
    const size_t xq_row_bytes = mtp_merged_q8_1_bytes(n_in, 1);
    for (int c0 = 0; c0 < ncols; c0 += kMaxQ) {
        const int nc = std::min(kMaxQ, ncols - c0);
        strata::kernels::native_quantize_q8_1(
            x + static_cast<size_t>(c0) * static_cast<size_t>(n_in),
            xq + static_cast<size_t>(c0) * xq_row_bytes,
            n_in, nc, cs);
    }
}

// Respect native_mmvq's `MAX_NCOLS = min(16, kWindowMaxT)` contract across WT=8, WT=16, and WT=32 builds.
void merged_mmvq(int wt, const void* wp, const uint8_t* xq, float* y,
                 int n_in, int n_out, int ncols, cudaStream_t cs) {
    if (ncols <= 0) return;
#if (STRATA_VERIFY_MAX_T > 16)
    if (ncols > 16 && ncols <= 32 && wt == kGgmlQ8_0 &&
        strata::kernels::native_t32_dense_exact_q8_multi(
            xq, n_in, ncols, wp, y, n_out, nullptr, nullptr, 0, nullptr, nullptr, 0, cs)) {
        return;
    }
#endif
    constexpr int kMaxMmvq = mtp_merged_max_mmvq_cols(strata::kernels::kWindowMaxT);
    const size_t xq_row_bytes = mtp_merged_q8_1_bytes(n_in, 1);
    for (int c0 = 0; c0 < ncols; c0 += kMaxMmvq) {
        const int nc = std::min(kMaxMmvq, ncols - c0);
        strata::kernels::native_mmvq(
            wt, wp,
            xq + static_cast<size_t>(c0) * xq_row_bytes,
            y + static_cast<size_t>(c0) * static_cast<size_t>(n_out),
            n_in, n_out, nc, cs);
    }
}

bool finish_merged_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what,
                           std::string& err, bool* out_cap_err = nullptr) {
    if (out_cap_err) *out_cap_err = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    const cudaError_t sticky_ce = cudaGetLastError();
#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
    const bool ce_cap = cuda_is_capture_error(ce, cs) || cuda_is_capture_error(sticky_ce, cs);
#else
    const bool ce_cap = false;
    (void) sticky_ce;
#endif
    if (!ok) {
        if (graph) (void) cudaGraphDestroy(graph);
        if (out_cap_err) {
            *out_cap_err = !is_mtp_fatal_hw_or_oom_error_agx(err) &&
                           (ce_cap || is_mtp_capture_fallback_error_agx(err));
        }
        (void) cudaGetLastError();
        return false;
    }
    cudaGraphExec_t got = nullptr;
    const cudaError_t ie = (ce != cudaSuccess) ? ce : cudaGraphInstantiate(&got, graph, 0);
    if (ie != cudaSuccess) {
        if (graph) (void) cudaGraphDestroy(graph);
        err = std::string("mtp merged: ") + what + " capture: " + cudaGetErrorString(ie);
        if (out_cap_err) {
#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
            const bool ie_cap = ce_cap || cuda_is_capture_error(ie, cs);
#else
            const bool ie_cap = false;
#endif
            *out_cap_err = !is_mtp_fatal_hw_or_oom_error_agx(err) &&
                           (ie_cap || is_mtp_capture_fallback_error_agx(err));
        }
        (void) cudaGetLastError();
        return false;
    }
    exec = got;
    (void) cudaGraphDestroy(graph);
    if (cudaGraphUpload(exec, cs) != cudaSuccess) {
        (void) cudaGetLastError();
    } else if (!mtp_fast_stage_enabled_agx()) {
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    return true;
}

#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
cudaError_t mtp_cond_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st,
                                  const cudaGraphNode_t** deps, size_t* n_deps) noexcept {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n_deps);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n_deps);
#endif
}
#endif

void destroy_full_chain_cond_graph(MtpFullChainCondGraph& g) noexcept {
    if (g.device >= 0 && g.exec != nullptr) {
        const strata::core::OnDevice on_d(g.device);
        (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g.exec));
    }
    g.exec = nullptr;
    g.cond_handle = 0ull;
    g.device = -1;
}

}  // namespace

// =================================================================================================
// Per-MtpDrafter Sidecar State (Lazily Allocated Only When STRATA_MTP_MERGED_CATCHUP_DRAFT=1)
// =================================================================================================

struct MtpMergedPassState {
    int device = -1;
    int cap_front = 0;    ///< front row capacity (up to kMtpMergedMaxFrontT = 32)
    int cap_slots = 0;    ///< slot capacity (1 for single-slot, up to kMtpMergedMaxSlots = 16 for batch)
    uint64_t vram_bytes = 0;
    bool merged_chain_active = false;
    bool logged_once = false;

    void* arena = nullptr;

    // Flat merged front buffers [cap_front, ...]
    float* Rin = nullptr;
    float* R = nullptr;
    float* emb = nullptr;
    float* en = nullptr;
    float* e2 = nullptr;
    float* hn = nullptr;
    float* h2 = nullptr;
    float* xn = nullptr;
    float* mixed = nullptr;
    float* inj = nullptr;
    float* lo = nullptr;
    float* rs = nullptr;
    float* kcur = nullptr;
    float* vcur = nullptr;
    uint8_t* xq = nullptr;

    // Ephemeral zero-pollution draft KV scratch [cap_slots, kMtpMergedMaxDraftKv, NKV * HD] FP32
    float* draft_kv_k = nullptr;
    float* draft_kv_v = nullptr;

    // Device staging for merged front + draft steps
    int32_t* d_f_tok = nullptr;       // [cap_front]
    int32_t* d_f_step = nullptr;      // [cap_front * 4]
    int32_t* d_f_pos = nullptr;       // [cap_front * NH]
    int32_t* d_f_pos_kv = nullptr;    // [cap_front * NKV]
    const float** d_f_R_src = nullptr; // [cap_front]
    strata::kernels::QsaAttnPools* d_f_pools = nullptr;   // [cap_front]
    MtpIndirectHostQ4* d_f_host_q4 = nullptr;             // [cap_front]

    int32_t* d_acc_idx = nullptr;     // [cap_slots]
    int32_t* d_acc_floor = nullptr;   // [cap_slots]
    strata::kernels::QsaAttnPools* d_acc_pools = nullptr; // [cap_slots]

    int32_t* d_d_tok = nullptr;       // [cap_slots]
    struct DraftStepMeta {
        int32_t* d_step = nullptr;    // [cap_slots * 4] (true draft step for Philox/draft-0)
        int32_t* c_step = nullptr;    // [cap_slots * 4] (committed KV window step)
        int32_t* d_pos = nullptr;     // [cap_slots * NH]
        int32_t* d_pos_kv = nullptr;  // [cap_slots * NKV]
    };
    std::array<DraftStepMeta, kMergedStepMaxJ> d_steps{};
    int32_t* d_out_ids = nullptr;     // [kMergedStepMaxJ * cap_slots] device output ring for async D2H
    float*   d_out_probs = nullptr;   // [kMergedStepMaxJ * cap_slots] device output probs for async D2H (contiguous after d_out_ids)
    int32_t* d_qsa_sel_slots = nullptr;  // [cap_slots, 4128] per-slot QSA sparse reuse (only if STRATA_MTP_REUSE_QSA_INDEX=1)

    // Contiguous pinned host staging ring (`kBatchStageRings = 8`, +0 B extra GPU VRAM) for
    // multi-slot async wide & full-chain-cond launches: packs `DraftStepMeta[0..D-1]` contiguously
    // right after the front/acc prefix so `STRATA_MTP_FAST_STAGE=1` uploads only `[0..active_bytes)`.
    static constexpr int kBatchStageRings = 8;
    struct BatchStagePtrs {
        int32_t* f_tok = nullptr;
        int32_t* f_step = nullptr;
        int32_t* f_pos_kv = nullptr;
        const float** f_R_src = nullptr;
        strata::kernels::QsaAttnPools* f_pools = nullptr;
        MtpIndirectHostQ4* f_host_q4 = nullptr;
        int32_t* acc_idx = nullptr;
        int32_t* acc_floor = nullptr;
        strata::kernels::QsaAttnPools* acc_pools = nullptr;
        std::array<DraftStepMeta, kMergedStepMaxJ> steps{};
        int32_t* f_pos = nullptr;  // legacy tail (only populated/uploaded when !native_rope_enabled())
    };
    uint8_t* d_stage_begin = nullptr;
    uint64_t batch_stage_bytes = 0;
    MtpBatchStageLayout batch_stage_layout{};
    uint8_t* h_batch_stage_ring = nullptr;
    std::array<BatchStagePtrs, kBatchStageRings> h_batch_stage{};
    std::array<cudaEvent_t, kBatchStageRings> batch_stage_ev{};
    std::array<uint8_t, kBatchStageRings> batch_stage_ev_rec{};
    int batch_stage_cursor = 0;

    struct StageBump16 {
        uint8_t* base = nullptr;
        uint64_t used = 0;
        template <typename T>
        T* take(uint64_t n) noexcept {
            T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
            used += (n * sizeof(T) + 15ull) & ~15ull;
            return p;
        }
    };

    static MtpBatchStageLayout carve_batch_stage(uint8_t* base, uint64_t F, uint64_t S,
                                                 uint64_t NH, uint64_t NKV, uint64_t D,
                                                 BatchStagePtrs& p) noexcept {
        StageBump16 b{base, 0ull};
        p.f_tok     = b.take<int32_t>(F);
        p.f_step    = b.take<int32_t>(F * 4u);
        p.f_pos_kv  = b.take<int32_t>(F * NKV);
        p.f_R_src   = b.take<const float*>(F);
        p.f_pools   = b.take<strata::kernels::QsaAttnPools>(F);
        p.f_host_q4 = b.take<MtpIndirectHostQ4>(F);
        p.acc_idx   = b.take<int32_t>(S);
        p.acc_floor = b.take<int32_t>(S);
        p.acc_pools = b.take<strata::kernels::QsaAttnPools>(S);
        const uint64_t prefix = b.used;
        uint64_t step_sz = 0ull;
        for (uint64_t ds = 0; ds < D && ds < static_cast<uint64_t>(kMergedStepMaxJ); ++ds) {
            const uint64_t s0 = b.used;
            auto& dm = p.steps[static_cast<size_t>(ds)];
            dm.d_step   = b.take<int32_t>(S * 4u);
            dm.c_step   = b.take<int32_t>(S * 4u);
            dm.d_pos    = b.take<int32_t>(S * NH);
            dm.d_pos_kv = b.take<int32_t>(S * NKV);
            if (ds == 0) step_sz = b.used - s0;
        }
        p.f_pos = b.take<int32_t>(F * NH);
        const uint64_t total = (b.used + 255ull) & ~255ull;
        return {prefix, step_sz, total};
    }

    int acquire_batch_stage_slot() noexcept {
        const int start = batch_stage_cursor & (kBatchStageRings - 1);
        for (int off = 0; off < kBatchStageRings; ++off) {
            const int r = (start + off) & (kBatchStageRings - 1);
            if (batch_stage_ev_rec[static_cast<size_t>(r)] == 0 ||
                batch_stage_ev[static_cast<size_t>(r)] == nullptr) {
                batch_stage_cursor = (r + 1) & (kBatchStageRings - 1);
                return r;
            }
            const cudaError_t q = cudaEventQuery(batch_stage_ev[static_cast<size_t>(r)]);
            if (q == cudaSuccess) {
                batch_stage_ev_rec[static_cast<size_t>(r)] = 0;
                batch_stage_cursor = (r + 1) & (kBatchStageRings - 1);
                return r;
            }
            if (q != cudaErrorNotReady) {
                (void) cudaGetLastError();
                batch_stage_ev_rec[static_cast<size_t>(r)] = 0;
                batch_stage_cursor = (r + 1) & (kBatchStageRings - 1);
                return r;
            }
        }
        // Fail-safe if all 8 H2D slots are simultaneously in flight: sync only the oldest H2D event.
        if (batch_stage_ev[static_cast<size_t>(start)] != nullptr) {
            if (cudaEventSynchronize(batch_stage_ev[static_cast<size_t>(start)]) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
        batch_stage_ev_rec[static_cast<size_t>(start)] = 0;
        batch_stage_cursor = (start + 1) & (kBatchStageRings - 1);
        return start;
    }

    // Host-mapped staging mirrors (used by single-slot / cond-sam graphs)
    int32_t *h_f_tok = nullptr, *m_f_tok = nullptr;
    int32_t *h_f_step = nullptr, *m_f_step = nullptr;
    int32_t *h_f_pos = nullptr, *m_f_pos = nullptr;
    int32_t *h_f_pos_kv = nullptr, *m_f_pos_kv = nullptr;
    const float **h_f_R_src = nullptr, **m_f_R_src = nullptr;
    strata::kernels::QsaAttnPools *h_f_pools = nullptr, *m_f_pools = nullptr;

    int32_t *h_acc_idx = nullptr, *m_acc_idx = nullptr;
    int32_t *h_acc_floor = nullptr, *m_acc_floor = nullptr;
    strata::kernels::QsaAttnPools *h_acc_pools = nullptr, *m_acc_pools = nullptr;

    int32_t *h_d_step = nullptr, *m_d_step = nullptr;
    int32_t *h_c_step = nullptr, *m_c_step = nullptr;
    int32_t *h_d_pos = nullptr, *m_d_pos = nullptr;
    int32_t *h_d_pos_kv = nullptr, *m_d_pos_kv = nullptr;

    // Captured static CUDA Graphs:
    //   Single-slot: [coupled (0/1)][tier (0/1)][T_acc (1..32)] and [coupled][tier][j (1..7)]
    cudaGraphExec_t single_round_exec[2][2][kMergedFrontArr]{};
    cudaGraphExec_t single_step_exec[2][2][kMergedStepMaxJ]{};
    //   Multi-slot zero-alloc flat LRU cache (indirect pointer-free, indirect coupled, and direct keys)
    struct BatchGraphEntry {
        MtpBatchGraphKey key{};
        cudaGraphExec_t exec = nullptr;
        uint64_t used = 0;
    };
    std::array<BatchGraphEntry, kMtpMergedGraphLimit> batch_cache{};
    int batch_cache_n = 0;
    int batch_last_hit = -1;
    uint64_t batch_tick = 0;
    //   CU_GRAPH_COND_TYPE_IF SAM->blk.40 direct handoff graphs (`STRATA_MTP_SAM_DIRECT_HANDOFF=1`)
    std::map<std::vector<uintptr_t>, cuda::GpuSamCondMtpGraph> cond_sam_graphs;
    //   Multi-pool full-chain CU_GRAPH_COND_TYPE_IF WideLaunchBundle flat LRU cache (`STRATA_MTP_FULL_CHAIN_GRAPH=1`)
    struct FullChainCondEntry {
        MtpBatchGraphKey key{};
        MtpFullChainCondGraph graph{};
        uint64_t used = 0;
    };
    std::array<FullChainCondEntry, kMtpMergedGraphLimit> full_chain_cond_cache{};
    int full_chain_cond_cache_n = 0;
    int full_chain_cond_last_hit = -1;
    uint64_t full_chain_cond_tick = 0;

    void destroy_graphs_only() noexcept {
        for (int c = 0; c < 2; ++c) {
            for (int tr = 0; tr < 2; ++tr) {
                for (auto& e : single_round_exec[c][tr]) {
                    if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
                }
                for (auto& e : single_step_exec[c][tr]) {
                    if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
                }
            }
        }
        for (int i = 0; i < batch_cache_n; ++i) {
            if (batch_cache[static_cast<size_t>(i)].exec != nullptr) {
                (void) cudaGraphExecDestroy(batch_cache[static_cast<size_t>(i)].exec);
                batch_cache[static_cast<size_t>(i)].exec = nullptr;
            }
        }
        batch_cache_n = 0;
        batch_last_hit = -1;
        for (auto& kv : cond_sam_graphs) {
            cuda::gpu_sam_destroy_cond_mtp_graph_agx(kv.second);
        }
        for (int i = 0; i < full_chain_cond_cache_n; ++i) {
            destroy_full_chain_cond_graph(full_chain_cond_cache[static_cast<size_t>(i)].graph);
        }
        full_chain_cond_cache_n = 0;
        full_chain_cond_last_hit = -1;
        cond_sam_graphs.clear();
    }

    void cleanup(cudaStream_t cs = nullptr) noexcept {
        if (device >= 0) {
            const strata::core::OnDevice on_d(device);
            if (cs != nullptr) (void) cudaStreamSynchronize(cs);
            destroy_graphs_only();
            for (auto& e : batch_stage_ev) {
                if (e != nullptr) { (void) cudaEventDestroy(e); e = nullptr; }
            }
            batch_stage_ev_rec.fill(0);
            if (h_batch_stage_ring != nullptr) {
                (void) cudaFreeHost(h_batch_stage_ring);
                h_batch_stage_ring = nullptr;
            }
            if (arena != nullptr) { (void) cudaFree(arena); arena = nullptr; }
            void* hs[] = {h_f_tok, h_f_step, h_f_pos, h_f_pos_kv, h_f_R_src, h_f_pools,
                          h_acc_idx, h_acc_floor, h_acc_pools, h_d_step, h_c_step, h_d_pos, h_d_pos_kv};
            for (void* h : hs) {
                if (h != nullptr) (void) cudaFreeHost(h);
            }
        }
        device = -1;
        d_stage_begin = nullptr;
        batch_stage_bytes = 0;
        batch_stage_layout = {};
        h_batch_stage.fill(BatchStagePtrs{});
        batch_stage_cursor = 0;
        h_f_tok = m_f_tok = nullptr;
        h_f_step = m_f_step = nullptr;
        h_f_pos = m_f_pos = nullptr;
        h_f_pos_kv = m_f_pos_kv = nullptr;
        h_f_R_src = m_f_R_src = nullptr;
        h_f_pools = m_f_pools = nullptr;
        h_acc_idx = m_acc_idx = nullptr;
        h_acc_floor = m_acc_floor = nullptr;
        h_acc_pools = m_acc_pools = nullptr;
        h_d_step = m_d_step = nullptr;
        h_c_step = m_c_step = nullptr;
        h_d_pos = m_d_pos = nullptr;
        h_d_pos_kv = m_d_pos_kv = nullptr;
        Rin = R = emb = en = e2 = hn = h2 = xn = mixed = inj = lo = rs = kcur = vcur = nullptr;
        xq = nullptr;
        draft_kv_k = draft_kv_v = nullptr;
        d_f_tok = d_f_step = d_f_pos = d_f_pos_kv = nullptr;
        d_f_R_src = nullptr;
        d_f_pools = nullptr;
        d_f_host_q4 = nullptr;
        d_acc_idx = d_acc_floor = nullptr;
        d_acc_pools = nullptr;
        d_d_tok = nullptr;
        d_steps.fill(DraftStepMeta{});
        d_out_ids = nullptr;
        d_out_probs = nullptr;
        d_qsa_sel_slots = nullptr;
        cap_front = 0;
        cap_slots = 0;
        vram_bytes = 0;
        merged_chain_active = false;
    }

    ~MtpMergedPassState() { cleanup(nullptr); }
};

void destroy_mtp_merged_state(MtpMergedPassState* p) noexcept {
    delete p;
}

// =================================================================================================
// MtpMergedPassFriend — Core Driver With Direct Friend Access to MtpDrafter
// =================================================================================================

struct MtpMergedPassFriend {
    static MtpMergedPassState* ensure_state(strata::core::MtpDrafter& d, int req_front, int req_slots,
                                            std::string& err) {
        if (d.g_ == nullptr || d.ss_ == nullptr) {
            err = "mtp merged: drafter not loaded";
            return nullptr;
        }
        const int want_f = std::clamp(req_front, 1, kMtpMergedMaxFrontT);
        const int want_s = std::clamp(req_slots, 1, kMtpMergedMaxSlots);
        MtpMergedPassState*& slot_ptr = mtp_ext_merged_state_agx(d.agx_);
        if (slot_ptr != nullptr && slot_ptr->cap_front >= want_f && slot_ptr->cap_slots >= want_s) {
            return slot_ptr;
        }
        const int new_f = slot_ptr ? std::max(slot_ptr->cap_front, want_f) : want_f;
        const int new_s = slot_ptr ? std::max(slot_ptr->cap_slots, want_s) : want_s;

        const strata::core::OnDevice on_d(d.device_);
        if (d.cs_ != nullptr) (void) cudaStreamSynchronize(d.cs_);
        if (slot_ptr == nullptr) slot_ptr = new MtpMergedPassState();
        else slot_ptr->cleanup(d.cs_);
        MtpMergedPassState& st = *slot_ptr;
        st.device = d.device_;

        const strata::core::ModelGeometry& g = *d.g_;
        const uint64_t F = static_cast<uint64_t>(new_f);
        const uint64_t S = static_cast<uint64_t>(new_s);
        const uint64_t N = static_cast<uint64_t>(g.n_embd);
        const uint64_t HC = static_cast<uint64_t>(g.hc);
        const uint64_t NH = static_cast<uint64_t>(g.n_head);
        const uint64_t HD = static_cast<uint64_t>(g.head_dim);
        const uint64_t NKV = static_cast<uint64_t>(g.n_head_kv);
        const uint64_t FF = static_cast<uint64_t>(g.n_ff);
        const uint64_t D = static_cast<uint64_t>(kMergedStepMaxJ);

        const bool ok_map =
            alloc_mapped(static_cast<size_t>(F * 4u + 64u), reinterpret_cast<void**>(&st.h_f_tok), reinterpret_cast<void**>(&st.m_f_tok)) &&
            alloc_mapped(static_cast<size_t>(F * 4u * 4u + 64u), reinterpret_cast<void**>(&st.h_f_step), reinterpret_cast<void**>(&st.m_f_step)) &&
            alloc_mapped(static_cast<size_t>(F * NH * 4u + 64u), reinterpret_cast<void**>(&st.h_f_pos), reinterpret_cast<void**>(&st.m_f_pos)) &&
            alloc_mapped(static_cast<size_t>(F * NKV * 4u + 64u), reinterpret_cast<void**>(&st.h_f_pos_kv), reinterpret_cast<void**>(&st.m_f_pos_kv)) &&
            alloc_mapped(static_cast<size_t>(F * sizeof(const float*) + 64u), reinterpret_cast<void**>(&st.h_f_R_src), reinterpret_cast<void**>(&st.m_f_R_src)) &&
            alloc_mapped(static_cast<size_t>(F * sizeof(strata::kernels::QsaAttnPools) + 64u), reinterpret_cast<void**>(&st.h_f_pools), reinterpret_cast<void**>(&st.m_f_pools)) &&
            alloc_mapped(static_cast<size_t>(S * 4u + 64u), reinterpret_cast<void**>(&st.h_acc_idx), reinterpret_cast<void**>(&st.m_acc_idx)) &&
            alloc_mapped(static_cast<size_t>(S * 4u + 64u), reinterpret_cast<void**>(&st.h_acc_floor), reinterpret_cast<void**>(&st.m_acc_floor)) &&
            alloc_mapped(static_cast<size_t>(S * sizeof(strata::kernels::QsaAttnPools) + 64u), reinterpret_cast<void**>(&st.h_acc_pools), reinterpret_cast<void**>(&st.m_acc_pools)) &&
            alloc_mapped(static_cast<size_t>(D * S * 4u * 4u + 64u), reinterpret_cast<void**>(&st.h_d_step), reinterpret_cast<void**>(&st.m_d_step)) &&
            alloc_mapped(static_cast<size_t>(D * S * 4u * 4u + 64u), reinterpret_cast<void**>(&st.h_c_step), reinterpret_cast<void**>(&st.m_c_step)) &&
            alloc_mapped(static_cast<size_t>(D * S * NH * 4u + 64u), reinterpret_cast<void**>(&st.h_d_pos), reinterpret_cast<void**>(&st.m_d_pos)) &&
            alloc_mapped(static_cast<size_t>(D * S * NKV * 4u + 64u), reinterpret_cast<void**>(&st.h_d_pos_kv), reinterpret_cast<void**>(&st.m_d_pos_kv));
        if (!ok_map) {
            st.cleanup(d.cs_);
            err = "mtp merged: mapped host staging allocation failed";
            return nullptr;
        }

        const int q8_cols = static_cast<int>(std::max<uint64_t>(F, 16ull));
        const int q8_in = static_cast<int>(std::max<uint64_t>(NH * HD, std::max<uint64_t>(N, FF)));
        const size_t q8_bytes = mtp_merged_q8_1_bytes(q8_in, q8_cols);
        if (q8_bytes == 0u) {
            st.cleanup(d.cs_);
            err = "mtp merged: invalid Q8_1 scratch dimensions";
            return nullptr;
        }
        auto carve = [&](MergedBump& b) {
            st.Rin = b.take<float>(F * HC * N);
            st.R = b.take<float>(F * HC * N);
            st.emb = b.take<float>(F * N);
            st.en = b.take<float>(F * N);
            st.e2 = b.take<float>(F * N);
            st.hn = b.take<float>(F * HC * N);
            st.h2 = b.take<float>(F * HC * N);
            st.xn = b.take<float>(F * HC * N);
            st.mixed = b.take<float>(F * N);
            st.inj = b.take<float>(F * HC);
            st.lo = b.take<float>(F * static_cast<uint64_t>(g.hc_lr));
            st.rs = b.take<float>(F * HC);
            st.kcur = b.take<float>(F * NKV * HD);
            st.vcur = b.take<float>(F * NKV * HD);
            st.xq = b.take<uint8_t>(q8_bytes);
            st.draft_kv_k = b.take<float>(S * static_cast<uint64_t>(kMtpMergedMaxDraftKv) * NKV * HD);
            st.draft_kv_v = b.take<float>(S * static_cast<uint64_t>(kMtpMergedMaxDraftKv) * NKV * HD);
            st.d_d_tok = b.take<int32_t>(S);
            // Contiguous 256B-aligned staging block matching `h_batch_stage_ring[r]` layout byte-for-byte.
            const uint64_t stage_off = b.used;
            MtpMergedPassState::BatchStagePtrs dp{};
            const MtpBatchStageLayout stage_layout = MtpMergedPassState::carve_batch_stage(
                b.base ? (b.base + stage_off) : nullptr, F, S, NH, NKV, D, dp);
            st.d_stage_begin = b.base ? (b.base + stage_off) : nullptr;
            st.batch_stage_layout = stage_layout;
            st.batch_stage_bytes = stage_layout.total_bytes;
            b.used += stage_layout.total_bytes;
            st.d_f_tok = dp.f_tok;
            st.d_f_step = dp.f_step;
            st.d_f_pos = dp.f_pos;
            st.d_f_pos_kv = dp.f_pos_kv;
            st.d_f_R_src = dp.f_R_src;
            st.d_f_pools = dp.f_pools;
            st.d_f_host_q4 = dp.f_host_q4;
            st.d_acc_idx = dp.acc_idx;
            st.d_acc_floor = dp.acc_floor;
            st.d_acc_pools = dp.acc_pools;
            st.d_steps = dp.steps;
            uint8_t* out_blk = b.take<uint8_t>(2u * D * S * sizeof(int32_t));
            st.d_out_ids = out_blk ? reinterpret_cast<int32_t*>(out_blk) : nullptr;
            st.d_out_probs = out_blk ? reinterpret_cast<float*>(out_blk + D * S * sizeof(int32_t)) : nullptr;
            if (env().mtp_reuse_qsa_index) {
                st.d_qsa_sel_slots = b.take<int32_t>(S * static_cast<uint64_t>(cuda::kMtpQsaReuseTotalInts));
            } else {
                st.d_qsa_sel_slots = nullptr;
            }
        };
        MergedBump count;
        carve(count);
        if (cudaMalloc(&st.arena, count.used) != cudaSuccess) {
            (void) cudaGetLastError();
            st.cleanup(d.cs_);
            err = "mtp merged: sidecar arena does not fit in VRAM";
            return nullptr;
        }
        const cudaError_t zero_err = (d.cs_ != nullptr)
            ? cudaMemsetAsync(st.arena, 0, count.used, d.cs_)
            : cudaMemset(st.arena, 0, count.used);
        if (zero_err != cudaSuccess) {
            (void) cudaGetLastError();
            st.cleanup(d.cs_);
            err = std::string("mtp merged: arena zero-init failed: ") + cudaGetErrorString(zero_err);
            return nullptr;
        }
        MergedBump real;
        real.base = reinterpret_cast<uint8_t*>(st.arena);
        carve(real);
        if (new_s >= 2 && st.batch_stage_bytes > 0) {
            const size_t ring_bytes =
                static_cast<size_t>(MtpMergedPassState::kBatchStageRings) * static_cast<size_t>(st.batch_stage_bytes);
            void* h_ring = nullptr;
            bool ok_ring = strata::core::host_alloc_guarded(&h_ring, ring_bytes, cudaHostAllocPortable) == cudaSuccess &&
                           h_ring != nullptr;
            if (ok_ring) {
                std::memset(h_ring, 0, ring_bytes);
                st.h_batch_stage_ring = static_cast<uint8_t*>(h_ring);
                for (int r = 0; r < MtpMergedPassState::kBatchStageRings; ++r) {
                    (void) MtpMergedPassState::carve_batch_stage(
                        st.h_batch_stage_ring + static_cast<size_t>(r) * static_cast<size_t>(st.batch_stage_bytes),
                        F, S, NH, NKV, D, st.h_batch_stage[static_cast<size_t>(r)]);
                    if (cudaEventCreateWithFlags(&st.batch_stage_ev[static_cast<size_t>(r)],
                                                 cudaEventDisableTiming) != cudaSuccess) {
                        ok_ring = false;
                        break;
                    }
                    st.batch_stage_ev_rec[static_cast<size_t>(r)] = 0;
                }
            }
            if (!ok_ring) {
                (void) cudaGetLastError();
                st.cleanup(d.cs_);
                err = "mtp merged: batch staging ring allocation failed";
                return nullptr;
            }
        }
        st.cap_front = new_f;
        st.cap_slots = new_s;
        st.vram_bytes = count.used;
        if (!st.logged_once) {
            st.logged_once = true;
            std::fprintf(stderr,
                         "strata-agx mtp: STRATA_MTP_MERGED_CATCHUP_DRAFT=1 active on CUDA%d "
                         "(front_cap=%d, slot_cap=%d, arena=%.2f MiB, draft KV overlay=on)\n",
                         d.device_, st.cap_front, st.cap_slots,
                         static_cast<double>(st.vram_bytes) / (1024.0 * 1024.0));
        }
        return slot_ptr;
    }

    static void put_step_row(int32_t* step_buf, int32_t* pos_buf, int32_t* pos_kv_buf,
                             int row, int64_t cell, int64_t NH, int64_t NKV) noexcept {
        step_buf[row * 4 + 0] = static_cast<int32_t>(cell);
        step_buf[row * 4 + 1] = static_cast<int32_t>(cell + 1);
        step_buf[row * 4 + 2] = static_cast<int32_t>((cell + 1) / 4);
        step_buf[row * 4 + 3] = static_cast<int32_t>(cell + 1);
        if (pos_buf != nullptr) {
            for (int64_t h = 0; h < NH; ++h) pos_buf[row * NH + h] = static_cast<int32_t>(cell);
        }
        if (pos_kv_buf != nullptr) {
            for (int64_t h = 0; h < NKV; ++h) pos_kv_buf[row * NKV + h] = static_cast<int32_t>(cell);
        }
    }

    // =============================================================================================
    // Unified Front Pass on MtpMergedPassState::* (Supports T = 1..32, Single-Slot & Multi-Slot,
    // Committed KV Append OR Zero-Pollution Ephemeral Draft-KV Store)
    // =============================================================================================
    static bool record_front_merged(strata::core::MtpDrafter& d, MtpMergedPassState& st,
                                    int T, const int32_t* tok_d, const int32_t* step_d,
                                    const int32_t* pos_d, const int32_t* pos_kv_d,
                                    const float* Rin_d,
                                    bool write_committed_kv,
                                    int ephemeral_draft_step,
                                    int n_slots_for_direct_kv,
                                    const int* slot_front_off,
                                    const int* slot_t_acc,
                                    strata::core::QsaState* const* states_slots,
                                    const strata::kernels::QsaAttnPools* pools_d,
                                    bool use_q8_hc_bm,
                                    cudaStream_t cs, std::string& err,
                                    const MtpIndirectHostQ4* host_q4_d = nullptr) {
        using namespace strata::kernels;
        const strata::core::ModelGeometry& g = *d.g_;
        const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
        const QsaShapes s = strata::core::qsa_shapes(g);
        int wt_fc_embedding = 0, wt_fc_hidden = 0, wt_k_proj = 0, wt_v_proj = 0;
        const void* wp_fc_embedding = d.wq("fc_embedding.weight", wt_fc_embedding);
        const void* wp_fc_hidden = d.wq("fc_hidden.weight", wt_fc_hidden);
        const void* wp_k_proj = d.wq("self_attn.k_proj.weight", wt_k_proj);
        const void* wp_v_proj = d.wq("self_attn.v_proj.weight", wt_v_proj);
        try {
            const strata::core::WeightRef* we = d.wt_->find("token_embd.weight");
            if (!we) { err = "mtp merged: token_embd.weight is missing"; return false; }
            if (const strata::core::NativeEmbed* ne = strata::core::native_embed()) {
                ne->gather_dev(tok_d, T, st.emb, cs);
            } else {
                const auto* codes = reinterpret_cast<const uint8_t*>(we->data);
                const auto* scales = reinterpret_cast<const float*>(codes + we->codes_bytes);
                const auto* offsets = we->has_offset
                                          ? reinterpret_cast<const float*>(codes + we->codes_bytes + we->scales_bytes)
                                          : nullptr;
                embedding_gather_dev(codes, scales, offsets, tok_d, T, we->ne0, we->code_bits, we->code_bias,
                                     we->group_elems, static_cast<uint64_t>(we->ne0 / (8 / we->code_bits)),
                                     static_cast<uint64_t>(we->ne0 / we->group_elems), st.emb, cs);
            }
            native_qsa_rms_norm_weighted(st.emb, d.f32("pre_fc_norm_embedding.weight"), st.en,
                                         static_cast<int>(N), T, kMtpEps, cs);
            merged_quantize_q8_1(st.en, st.xq, static_cast<int>(N), T, cs);
            merged_mmvq(wt_fc_embedding, wp_fc_embedding, st.xq, st.e2, static_cast<int>(N), static_cast<int>(N), T, cs);

            if (d.hnorm_stream_) {
                native_qsa_rms_norm_grouped(Rin_d, d.f32("pre_fc_norm_hidden.weight"), st.hn,
                                            static_cast<int>(N), static_cast<int>(HC),
                                            static_cast<int>(T * HC), kMtpEps, cs);
            } else {
                native_qsa_rms_norm_weighted(Rin_d, d.f32("pre_fc_norm_hidden.weight"), st.hn,
                                             static_cast<int>(HC * N), T, kMtpEps, cs);
            }
            constexpr int kHcStep = mtp_merged_max_mmvq_cols(kWindowMaxT);
            for (int c0 = 0; c0 < T * HC; c0 += kHcStep) {
                const int nc = static_cast<int>(std::min<int64_t>(kHcStep, T * HC - c0));
                merged_quantize_q8_1(st.hn + static_cast<size_t>(c0) * static_cast<size_t>(N), st.xq,
                                     static_cast<int>(N), nc, cs);
                merged_mmvq(wt_fc_hidden, wp_fc_hidden, st.xq,
                            st.h2 + static_cast<size_t>(c0) * static_cast<size_t>(N),
                            static_cast<int>(N), static_cast<int>(N), nc, cs);
            }
            add_streams_broadcast(st.h2, st.e2, st.R, N, static_cast<int>(HC), T, cs);

            // Attention hyper-connection read across all T rows
            const bool qfuse_hc = qfuse_hc_env();
            bool q8_attn = true;
            constexpr int kGrChunk = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
            for (int t0 = 0; t0 < T; t0 += kGrChunk) {
                const int nt = std::min(kGrChunk, T - t0);
                FusedGrArgs fa[kGrChunk];
                for (int k = 0; k < nt; ++k) {
                    const int t = t0 + k;
                    fa[k].R = st.R + static_cast<size_t>(t) * static_cast<size_t>(HC * N);
                    fa[k].R_out = st.R + static_cast<size_t>(t) * static_cast<size_t>(HC * N);
                    fa[k].apply = false;
                    fa[k].w_norm = d.f32("attn_hyper_connection.hc_norm.weight");
                    if (use_q8_hc_bm && d.bm_q8_adown_ && d.bm_q8_aup_) {
                        fa[k].q8_down = d.bm_q8_adown_;
                        fa[k].q8_up = d.bm_q8_aup_;
                        if (d.bm_q8_ainj_) fa[k].q8_inject = d.bm_q8_ainj_;
                        else fa[k].w_inject = d.bf16("attn_hyper_connection.block_inject_weight.weight");
                    } else {
                        fa[k].w_down = d.bf16("attn_hyper_connection.input_mix_weight_down.weight");
                        fa[k].w_up = d.bf16("attn_hyper_connection.input_mix_weight_up.weight");
                        fa[k].w_inject = d.bf16("attn_hyper_connection.block_inject_weight.weight");
                    }
                    fa[k].eps = kMtpEps;
                    fa[k].lo = st.lo + static_cast<size_t>(t) * static_cast<size_t>(g.hc_lr);
                    fa[k].rs = st.rs + static_cast<size_t>(t) * static_cast<size_t>(HC);
                    fa[k].inject_out = st.inj + static_cast<size_t>(t) * static_cast<size_t>(HC);
                    fa[k].mixed = st.mixed + static_cast<size_t>(t) * static_cast<size_t>(N);
                    if (qfuse_hc) fa[k].q8_mixed = st.xq + static_cast<size_t>(t) * static_cast<size_t>(N / 32) * 36u;
                }
                if (!fused_gr_read_multi(fa, nt, st.xn, cs)) q8_attn = false;
            }
            if (!q8_attn) merged_quantize_q8_1(st.mixed, st.xq, static_cast<int>(N), T, cs);

            // K & V projections (1x weight read across all T accepted rows)
            if (!(T >= 2 && T <= 8 && wt_k_proj == wt_v_proj &&
                  native_mmvq_pair(wt_k_proj, wp_k_proj, wp_v_proj, st.xq, st.kcur, st.vcur,
                                   static_cast<int>(N), static_cast<int>(NKV * HD), T, cs))) {
                merged_mmvq(wt_k_proj, wp_k_proj, st.xq, st.kcur, static_cast<int>(N), static_cast<int>(NKV * HD), T, cs);
                merged_mmvq(wt_v_proj, wp_v_proj, st.xq, st.vcur, static_cast<int>(N), static_cast<int>(NKV * HD), T, cs);
            }

            // K RMSNorm + RoPE across all T * NKV heads in 1 fused launch
            const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable(static_cast<int>(HD), static_cast<int>(s.n_rot));
            if (pos_kv_d != nullptr && fuse_nr) {
                native_qsa_rms_norm_rope(st.kcur, static_cast<int>(HD), d.f32("self_attn.k_norm.weight"),
                                         st.kcur, static_cast<int>(T * NKV), static_cast<int>(HD),
                                         static_cast<int>(s.n_rot), kMtpEps, rope_scaling(), pos_kv_d, cs);
            } else if (pos_kv_d != nullptr && native_rope_enabled()) {
                native_qsa_rms_norm_weighted(st.kcur, d.f32("self_attn.k_norm.weight"), st.kcur,
                                             static_cast<int>(HD), static_cast<int>(T * NKV), kMtpEps, cs);
                native_rope_apply(st.kcur, st.kcur, static_cast<int>(T * NKV), static_cast<int>(HD),
                                  static_cast<int>(s.n_rot), rope_scaling(), pos_kv_d, cs);
            } else {
                native_qsa_rms_norm_weighted(st.kcur, d.f32("self_attn.k_norm.weight"), st.kcur,
                                             static_cast<int>(HD), static_cast<int>(T * NKV), kMtpEps, cs);
                for (int t = 0; t < T; ++t) {
                    float* kc = st.kcur + static_cast<size_t>(t) * static_cast<size_t>(NKV * HD);
                    if (native_rope_enabled()) {
                        native_rope_apply(kc, kc, static_cast<int>(NKV), static_cast<int>(HD),
                                          static_cast<int>(s.n_rot), rope_scaling(), pos_d + static_cast<size_t>(t) * NH, cs);
                    } else {
                        const strata::core::QsaState* ref_st = (states_slots != nullptr && states_slots[0] != nullptr)
                                                                   ? states_slots[0]
                                                                   : &d.st_;
                        rope_neox_apply(kc, kc, static_cast<int>(NKV), static_cast<int>(HD),
                                        static_cast<int>(s.n_rot), ref_st->cos_tab, ref_st->sin_tab,
                                        pos_d + static_cast<size_t>(t) * NH, cs);
                    }
                }
            }

            if (d.st_.kv_rot) {
                fwht256_inplace_cuda(st.kcur, static_cast<int64_t>(T) * NKV, cs);
                fwht256_inplace_cuda(st.vcur, static_cast<int64_t>(T) * NKV, cs);
            }

            if (write_committed_kv) {
                // Strictly committed accepted-prefix KV write `[pos0 .. pos0 + T_acc - 1]`!
                const int cur_stride = static_cast<int>(NKV * HD);
                if (pools_d != nullptr) {
                    if (d.st_.kv_q4) {
                        if (host_q4_d != nullptr)
                            cuda::kv_append_q4_indirect_host_agx(pools_d, host_q4_d, step_d, 4,
                                                                 st.kcur, st.vcur, cur_stride, T, s, cs);
                        else
                            kv_append_q4_indirect(pools_d, step_d, 4, st.kcur, st.vcur, cur_stride, T, s, cs);
                    } else if (d.st_.kv_int8) {
                        kv_append_q8_indirect(pools_d, step_d, 4, st.kcur, st.vcur, cur_stride, T, s, cs);
                    } else {
                        kv_append_fp16_indirect(pools_d, step_d, 4, st.kcur, st.vcur, cur_stride, T, s, cs);
                    }
                } else if (n_slots_for_direct_kv == 1) {
                    strata::core::QsaState& qst = (states_slots != nullptr && states_slots[0] != nullptr)
                                                      ? *states_slots[0]
                                                      : d.st_;
                    const bool no_batch = no_batch_kv_env();
                    if (!no_batch && qst.kv_q4) {
                        kv_append_q4_steps(qst.k_q4, qst.v_q4, qst.page_table, step_d, 4, T, st.kcur, st.vcur,
                                           s, cs, &qst.host);
                    } else if (!no_batch && qst.kv_int8) {
                        kv_append_q8_steps(qst.k_q, qst.v_q, qst.k_scale, qst.v_scale, qst.page_table, step_d, 4,
                                           st.kcur, st.vcur, cur_stride, T, s, cs, &qst.host);
                    } else if (!no_batch) {
                        kv_append_steps(qst.k_pool, qst.v_pool, qst.page_table, step_d, 4, st.kcur, st.vcur,
                                        cur_stride, T, s, cs, &qst.host, qst.storage);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            if (qst.kv_q4)
                                kv_append_q4_step(qst.k_q4, qst.v_q4, qst.page_table, step_d + t * 4,
                                                  st.kcur + static_cast<size_t>(t) * cur_stride,
                                                  st.vcur + static_cast<size_t>(t) * cur_stride, s, cs, &qst.host);
                            else if (qst.kv_int8)
                                kv_append_q8_step(qst.k_q, qst.v_q, qst.k_scale, qst.v_scale, qst.page_table,
                                                  step_d + t * 4, st.kcur + static_cast<size_t>(t) * cur_stride,
                                                  st.vcur + static_cast<size_t>(t) * cur_stride, s, cs, &qst.host);
                            else
                                kv_append_step(qst.k_pool, qst.v_pool, qst.page_table, step_d + t * 4,
                                               st.kcur + static_cast<size_t>(t) * cur_stride,
                                               st.vcur + static_cast<size_t>(t) * cur_stride, s, cs, &qst.host,
                                               qst.storage);
                        }
                    }
                } else {
                    // Direct multi-slot append (e.g. --kv fp8 or host-offloaded KV):
                    // Each slot's `slot_t_acc[i]` rows are contiguous at `slot_front_off[i]`, so
                    // `kv_append_q8_groups` handles up to 16 slots x 4 rows in ONE single launch.
                    bool used_q8_groups = false;
                    if (n_slots_for_direct_kv <= kKvAppendMaxGroups && !d.st_.kv_q4 && d.st_.kv_int8 && !d.st_.kv_hybrid) {
                        KvAppendQ8Groups groups{};
                        bool ok_grp = true;
                        for (int i = 0; i < n_slots_for_direct_kv && ok_grp; ++i) {
                            const strata::core::QsaState& qst = *states_slots[i];
                            if (!qst.kv_int8 || qst.kv_q4 || qst.kv_hybrid) { ok_grp = false; break; }
                            auto& gr = groups.group[groups.ng++];
                            gr.k_q = qst.k_q;
                            gr.v_q = qst.v_q;
                            gr.k_scale = qst.k_scale;
                            gr.v_scale = qst.v_scale;
                            gr.page_table = qst.page_table;
                            gr.host = qst.host;
                            gr.first = slot_front_off[i];
                            gr.ntok = slot_t_acc[i];
                        }
                        if (ok_grp) {
                            kv_append_q8_groups(groups, step_d, 4, st.kcur, st.vcur, cur_stride, T, s, cs);
                            used_q8_groups = true;
                        }
                    }
                    if (!used_q8_groups) {
                        for (int i = 0; i < n_slots_for_direct_kv; ++i) {
                            strata::core::QsaState& qst = *states_slots[i];
                            const int off = slot_front_off[i];
                            const int nt = slot_t_acc[i];
                            const int32_t* st_i = step_d + static_cast<size_t>(off) * 4u;
                            const float* kc_i = st.kcur + static_cast<size_t>(off) * static_cast<size_t>(cur_stride);
                            const float* vc_i = st.vcur + static_cast<size_t>(off) * static_cast<size_t>(cur_stride);
                            if (qst.kv_q4)
                                kv_append_q4_steps(qst.k_q4, qst.v_q4, qst.page_table, st_i, 4, nt, kc_i, vc_i,
                                                   s, cs, &qst.host);
                            else if (qst.kv_int8)
                                kv_append_q8_steps(qst.k_q, qst.v_q, qst.k_scale, qst.v_scale, qst.page_table, st_i, 4,
                                                   kc_i, vc_i, cur_stride, nt, s, cs, &qst.host);
                            else
                                kv_append_steps(qst.k_pool, qst.v_pool, qst.page_table, st_i, 4, kc_i, vc_i,
                                                cur_stride, nt, s, cs, &qst.host, qst.storage);
                        }
                    }
                }
            } else if (ephemeral_draft_step >= 0) {
                // Zero-pollution ephemeral draft KV store (ZERO writes to committed QsaState st_!)
                cuda::mtp_draft_kv_store_agx(st.kcur, st.vcur, st.draft_kv_k, st.draft_kv_v,
                                             T, ephemeral_draft_step, kMtpMergedMaxDraftKv,
                                             static_cast<int>(NKV * HD), cs);
            }
        } catch (const std::exception& e) {
            err = std::string("mtp merged front: ") + e.what();
            return false;
        }
        return true;
    }

    // =============================================================================================
    // Multi-Slot Rest Pass With Ephemeral Draft-KV LSE Overlay (for chained steps d >= 1)
    // =============================================================================================
    static bool record_rest_slots_overlay(strata::core::MtpDrafter& d, MtpMergedPassState& st,
                                          int T, int32_t* step_c_d, const int32_t* step_d_d,
                                          const int32_t* pos_d,
                                          strata::core::QsaState* const* states,
                                          strata::core::MtpDrafter* const* slot_ptrs,
                                          bool any_coupled,
                                          cudaStream_t cs,
                                          std::string& err, int64_t slot_window, int64_t slot_cap,
                                          int out_step, int n_draft_kv,
                                          const int32_t* floor_d,
                                          const strata::kernels::QsaAttnPools* pools_d,
                                          int kv_mode, bool kv_fp8,
                                          bool write_mapped_out = true) {
        using namespace strata::kernels;
        if (!d.decode_ready(err)) return false;
        const strata::core::ModelGeometry& g = *d.g_;
        const strata::core::SessionState& ss = *d.ss_;
        const int64_t N = g.n_embd, HC = g.hc, K = mtp_top_k_eff_agx(ss.k), NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
        const int64_t use_win = (slot_window >= 0) ? slot_window : d.window_;
        const int64_t use_cap = (slot_cap > 0) ? slot_cap : d.cap_;
        const QsaShapes s = strata::core::qsa_shapes(g);
        const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
        int wt_q_proj = 0, wt_o_proj = 0;
        const void* wp_q_proj = d.wq("self_attn.q_proj.weight", wt_q_proj);
        const void* wp_o_proj = d.wq("self_attn.o_proj.weight", wt_o_proj);
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable(static_cast<int>(HD), static_cast<int>(s.n_rot));
        const int n_chunks = static_cast<int>((use_cap + 63) / 64);
        const long long sc_stride = static_cast<long long>(qsa_decode_attn_scratch_floats(use_cap, s));
        try {
            uint8_t* const xq = d.bm_xq_ ? d.bm_xq_ : d.xq_;
            merged_mmvq(wt_q_proj, wp_q_proj, xq, d.qfull_, static_cast<int>(N), static_cast<int>(NH * 2 * HD), T, cs);
            if (fuse_nr) {
                native_qsa_rms_norm_rope(d.qfull_, static_cast<int>(2 * HD), d.f32("self_attn.q_norm.weight"),
                                         d.qcur_, static_cast<int>(T * NH), static_cast<int>(HD),
                                         static_cast<int>(s.n_rot), kMtpEps, rope_scaling(), pos_d, cs);
            } else {
                if (cudaMemcpy2DAsync(d.qcur_, static_cast<size_t>(HD) * 4u, d.qfull_, static_cast<size_t>(HD) * 8u,
                                      static_cast<size_t>(HD) * 4u, static_cast<size_t>(T * NH),
                                      cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "mtp merged: q split failed";
                    return false;
                }
                native_qsa_rms_norm_weighted(d.qcur_, d.f32("self_attn.q_norm.weight"), d.qcur_,
                                             static_cast<int>(HD), static_cast<int>(T * NH), kMtpEps, cs);
                if (native_rope_enabled()) {
                    native_rope_apply(d.qcur_, d.qcur_, static_cast<int>(T * NH), static_cast<int>(HD),
                                      static_cast<int>(s.n_rot), rope_scaling(), pos_d, cs);
                } else {
                    for (int t = 0; t < T; ++t) {
                        rope_neox_apply(d.qcur_ + static_cast<size_t>(t) * NH * HD,
                                        d.qcur_ + static_cast<size_t>(t) * NH * HD,
                                        static_cast<int>(NH), static_cast<int>(HD), static_cast<int>(s.n_rot),
                                        states[t]->cos_tab, states[t]->sin_tab, pos_d + static_cast<size_t>(t) * NH, cs);
                    }
                }
            }
            if (d.st_.kv_rot) fwht256_inplace_cuda(d.qcur_, static_cast<int64_t>(T) * NH, cs);

            // Committed read-only KV window shrunk by n_draft_kv so total window width matches 2-pass exactly.
            // Opt-in STRATA_MTP_REUSE_QSA_INDEX=1: compact QSA sparse selection on step 0 and reuse on steps 2..d
            // without setting AMD R9700's mtp_sparse_kv_on_ (keeps merged pass active).
            const int eff_win = compute_committed_window_for_draft_step(use_win, n_draft_kv);
            const bool is_reuse_append = (out_step > 0 || n_draft_kv > 0);
            bool qsa_reused = false;
            if (env().mtp_reuse_qsa_index && out_step >= 0) {
                if (T == 1 && d.d_qsa_sel_ != nullptr && d.m_qsa_floor_ != nullptr) {
                    qsa_reused = mtp_try_qsa_sparse_reuse_agx(
                        d.d_qsa_sel_, d.m_qsa_floor_, const_cast<int32_t*>(step_c_d),
                        T, is_reuse_append, d.ident_, use_cap, eff_win, cs);
                } else if (T > 1 && st.d_qsa_sel_slots != nullptr) {
                    qsa_reused = is_reuse_append
                        ? cuda::try_mtp_qsa_sparse_reuse_append_slots_agx(
                              const_cast<int32_t*>(step_c_d), T, st.d_qsa_sel_slots, eff_win,
                              d.ident_, use_cap, floor_d, cs)
                        : cuda::try_mtp_qsa_sparse_reuse_init_slots_agx(
                              const_cast<int32_t*>(step_c_d), T, st.d_qsa_sel_slots,
                              /*max_sparse=*/512, /*local_win=*/512, eff_win,
                              d.ident_, use_cap, floor_d, cs);
                }
            }
            if (!qsa_reused && eff_win > 0) {
                if (floor_d != nullptr) window_ids_floors(step_c_d, T, eff_win, d.ident_, use_cap, floor_d, cs);
                else window_ids(step_c_d, T, eff_win, d.ident_, use_cap, cs);
            }

            {
                // When n_draft_kv > 0, bypass flat LPT worksteal so scratch retains upstream per-row
                // (part_m, part_l) chunk layout consumed by mtp_draft_kv_lse_merge_agx.
                if (n_draft_kv > 0) {
                    const ScopedDisableQsaWorkstealAgx disable_worksteal_for_lse_merge;
                    if (pools_d != nullptr) {
                        const bool fused_ind = (d.bm_attn_scratch_ != nullptr && d.bm_attn_cap_ >= use_cap) &&
                                               qsa_decode_attn_slots_indirect(d.qcur_, pools_d, kv_mode, kv_fp8, d.ident_,
                                                                              step_c_d, use_cap, s, d.bm_attn_scratch_,
                                                                              d.attn_, T, cs);
                        if (fused_ind) {
                            cuda::mtp_draft_kv_lse_merge_agx(d.qcur_, st.draft_kv_k, st.draft_kv_v,
                                                             d.bm_attn_scratch_, step_c_d, d.attn_,
                                                             T, static_cast<int>(NH), static_cast<int>(NKV),
                                                             static_cast<int>(HD), n_chunks, sc_stride,
                                                             n_draft_kv, kMtpMergedMaxDraftKv, 0, cs);
                        } else {
                            for (int t = 0; t < T; ++t) {
                                if (!qsa_decode_attn_slots_indirect(d.qcur_ + static_cast<size_t>(t) * NH * HD, pools_d + t,
                                                                    kv_mode, kv_fp8, d.ident_ + static_cast<size_t>(t) * use_cap,
                                                                    step_c_d + t * 4, use_cap, s, d.attn_scratch_,
                                                                    d.attn_ + static_cast<size_t>(t) * NH * HD, 1, cs)) {
                                    err = "mtp merged: indirect qsa decode attn unsupported";
                                    return false;
                                }
                                cuda::mtp_draft_kv_lse_merge_agx(d.qcur_ + static_cast<size_t>(t) * NH * HD,
                                                                 st.draft_kv_k, st.draft_kv_v,
                                                                 d.attn_scratch_, step_c_d + t * 4,
                                                                 d.attn_ + static_cast<size_t>(t) * NH * HD,
                                                                 1, static_cast<int>(NH), static_cast<int>(NKV),
                                                                 static_cast<int>(HD), n_chunks, 0ll,
                                                                 n_draft_kv, kMtpMergedMaxDraftKv, t, cs);
                            }
                        }
                    } else {
                        QsaAttnSlotPools sp{};
                        for (int t = 0; t < T; ++t) sp.p[t] = strata::core::qsa_attn_pools(*states[t]);
                        const bool fused_attn = (d.bm_attn_scratch_ != nullptr && d.bm_attn_cap_ >= use_cap) &&
                                                qsa_decode_attn_slots(d.qcur_, sp, d.ident_, step_c_d, use_cap, s,
                                                                      d.bm_attn_scratch_, d.attn_, T, cs);
                        if (fused_attn) {
                            cuda::mtp_draft_kv_lse_merge_agx(d.qcur_, st.draft_kv_k, st.draft_kv_v,
                                                             d.bm_attn_scratch_, step_c_d, d.attn_,
                                                             T, static_cast<int>(NH), static_cast<int>(NKV),
                                                             static_cast<int>(HD), n_chunks, sc_stride,
                                                             n_draft_kv, kMtpMergedMaxDraftKv, 0, cs);
                        } else {
                            for (int t = 0; t < T; ++t) {
                                qsa_decode_attn_batch(d.qcur_ + static_cast<size_t>(t) * NH * HD, sp.p[t],
                                                      d.ident_ + static_cast<size_t>(t) * use_cap,
                                                      step_c_d + t * 4, use_cap, s, d.attn_scratch_,
                                                      d.attn_ + static_cast<size_t>(t) * NH * HD, 1, cs);
                                cuda::mtp_draft_kv_lse_merge_agx(d.qcur_ + static_cast<size_t>(t) * NH * HD,
                                                                 st.draft_kv_k, st.draft_kv_v,
                                                                 d.attn_scratch_, step_c_d + t * 4,
                                                                 d.attn_ + static_cast<size_t>(t) * NH * HD,
                                                                 1, static_cast<int>(NH), static_cast<int>(NKV),
                                                                 static_cast<int>(HD), n_chunks, 0ll,
                                                                 n_draft_kv, kMtpMergedMaxDraftKv, t, cs);
                            }
                        }
                    }
                } else {
                    // n_draft_kv == 0 (first draft step d_1): committed KV attention only (no overlay merge needed).
                    if (pools_d != nullptr) {
                        const bool fused_ind = (d.bm_attn_scratch_ != nullptr && d.bm_attn_cap_ >= use_cap) &&
                                               qsa_decode_attn_slots_indirect(d.qcur_, pools_d, kv_mode, kv_fp8, d.ident_,
                                                                              step_c_d, use_cap, s, d.bm_attn_scratch_,
                                                                              d.attn_, T, cs);
                        if (!fused_ind) {
                            for (int t = 0; t < T; ++t) {
                                if (!qsa_decode_attn_slots_indirect(d.qcur_ + static_cast<size_t>(t) * NH * HD, pools_d + t,
                                                                    kv_mode, kv_fp8, d.ident_ + static_cast<size_t>(t) * use_cap,
                                                                    step_c_d + t * 4, use_cap, s, d.attn_scratch_,
                                                                    d.attn_ + static_cast<size_t>(t) * NH * HD, 1, cs)) {
                                    err = "mtp merged: indirect qsa decode attn unsupported";
                                    return false;
                                }
                            }
                        }
                    } else {
                        QsaAttnSlotPools sp{};
                        for (int t = 0; t < T; ++t) sp.p[t] = strata::core::qsa_attn_pools(*states[t]);
                        const bool fused_attn = (d.bm_attn_scratch_ != nullptr && d.bm_attn_cap_ >= use_cap) &&
                                                qsa_decode_attn_slots(d.qcur_, sp, d.ident_, step_c_d, use_cap, s,
                                                                      d.bm_attn_scratch_, d.attn_, T, cs);
                        if (!fused_attn) {
                            for (int t = 0; t < T; ++t) {
                                qsa_decode_attn_batch(d.qcur_ + static_cast<size_t>(t) * NH * HD, sp.p[t],
                                                      d.ident_ + static_cast<size_t>(t) * use_cap,
                                                      step_c_d + t * 4, use_cap, s, d.attn_scratch_,
                                                      d.attn_ + static_cast<size_t>(t) * NH * HD, 1, cs);
                            }
                        }
                    }
                }
            }
            if (d.st_.kv_rot) fwht256_inplace_cuda(d.attn_, static_cast<int64_t>(T) * NH, cs);
            native_qsa_gate_apply(d.attn_, d.qfull_, d.attn32_, static_cast<int>(T * NH), static_cast<int>(HD), cs);
            merged_quantize_q8_1(d.attn32_, xq, static_cast<int>(NH * HD), T, cs);
            merged_mmvq(wt_o_proj, wp_o_proj, xq, d.bo_, static_cast<int>(NH * HD), static_cast<int>(N), T, cs);

            const bool qfuse_hc = qfuse_hc_env();
            bool q8_mlp = true;
            constexpr int kGrChunk = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
            for (int t0 = 0; t0 < T; t0 += kGrChunk) {
                const int nt = std::min(kGrChunk, T - t0);
                FusedGrArgs fa[kGrChunk];
                for (int k = 0; k < nt; ++k) {
                    const int t = t0 + k;
                    fa[k].R = d.R_ + static_cast<size_t>(t) * HC * N;
                    fa[k].R_out = d.R_ + static_cast<size_t>(t) * HC * N;
                    fa[k].apply = true;
                    fa[k].bo_prev = d.bo_ + static_cast<size_t>(t) * N;
                    fa[k].inj_prev = d.inj_ + static_cast<size_t>(t) * HC;
                    fa[k].w_norm = d.f32("mlp_hyper_connection.hc_norm.weight");
                    if (d.bm_q8_mdown_ && d.bm_q8_mup_) {
                        fa[k].q8_down = d.bm_q8_mdown_;
                        fa[k].q8_up = d.bm_q8_mup_;
                        if (d.bm_q8_minj_) fa[k].q8_inject = d.bm_q8_minj_;
                        else fa[k].w_inject = d.bf16("mlp_hyper_connection.block_inject_weight.weight");
                    } else {
                        fa[k].w_down = d.bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                        fa[k].w_up = d.bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                        fa[k].w_inject = d.bf16("mlp_hyper_connection.block_inject_weight.weight");
                    }
                    fa[k].eps = kMtpEps;
                    fa[k].lo = d.lo_ + static_cast<size_t>(t) * g.hc_lr;
                    fa[k].rs = d.rs_ + static_cast<size_t>(t) * HC;
                    fa[k].inject_out = d.inj2_ + static_cast<size_t>(t) * HC;
                    fa[k].mixed = d.mixed_ + static_cast<size_t>(t) * N;
                    if (qfuse_hc) fa[k].q8_mixed = xq + static_cast<size_t>(t) * (N / 32) * 36u;
                }
                if (!fused_gr_read_multi(fa, nt, d.xn_, cs)) q8_mlp = false;
            }

            NativeSharedWeights nsw;
            nsw.gate_data = d.wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
            nsw.up_data = d.wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
            nsw.down_data = d.wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
            nsw.q8_1 = xq;
            const bool need_bf16_x = !shared_expert_native_bf16_enabled();
            const bool fuse_head_gr = fuse_head_gr_env() && fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
            const bool head_mix_multi_on = head_mix_multi_env();
            const bool use_branch = shared_branch_env() && d.side_ != nullptr && d.sh_fork_ != nullptr && d.sh_join_ != nullptr;
            struct SideBranchJoinGuard {
                cudaStream_t cs = nullptr;
                cudaStream_t side = nullptr;
                cudaEvent_t join_ev = nullptr;
                bool forked = false;
                bool join_recorded = false;
                bool joined = false;
                ~SideBranchJoinGuard() noexcept {
                    if (forked && !joined && cs != nullptr && side != nullptr && join_ev != nullptr) {
                        if (!join_recorded) (void) cudaEventRecord(join_ev, side);
                        (void) cudaStreamWaitEvent(cs, join_ev, 0);
                        (void) cudaGetLastError();
                    }
                }
            } branch_guard{cs, d.side_, d.sh_join_, false, false, false};
            cudaStream_t sh_cs = cs;
            if (use_branch) {
                if (cudaEventRecord(d.sh_fork_, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(d.side_, d.sh_fork_, 0) != cudaSuccess) {
                    err = "mtp merged: shared expert fork failed";
                    return false;
                }
                branch_guard.forked = true;
                sh_cs = d.side_;
            }
            auto shared_rows = [&]() {
                if (need_bf16_x) f32_to_bf16_bulk(d.mixed_, d.bm_x_bf16_, static_cast<int64_t>(T) * N, sh_cs);
                shared_expert_multi(T, d.mixed_, d.bm_x_bf16_, nsw, d.bf16("mlp.shared_expert_gate.weight"),
                                    d.bm_sh_gate_, d.bm_sh_up_, d.bm_sh_g_, d.shared_, N, g.n_ff, sh_cs,
                                    q8_mlp ? static_cast<const void*>(xq) : nullptr, 0);
            };
            if (use_branch) {
                shared_rows();
                if (cudaEventRecord(d.sh_join_, d.side_) != cudaSuccess) {
                    err = "mtp merged: shared expert join record failed";
                    return false;
                }
                branch_guard.join_recorded = true;
            }
            if (T > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
                bf16_gemv_fp32_mmvf_multi(d.mixed_, N, d.bf16("mlp.gate.weight"), d.logits_,
                                           g.n_expert, static_cast<int>(N), static_cast<int>(g.n_expert), T, cs);
                native_router_top10_multi(d.logits_, d.ids_, d.w_, T, cs);
            }
#ifdef STRATA_Q4_OPT
            else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
                bf16_gemv_fp32_mmvf_multi(d.mixed_, N, d.bf16("mlp.gate.weight"), d.logits_,
                                           g.n_expert, static_cast<int>(N), static_cast<int>(g.n_expert), T, cs);
                native_router_topk_logits(d.logits_, d.ids_, d.w_, T, cs);
            }
#endif
            else if (K < ss.k) {
                bf16_gemv_fp32_mmvf_multi(d.mixed_, N, d.bf16("mlp.gate.weight"), d.logits_,
                                           g.n_expert, static_cast<int>(N), static_cast<int>(g.n_expert), T, cs);
                router_top10(d.logits_, T, static_cast<int>(g.n_expert), static_cast<int>(K), d.ids_, d.w_, cs);
            }
            else {
                for (int t = 0; t < T; ++t) {
                    bf16_gemv_fp32_mmvf(d.mixed_ + t * N, d.bf16("mlp.gate.weight"),
                                        d.logits_ + t * g.n_expert, static_cast<int>(N), static_cast<int>(g.n_expert), cs);
                    if (native_router_enabled() && g.n_expert == 512 && K == 10)
                        native_router_top10(d.logits_ + t * g.n_expert, d.ids_ + t * K, d.w_ + t * K, cs);
                    else
                        router_top10(d.logits_ + t * g.n_expert, 1, static_cast<int>(g.n_expert),
                                     static_cast<int>(K), d.ids_ + t * K, d.w_ + t * K, cs);
                }
            }
#if defined(STRATA_HAVE_Q4S)
            if (d.q4s_experts_) {
                moe_group_resident(d.ids_, static_cast<int>(T * K), static_cast<int>(K), d.experts_,
                                   static_cast<int64_t>(d.expert_blob_bytes_), d.grp_ptr_, d.grp_start_,
                                   d.grp_counts_, d.hit_dst_, d.hit_slot_, cs);
                q4s_fwht128(d.mixed_, d.q4s_xr_, T, static_cast<int>(N), cs);
                q4s_expert_grouped(d.grp_ptr_, d.grp_start_, d.grp_counts_, d.hit_dst_, d.hit_slot_,
                                   static_cast<int64_t>(T * K), static_cast<int64_t>(T * K), d.q4s_xr_,
                                   d.hit_scratch_, d.parts_, static_cast<int>(N), static_cast<int>(g.n_ff), cs);
            } else if (d.native_experts_) {
#else
            if (d.native_experts_) {
#endif
                moe_group_resident(d.ids_, static_cast<int>(T * K), static_cast<int>(K), d.experts_,
                                   static_cast<int64_t>(d.expert_layout_.bytes), d.grp_ptr_, d.grp_start_,
                                   d.grp_counts_, d.hit_dst_, d.hit_slot_, cs);
                merged_quantize_q8_1(d.mixed_, d.hit_xq_, static_cast<int>(N), T, cs);
                native_expert_grouped(d.expert_layout_, d.grp_ptr_, d.grp_start_, d.grp_counts_,
                                      d.hit_dst_, d.hit_slot_, static_cast<int64_t>(T * K),
                                      static_cast<int64_t>(T * K), d.hit_xq_, d.hit_scratch_, d.parts_, cs);
            } else {
                moe_group_resident(d.ids_, static_cast<int>(T * K), static_cast<int>(K), d.experts_,
                                   static_cast<int64_t>(cpu::BLOB), d.grp_ptr_, d.grp_start_, d.grp_counts_,
                                   d.hit_dst_, d.hit_slot_, cs);
                quantize_q8_0_scaled(d.mixed_, d.hit_xq_, d.hit_xs_, static_cast<int64_t>(T) * N, cs);
                moe_grouped_s2_window(d.grp_ptr_, d.grp_start_, d.grp_counts_, d.hit_dst_, d.hit_slot_,
                                      static_cast<int64_t>(T * K), static_cast<int64_t>(T * K), d.hit_xq_,
                                      d.hit_xs_, d.hit_scratch_, d.parts_, cs, T);
            }
            if (use_branch) {
                if (cudaStreamWaitEvent(cs, d.sh_join_, 0) != cudaSuccess) {
                    err = "mtp merged: shared expert join wait failed";
                    return false;
                }
                branch_guard.joined = true;
            } else {
                shared_rows();
            }
            if (T > 1 && native_moe_combine_enabled()) {
                native_moe_combine_multi(d.parts_, d.w_, d.shared_, d.y_, N, K, T, cs);
            } else {
                for (int t = 0; t < T; ++t) {
                    if (native_moe_combine_enabled())
                        native_moe_combine(d.parts_ + static_cast<size_t>(t) * K * N, d.w_ + t * K,
                                           d.shared_ + t * N, d.y_ + t * N, N, K, cs);
                    else
                        moe_combine(d.parts_ + static_cast<size_t>(t) * K * N, d.w_ + t * K,
                                    d.shared_ + t * N, d.y_ + t * N, N, K, cs);
                }
            }
            if (!fuse_head_gr) {
                if (no_multi_gr_env()) {
                    for (int t = 0; t < T; ++t)
                        gr_write(d.R_ + static_cast<size_t>(t) * HC * N, d.y_ + t * N, d.inj2_ + t * HC,
                                 gs, d.R_ + static_cast<size_t>(t) * HC * N, cs);
                } else {
                    gr_write_multi(d.R_, d.y_, d.inj2_, gs, d.R_, T, cs);
                }
            }
            bool q8_head = false;
            if (fuse_head_gr) {
                q8_head = true;
                for (int t0 = 0; t0 < T; t0 += kGrChunk) {
                    const int nt = std::min(kGrChunk, T - t0);
                    FusedGrArgs fa[kGrChunk];
                    for (int k = 0; k < nt; ++k) {
                        const int t = t0 + k;
                        fa[k].R = d.R_ + static_cast<size_t>(t) * HC * N;
                        fa[k].R_out = d.R_ + static_cast<size_t>(t) * HC * N;
                        fa[k].apply = true;
                        fa[k].bo_prev = d.y_ + t * N;
                        fa[k].inj_prev = d.inj2_ + t * HC;
                        fa[k].w_norm = d.f32("hyper_connection_mixer.hc_norm.weight");
                        if (d.bm_q8_hdown_ && d.bm_q8_hup_) {
                            fa[k].q8_down = d.bm_q8_hdown_;
                            fa[k].q8_up = d.bm_q8_hup_;
                        } else {
                            fa[k].w_down = d.bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                            fa[k].w_up = d.bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                        }
                        fa[k].w_inject = nullptr;
                        fa[k].eps = kMtpEps;
                        fa[k].lo = d.lo_ + t * g.hc_lr;
                        fa[k].rs = d.rs_ + t * HC;
                        fa[k].inject_out = d.bm_dummy_inj_ + t * HC;
                        fa[k].mixed = d.sample_ + t * N;
                        if (qfuse_hc) fa[k].q8_mixed = xq + static_cast<size_t>(t) * (N / 32) * 36u;
                    }
                    if (!fused_gr_read_multi(fa, nt, d.xn_, cs)) q8_head = false;
                }
            } else if (head_mix_multi_on) {
                q8_head = true;
                for (int t0 = 0; t0 < T; t0 += kGrChunk) {
                    const int nt = std::min(kGrChunk, T - t0);
                    FusedGrArgs fa[kGrChunk];
                    for (int k = 0; k < nt; ++k) {
                        const int t = t0 + k;
                        fa[k].R = d.R_ + static_cast<size_t>(t) * HC * N;
                        fa[k].R_out = d.R_ + static_cast<size_t>(t) * HC * N;
                        fa[k].apply = false;
                        fa[k].w_norm = d.f32("hyper_connection_mixer.hc_norm.weight");
                        fa[k].w_down = d.bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                        fa[k].w_up = d.bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                        fa[k].eps = kMtpEps;
                        fa[k].lo = d.lo_ + t * g.hc_lr;
                        fa[k].rs = d.rs_ + t * HC;
                        fa[k].mixed = d.sample_ + t * N;
                        if (qfuse_hc) fa[k].q8_mixed = xq + static_cast<size_t>(t) * (N / 32) * 36u;
                    }
                    if (!fused_gr_read_multi(fa, nt, d.xn_, cs)) q8_head = false;
                }
            } else {
                for (int t = 0; t < T; ++t) {
                    gr_read(d.R_ + static_cast<size_t>(t) * HC * N, d.f32("hyper_connection_mixer.hc_norm.weight"),
                            d.bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                            d.bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, kMtpEps, gs,
                            d.own_gr_, d.sample_ + t * N, d.bm_dummy_inj_ + t * HC, cs);
                }
            }
            if (!q8_head) merged_quantize_q8_1(d.sample_, xq, static_cast<int>(N), T, cs);
            const bool sub = d.dhead_ != nullptr;
            const int64_t nv = sub ? d.n_dvocab_ : d.n_vocab_;
            merged_mmvq(sub ? d.dhead_type_ : d.head_->type(), sub ? d.dhead_ : d.head_->weights(),
                        xq, d.head_logits_, static_cast<int>(N), static_cast<int>(nv), T, cs);
            if (!any_coupled) {
                if (argmax_rows_wanted()) {
                    argmax_rows(d.head_logits_, T, static_cast<int>(nv), d.arg_scratch_, d.out_ids_, cs);
                } else {
                    SamplerParams sp_g;
                    sp_g.greedy = true;
                    sp_g.temperature = 0.0f;
                    sample_tokens(d.head_logits_, T, static_cast<int>(nv), nullptr, 0, sp_g, d.out_ids_, cs);
                }
                if (multi_block_head_ops())
                    row_top_prob_split(d.head_logits_, T, static_cast<int>(nv), d.out_ids_, d.probs_, d.top_scratch_, cs);
                else
                    row_top_prob(d.head_logits_, T, static_cast<int>(nv), d.out_ids_, d.probs_, cs);
                if (sub) map_ids(d.out_ids_, d.dvocab_, T, cs);
            } else {
                // Coupled / mixed-temperature batched sampling: 0-ULP parity vs serial chain_launch
                // using each slot's own Philox counter (`step_d_d + t*4`, cell = pos0 + a + out_step)
                // and each slot's own `dinv_` / `cparams_` / `cring_` / `cscratch_`.
                for (int t = 0; t < T; ++t) {
                    strata::core::MtpDrafter* sl = (slot_ptrs != nullptr) ? slot_ptrs[t] : nullptr;
                    float* const row_logits = d.head_logits_ + static_cast<size_t>(t) * static_cast<size_t>(nv);
                    if (sl != nullptr && sl->coupled_active_) {
                        const int32_t* const row_step_d = (step_d_d != nullptr) ? (step_d_d + t * 4) : (step_c_d + t * 4);
                        const int32_t* const sl_dvocab = sub ? (sl->dvocab_ ? sl->dvocab_ : d.dvocab_) : nullptr;
                        const int32_t* const sl_dinv = sub ? (sl->dinv_ ? sl->dinv_ : d.dinv_) : nullptr;
                        if (sl->m_q_ != nullptr) {
                            spec_draft_sample(row_logits, static_cast<int>(nv),
                                              sl_dvocab, sl_dinv, static_cast<int>(d.n_vocab_),
                                              sl->cparams_, sl->cring_, strata::core::kCoupledHistCap,
                                              out_step, row_step_d, sl->cscratch_,
                                              d.out_ids_ + t, d.probs_ + t, sl->m_q_,
                                              strata::core::spec_gate_pick(),
                                              strata::core::spec_draft_temp_scale(), cs);
                        } else {
                            coupled_draft_sample(row_logits, static_cast<int>(nv),
                                                 sl_dvocab, sl_dinv, static_cast<int>(d.n_vocab_),
                                                 sl->cparams_, sl->cring_, strata::core::kCoupledHistCap,
                                                 out_step, row_step_d, sl->cscratch_,
                                                 d.out_ids_ + t, d.probs_ + t, cs);
                        }
                    } else {
                        if (argmax_rows_wanted()) {
                            argmax_rows(row_logits, 1, static_cast<int>(nv), d.arg_scratch_, d.out_ids_ + t, cs);
                        } else {
                            SamplerParams sp_g;
                            sp_g.greedy = true;
                            sp_g.temperature = 0.0f;
                            sample_tokens(row_logits, 1, static_cast<int>(nv), nullptr, 0, sp_g, d.out_ids_ + t, cs);
                        }
                        if (multi_block_head_ops())
                            row_top_prob_split(row_logits, 1, static_cast<int>(nv), d.out_ids_ + t, d.probs_ + t, d.top_scratch_, cs);
                        else
                            row_top_prob(row_logits, 1, static_cast<int>(nv), d.out_ids_ + t, d.probs_ + t, cs);
                        if (sub) map_ids(d.out_ids_ + t, d.dvocab_, 1, cs);
                    }
                }
            }
            const size_t dev_out_off = static_cast<size_t>(out_step) * static_cast<size_t>(st.cap_slots);
            if (cudaMemcpyAsync(st.d_out_ids + dev_out_off, d.out_ids_, static_cast<size_t>(T) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(st.d_out_probs + dev_out_off, d.probs_, static_cast<size_t>(T) * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp merged: device out copy failed";
                return false;
            }
            if (write_mapped_out) {
                const int out_off = out_step * d.bm_max_t_;
                const MappedCopy out_c[2] = {{d.m_bm_out_ + out_off, d.out_ids_, T},
                                             {d.m_bm_prob_ + out_off, d.probs_, T}};
                copy_from_mapped_multi(out_c, 2, cs);
            }
        } catch (const std::exception& e) {
            err = std::string("mtp merged rest overlay: ") + e.what();
            return false;
        }
        return true;
    }

    // =============================================================================================
    // Capture ONE Static CUDA Graph for Multi-Slot Merged Catch-Up + Draft-1 (+ Optional Chained
    // Drafts d_2..d_3 via Zero-Pollution Ephemeral Draft-KV Overlay)
    // =============================================================================================
    static bool capture_merged_batch_slots(strata::core::MtpDrafter& d, MtpMergedPassState& st,
                                           const MtpBatchGraphKey& key,
                                           int n_front, int n_slots, int n_drafts,
                                           const int* slot_front_off, const int* slot_t_acc,
                                           strata::core::QsaState* const* states_acc,
                                           strata::core::MtpDrafter* const* slot_ptrs,
                                           bool any_coupled, bool write_mapped_out,
                                           int64_t sl_win, int64_t sl_cap,
                                           bool has_floor, bool indirect, bool use_host_q4_mirror,
                                           int kv_mode, bool kv_fp8,
                                           cudaGraphExec_t& out_exec, std::string& err,
                                           bool* out_cap_err = nullptr) {
        if (out_cap_err) *out_cap_err = false;
        if (st.batch_last_hit >= 0 && st.batch_last_hit < st.batch_cache_n) {
            auto& ce = st.batch_cache[static_cast<size_t>(st.batch_last_hit)];
            if (ce.key == key && ce.exec != nullptr) {
                ce.used = ++st.batch_tick;
                out_exec = ce.exec;
                return true;
            }
        }
        for (int i = 0; i < st.batch_cache_n; ++i) {
            auto& ce = st.batch_cache[static_cast<size_t>(i)];
            if (ce.key == key && ce.exec != nullptr) {
                ce.used = ++st.batch_tick;
                st.batch_last_hit = i;
                out_exec = ce.exec;
                return true;
            }
        }
        if (st.batch_cache_n >= static_cast<int>(kMtpMergedGraphLimit)) {
            int victim = 0;
            for (int i = 1; i < st.batch_cache_n; ++i) {
                if (st.batch_cache[static_cast<size_t>(i)].used <
                    st.batch_cache[static_cast<size_t>(victim)].used) {
                    victim = i;
                }
            }
            if (d.cs_) (void) cudaStreamSynchronize(d.cs_);
            if (st.batch_cache[static_cast<size_t>(victim)].exec != nullptr) {
                (void) cudaGraphExecDestroy(st.batch_cache[static_cast<size_t>(victim)].exec);
            }
            --st.batch_cache_n;
            if (victim != st.batch_cache_n) {
                st.batch_cache[static_cast<size_t>(victim)] =
                    st.batch_cache[static_cast<size_t>(st.batch_cache_n)];
            }
            st.batch_cache[static_cast<size_t>(st.batch_cache_n)] = {};
            st.batch_last_hit = -1;
        }

        using namespace strata::kernels;
        const strata::core::ModelGeometry& g = *d.g_;
        const int64_t N = g.n_embd, HC = g.hc, HCN = HC * N;
        const int q8_row_bytes = static_cast<int>(N / 32) * 36;
        uint8_t* const rest_xq = d.bm_xq_ ? d.bm_xq_ : d.xq_;

        cudaStreamCaptureStatus cur_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(d.cs_, &cur_st) != cudaSuccess || cur_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            if (out_cap_err) *out_cap_err = true;
            err = "mtp merged: stream already capturing";
            return false;
        }
        if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
            const cudaError_t sync_ce = cudaGetLastError();
#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
            if (out_cap_err) *out_cap_err = cuda_is_capture_error(sync_ce, d.cs_);
#endif
            err = std::string("mtp merged: pre-capture sync: ") + cudaGetErrorString(sync_ce);
            return false;
        }
        if (cudaStreamBeginCapture(d.cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            if (out_cap_err) *out_cap_err = true;
            err = "mtp merged: begin batch graph capture failed";
            return false;
        }

        bool ok = false;
        {
        const ScopedCaptureRelaxed relax_guard;
        // Batch staging (`st.d_f_*`, `st.d_acc_*`, `st.d_steps[*]`) is uploaded on `d.cs_`
        // from the 8-slot pinned `h_batch_stage_ring` right before `cudaGraphLaunch` (0 CPU-GPU
        // staging race -> zero `cudaEventSynchronize(prev_ev)` on overlapping pool launches).
        if (any_coupled && slot_ptrs != nullptr) {
            for (int i = 0; i < n_slots; ++i) {
                strata::core::MtpDrafter* sl = slot_ptrs[i];
                if (sl != nullptr && sl->coupled_active_) {
                    coupled_draft_stage(sl->m_cparams_, sl->m_chist_, sl->cparams_, sl->cring_,
                                        strata::core::kCoupledHistCap, d.cs_);
                }
            }
        }

        // 1. Gather all `n_front` accepted residual rows in 1 launch (ZERO serial cudaMemcpyAsync loops)
        gather_rows_indirect_f32(st.d_f_R_src, st.Rin, n_front, HCN, d.cs_);

        // 2. ONE MERGED FRONT PASS for ALL accepted catch-up + final accepted rows `[0 .. keep_i - 1]`!
        ok = record_front_merged(d, st, n_front, st.d_f_tok, st.d_f_step, st.d_f_pos, st.d_f_pos_kv,
                                 st.Rin, /*write_committed_kv=*/true, /*ephemeral_draft_step=*/-1,
                                 n_slots, slot_front_off, slot_t_acc, states_acc,
                                 indirect ? st.d_f_pools : nullptr, /*use_q8_hc_bm=*/true, d.cs_, err,
                                 (indirect && use_host_q4_mirror) ? st.d_f_host_q4 : nullptr);

        // 3. Compact ONLY the `n_slots` final-accepted rows `(h_{T_acc-1}, t_{T_acc})` into rest buffers.
        if (ok) {
            cuda::mtp_compact_accepted_rows_agx(st.d_acc_idx, n_slots,
                                                st.R, st.inj, st.mixed, st.xq,
                                                d.R_, d.inj_, d.mixed_, rest_xq,
                                                static_cast<int>(HCN), static_cast<int>(HC),
                                                static_cast<int>(N), q8_row_bytes, d.cs_);
        }

        // 4. First draft step (d = 0 -> d_1) via unified overlay rest pass (handles greedy, coupled, AND device out)
        if (ok) {
            ok = record_rest_slots_overlay(d, st, n_slots, st.d_steps[0].d_step, st.d_steps[0].d_step,
                                           st.d_steps[0].d_pos,
                                           states_acc, slot_ptrs, any_coupled, d.cs_, err,
                                           sl_win, sl_cap, /*out_step=*/0, /*n_draft_kv=*/0,
                                           has_floor ? st.d_acc_floor : nullptr,
                                           indirect ? st.d_acc_pools : nullptr, kv_mode, kv_fp8,
                                           write_mapped_out);
        }

        // 5. Chained draft steps (d = 1 .. n_drafts - 1 -> d_2 .. d_5) with ZERO committed KV writes.
        for (int ds = 1; ok && ds < n_drafts; ++ds) {
            if (cudaMemcpyAsync(st.d_d_tok, d.out_ids_, static_cast<size_t>(n_slots) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                cudaMemcpyAsync(st.Rin, d.R_, static_cast<size_t>(n_slots) * static_cast<size_t>(HCN) * sizeof(float),
                                cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess) {
                err = std::string("mtp merged: chain step D2D failed: ") + cudaGetErrorString(cudaGetLastError());
                ok = false;
                break;
            }
            const auto& dm = st.d_steps[static_cast<size_t>(ds)];
            const int32_t* ps_d = dm.d_pos;
            const int32_t* pskv_d = dm.d_pos_kv;
            int32_t* st_c_d = dm.c_step;
            const int32_t* st_d_d = dm.d_step;
            ok = record_front_merged(d, st, n_slots, st.d_d_tok, nullptr, ps_d, pskv_d, st.Rin,
                                     /*write_committed_kv=*/false, /*ephemeral_draft_step=*/ds - 1,
                                     n_slots, nullptr, nullptr, states_acc, nullptr,
                                     /*use_q8_hc_bm=*/true, d.cs_, err);
            if (ok) {
                // Copy [0..n_slots-1] front outputs into d.{R_, inj_, mixed_, rest_xq} for rest pass
                if (cudaMemcpyAsync(d.R_, st.R, static_cast<size_t>(n_slots) * static_cast<size_t>(HCN) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                    cudaMemcpyAsync(d.inj_, st.inj, static_cast<size_t>(n_slots) * static_cast<size_t>(HC) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                    cudaMemcpyAsync(d.mixed_, st.mixed, static_cast<size_t>(n_slots) * static_cast<size_t>(N) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                    cudaMemcpyAsync(rest_xq, st.xq, static_cast<size_t>(n_slots) * static_cast<size_t>(q8_row_bytes),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess) {
                    err = std::string("mtp merged: chain front->rest copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    ok = false;
                    break;
                }
                ok = record_rest_slots_overlay(d, st, n_slots, st_c_d, st_d_d, ps_d, states_acc, slot_ptrs,
                                               any_coupled, d.cs_, err,
                                               sl_win, sl_cap, /*out_step=*/ds, /*n_draft_kv=*/ds,
                                               has_floor ? st.d_acc_floor : nullptr,
                                               indirect ? st.d_acc_pools : nullptr, kv_mode, kv_fp8,
                                               write_mapped_out);
            }
        }
        }

        cudaGraphExec_t exec = nullptr;
        if (!finish_merged_capture(d.cs_, ok, exec, "merged batch slots", err, out_cap_err)) return false;
        const int slot = st.batch_cache_n++;
        st.batch_cache[static_cast<size_t>(slot)] = {key, exec, ++st.batch_tick};
        st.batch_last_hit = slot;
        out_exec = exec;
        return true;
    }

    // =============================================================================================
    // Multi-Slot Entry Points (`MtpDrafter::draft_slots` sync + Async WideLaunchBundle)
    // =============================================================================================
    static bool any_slot_coupled(const strata::core::MtpDrafter::BatchSlotDraft* items, int n_items) noexcept {
        if (items == nullptr) return false;
        for (int i = 0; i < n_items; ++i) {
            if (items[i].slot != nullptr && items[i].slot->coupled_active_) return true;
        }
        return false;
    }

    static int try_draft_slots_core(strata::core::MtpDrafter& d,
                                    const strata::core::MtpDrafter::BatchSlotDraft* items,
                                    int n_items, std::string& err, int n_drafts,
                                    bool async_mode,
                                    void* wait_ev, void* done_ev,
                                    int32_t* pinned_out_drafts, float* pinned_out_probs,
                                    int* out_rank_for_item, int* out_stride_ptr,
                                    bool skip_can_draft_check = false) {
        // Strict C1 guard: solo n_items < 2 ALWAYS declines so C1 stays on zero-overhead direct chain_launch.
        if (items == nullptr || n_items < 2 || n_drafts < 1 || n_drafts > 5) return -1;
        if (catchup_all_env() || strata::core::MtpDrafter::top2_env()) return -1;
        // Coupled/spec-prob buffer bounds guard: fail closed if any coupled slot lacks staging
        // or its `cring_`/`m_q_` allocation (`max_t_`) cannot hold all `n_drafts` outputs safely.
        for (int i = 0; i < n_items; ++i) {
            const strata::core::MtpDrafter* sl = items[i].slot;
            if (sl == nullptr) return -1;
            if (sl->coupled_active_ &&
                (sl->cparams_ == nullptr || sl->cring_ == nullptr || sl->cscratch_ == nullptr ||
                 sl->max_t_ < n_drafts)) {
                return -1;
            }
        }
        if (async_mode && (done_ev == nullptr || pinned_out_drafts == nullptr ||
                           pinned_out_probs == nullptr || out_rank_for_item == nullptr || out_stride_ptr == nullptr)) {
            return -1;
        }

        const strata::core::OnDevice on_d(d.device_);
        if (async_mode) {
            if (!d.decode_ready(err)) return 0;
            if (!skip_can_draft_check && !d.can_draft_slots(items, n_items, n_drafts)) return -1;
            if (!d.drain_pending(err)) return 0;
            if (!d.ensure_batch_mtp_buffers(err, items[0].slot->cap_)) return 0;
        }

        const int64_t NH = d.g_->n_head;
        const int64_t NKV = d.g_->n_head_kv;
        const int64_t HCN = d.g_->hc * d.g_->n_embd;
        const int M = d.bm_max_t_;
        const int xq_cap = (d.bm_xq_ != nullptr) ? M : std::max(8, d.max_t_);
        const int max_rest = mtp_merged_max_rest_slots(
            std::min(M, xq_cap), strata::kernels::kWindowMaxT, static_cast<int>(d.ss_->k));
        if (max_rest < 2) return -1;

        MtpMergedPassState* st = ensure_state(d, kMtpMergedMaxFrontT, std::max(max_rest, kMtpMergedMaxSlots), err);
        if (st == nullptr) return 0;

        // Canonicalize slot order with ZERO heap allocation for n_items <= 64.
        constexpr int kStackItems = 64;
        int order_stack[kStackItems];
        int keeps_stack[kStackItems];
        MtpMergedChunkSlice slices_stack[kStackItems];
        std::vector<int> order_heap;
        std::vector<int> keeps_heap;
        std::vector<MtpMergedChunkSlice> slices_heap;
        int* order_ptr = order_stack;
        int* keeps_ptr = keeps_stack;
        MtpMergedChunkSlice* slices_ptr = slices_stack;
        if (n_items > kStackItems) {
            order_heap.resize(static_cast<size_t>(n_items));
            keeps_heap.resize(static_cast<size_t>(n_items));
            slices_heap.resize(static_cast<size_t>(n_items));
            order_ptr = order_heap.data();
            keeps_ptr = keeps_heap.data();
            slices_ptr = slices_heap.data();
        }
        for (int i = 0; i < n_items; ++i) order_ptr[i] = i;
        std::sort(order_ptr, order_ptr + n_items, [&](int a, int b) { return items[a].slot < items[b].slot; });

        for (int i = 0; i < n_items; ++i) keeps_ptr[i] = items[order_ptr[i]].keep;
        const int n_slices = partition_merged_chunks_into(
            keeps_ptr, n_items, max_rest, slices_ptr, n_items, st->cap_front);
        if (n_slices <= 0) return -1;
        // Async single-launch mode requires a single slice (covers all real groups <= 6 slots x keep <= 5 = 30 <= 32).
        if (async_mode && n_slices > 1) return -1;

        const bool fast_stage = mtp_fast_stage_enabled_agx();
        const bool native_rope_on = strata::kernels::native_rope_enabled();
        const int64_t sl_win = items[0].slot->window_;
        const int64_t sl_cap = items[0].slot->cap_;
        static const bool split_attn_on = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const int S = st->cap_slots;
        const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());

        for (int si = 0; si < n_slices; ++si) {
            const MtpMergedChunkSlice& slc = slices_ptr[si];
            const int base = slc.base;
            const int chunk = slc.count;
            strata::core::QsaState* states_acc[kMtpMergedMaxSlots]{};
            strata::core::MtpDrafter* slot_ptrs[kMtpMergedMaxSlots]{};
            uintptr_t state_ptrs_u[kMtpMergedMaxSlots]{};
            uintptr_t slot_tagged_u[kMtpMergedMaxSlots]{};
            int slot_front_off[kMtpMergedMaxSlots]{};
            int slot_t_acc[kMtpMergedMaxSlots]{};
            bool any_host_spill = false;
            bool all_q4_host_indirect_ok = true;
            bool any_kv_hybrid = false;
            bool all_same_kv = true;
            bool kv_fp8 = false;
            bool any_kv_fp8 = false;
            bool has_floor = false;
            bool any_coupled = false;

            int front_cursor = 0;
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order_ptr[base + i]];
                strata::core::QsaState* st_i = &it.slot->kv_state_rw();
                states_acc[i] = st_i;
                slot_ptrs[i] = it.slot;
                state_ptrs_u[i] = reinterpret_cast<uintptr_t>(st_i);
                const uint64_t cp_tag = (it.slot->coupled_active_ ? 1ull : 0ull) |
                                        (it.slot->m_q_ != nullptr ? 2ull : 0ull);
                slot_tagged_u[i] = reinterpret_cast<uintptr_t>(it.slot) ^ static_cast<uintptr_t>(cp_tag);
                slot_front_off[i] = front_cursor;
                slot_t_acc[i] = it.keep;
                front_cursor += it.keep;
                if (it.slot->coupled_active_) any_coupled = true;
                if (st_i->host.k_pool != nullptr || st_i->host.k_q != nullptr || st_i->host.k_q4 != nullptr)
                    any_host_spill = true;
                if (st_i->kv_hybrid) any_kv_hybrid = true;
                const bool fp8_i = strata::kernels::qsa_pools_fp8(strata::core::qsa_attn_pools(*st_i));
                any_kv_fp8 |= fp8_i;
                if (!mtp_slot_q4_indirect_host_ok_agx(
                        st_i->kv_mode, st_i->host.k_q4, st_i->host.v_q4,
                        st_i->host_device_base, st_i->host_cpu_base,
                        st_i->kv_q4, st_i->kv_int8, fp8_i, st_i->kv_hybrid)) {
                    all_q4_host_indirect_ok = false;
                }
                if (i == 0) {
                    kv_fp8 = fp8_i;
                } else if (st_i->kv_q4 != states_acc[0]->kv_q4 || st_i->kv_int8 != states_acc[0]->kv_int8 ||
                           st_i->kv_rot != states_acc[0]->kv_rot || fp8_i != kv_fp8) {
                    all_same_kv = false;
                }
                if (it.slot->cell_floor() > 0) has_floor = true;
            }
            const int n_front = front_cursor;
            const int kv_mode = strata::core::mtp_indirect::attn_kv_mode_of(states_acc[0]->kv_q4, states_acc[0]->kv_int8);
            const uint32_t kv_tag = strata::core::mtp_indirect::kv_mode_tag(
                states_acc[0]->kv_q4, states_acc[0]->kv_int8, kv_fp8, states_acc[0]->kv_rot);

            // Under STRATA_MTP_FAST_STAGE=1, decouple `front_kv_indirect` from `any_coupled` AND
            // eagerly-pinned MTP `kv_mode==2` host mirrors via the per-slot Xid-31-proof guard
            // (NEVER process-global `!qsa_kv_host_lazy()`!).
            const bool eff_host_spill = any_host_spill && !(fast_stage && all_q4_host_indirect_ok);
            const bool front_kv_indirect =
                (fast_stage || !any_coupled) &&
                strata::core::mtp_indirect::can_use_indirect_pools(
                    /*mode=*/1, /*buffers_ready=*/true, eff_host_spill, any_kv_hybrid, all_same_kv,
                    native_rope_on, split_attn_on, d.bm_indirect_disabled_, any_kv_fp8);
            const bool use_host_q4_mirror = front_kv_indirect && fast_stage && d.st_.kv_q4;

            // Strictly committed prefix SharedKvPool write preparation (ZERO speculative draft pages)
            const Clock::time_point t0 = Clock::now();
            int64_t chunk_need = 0;
            strata::core::SharedKvArena* chunk_arena = nullptr;
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order_ptr[base + i]];
                const strata::core::QsaState& st_i = *states_acc[i];
                if (st_i.shared_kv && st_i.shared_kv->arena) {
                    chunk_arena = st_i.shared_kv->arena.get();
                    const int64_t est = strata::core::shared_kv_estimate_write_pages(*st_i.shared_kv, it.pos0, it.keep);
                    if (est < 0) { err = "shared_kv_pool: invalid merged MTP write range"; return 0; }
                    chunk_need += est;
                }
            }
            if (chunk_arena != nullptr && chunk_need > chunk_arena->free_pages()) {
                err = "shared_kv_pool: out of physical pages (merged MTP needs " + std::to_string(chunk_need) +
                      ", " + std::to_string(chunk_arena->free_pages()) + " free)";
                return 0;
            }
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order_ptr[base + i]];
                strata::core::QsaState& st_i = *states_acc[i];
                if (st_i.shared_kv &&
                    !strata::core::shared_kv_prepare_write(*st_i.shared_kv, it.pos0, it.keep, d.cs_, err)) {
                    (void) cudaStreamSynchronize(d.cs_);
                    return 0;
                }
            }

            // Build zero-alloc graph key & capture/lookup ONE static CUDA Graph for the entire round.
            const bool write_mapped_out = !async_mode;
            const MtpBatchGraphKey gkey = mtp_make_batch_graph_key_agx(
                front_kv_indirect, any_coupled, n_front, chunk, n_drafts,
                kv_tag, has_floor, write_mapped_out, sl_win, sl_cap,
                state_ptrs_u, slot_t_acc, slot_tagged_u);

            cudaGraphExec_t exec = nullptr;
            bool cap_err = false;
            if (!capture_merged_batch_slots(d, *st, gkey, n_front, chunk, n_drafts,
                                            slot_front_off, slot_t_acc, states_acc, slot_ptrs,
                                            any_coupled, write_mapped_out,
                                            sl_win, sl_cap, has_floor, front_kv_indirect, use_host_q4_mirror,
                                            kv_mode, kv_fp8, exec, err, &cap_err)) {
                const bool cap_fb = !is_mtp_fatal_hw_or_oom_error_agx(err) &&
                                    (cap_err || is_mtp_capture_fallback_error_agx(err));
                if (cap_fb) {
                    static std::atomic<bool> s_warned_batch_cap_fb{false};
                    if (!s_warned_batch_cap_fb.exchange(true, std::memory_order_relaxed)) {
                        std::fprintf(stderr,
                                     "[strata-agx] mtp merged batch capture declined (%s); "
                                     "falling back cleanly to per-slot draft\n",
                                     err.c_str());
                    }
                    err.clear();
                    return async_mode ? -2 : -1;
                }
                return 0;
            }

            // Populate an idle pinned ring slot (strictly accepted rows [0 .. keep - 1], 0 rejected rows)
            // and upload via one stream-ordered contiguous `[0 .. active_stage_bytes)` H2D copy BEFORE
            // `wait_ev` / `cudaGraphLaunch` so overlapping launches never race or block on `prev_ev`.
            const int stage_slot = st->acquire_batch_stage_slot();
            const MtpMergedPassState::BatchStagePtrs& sp = st->h_batch_stage[static_cast<size_t>(stage_slot)];
            int32_t* const f_pos_dst = (fast_stage && native_rope_on) ? nullptr : sp.f_pos;
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order_ptr[base + i]];
                const int off = slot_front_off[i];
                const strata::kernels::QsaAttnPools pool_i = strata::core::qsa_attn_pools(*states_acc[i]);
                const MtpIndirectHostQ4 host_q4_i =
                    (states_acc[i]->host.k_q4 != nullptr)
                        ? MtpIndirectHostQ4{states_acc[i]->host.k_q4, states_acc[i]->host.v_q4}
                        : MtpIndirectHostQ4{nullptr, nullptr};
                for (int k = 0; k < it.keep; ++k) {
                    const int r = off + k;
                    sp.f_tok[r] = it.tokens[k];
                    put_step_row(sp.f_step, f_pos_dst, sp.f_pos_kv, r, it.pos0 + k, NH, NKV);
                    sp.f_R_src[r] = it.R_rows + static_cast<size_t>(k) * HCN;
                    if (front_kv_indirect) {
                        sp.f_pools[r] = pool_i;
                        if (use_host_q4_mirror) sp.f_host_q4[r] = host_q4_i;
                    }
                }
                const int a = it.keep - 1;
                sp.acc_idx[i] = off + a;
                sp.acc_floor[i] = static_cast<int32_t>(std::min<int64_t>(it.slot->cell_floor(), 0x7fffffff));
                if (front_kv_indirect) sp.acc_pools[i] = pool_i;
                // Draft step 0 (committed cell pos0 + a) & chained steps 1..n_drafts-1 (pos0 + a + ds)
                for (int ds = 0; ds < n_drafts; ++ds) {
                    const auto& dm = sp.steps[static_cast<size_t>(ds)];
                    put_step_row(dm.d_step, dm.d_pos, dm.d_pos_kv, i,
                                 strata::core::coupled_draft_cell(it.pos0, a, ds), NH, NKV);
                    // Committed read-only KV step for overlay attention (ALWAYS cell pos0 + a, n_kv = pos0 + keep)
                    put_step_row(dm.c_step, nullptr, nullptr, i, it.pos0 + a, NH, NKV);
                }
            }
            const uint8_t* const h_stage_src =
                st->h_batch_stage_ring + static_cast<size_t>(stage_slot) * static_cast<size_t>(st->batch_stage_bytes);
            const size_t active_stage_bytes = static_cast<size_t>(
                st->batch_stage_layout.active_bytes(n_drafts, fast_stage, native_rope_on, kMergedStepMaxJ));
            if (cudaMemcpyAsync(st->d_stage_begin, h_stage_src, active_stage_bytes,
                                cudaMemcpyHostToDevice, d.cs_) != cudaSuccess ||
                cudaEventRecord(st->batch_stage_ev[static_cast<size_t>(stage_slot)], d.cs_) != cudaSuccess) {
                err = std::string("mtp merged batch stage H2D: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            st->batch_stage_ev_rec[static_cast<size_t>(stage_slot)] = 1;

            if (async_mode && wait_ev != nullptr) {
                if (cudaStreamWaitEvent(d.cs_, static_cast<cudaEvent_t>(wait_ev), 0) != cudaSuccess) {
                    err = std::string("mtp wide async wait: ") + cudaGetErrorString(cudaGetLastError());
                    return 0;
                }
            }

            if (env().mtp_reuse_qsa_index && st->d_qsa_sel_slots != nullptr) {
                for (int i = 0; i < chunk; ++i) {
                    const auto& it = items[order_ptr[base + i]];
                    int32_t* dst_sel = st->d_qsa_sel_slots + static_cast<size_t>(i) * cuda::kMtpQsaReuseTotalInts;
                    cudaError_t qce = cudaSuccess;
                    if (it.slot->qsa_sel_row_ != nullptr && it.slot->qsa_sel_cap_ > 0) {
                        const int cp_n = std::min(it.slot->qsa_sel_cap_, 2051);
                        qce = cudaMemcpyAsync(dst_sel, it.slot->qsa_sel_row_, static_cast<size_t>(cp_n) * sizeof(int32_t),
                                              cudaMemcpyDeviceToDevice, d.cs_);
                        if (qce == cudaSuccess && cp_n < cuda::kMtpQsaReuseHalfInts) {
                            qce = cudaMemsetAsync(dst_sel + cp_n, 0xff,
                                                  static_cast<size_t>(cuda::kMtpQsaReuseHalfInts - cp_n) * sizeof(int32_t),
                                                  d.cs_);
                        }
                        if (qce == cudaSuccess) {
                            qce = cudaMemsetAsync(dst_sel + cuda::kMtpQsaReuseCountIdx, 0xff, sizeof(int32_t), d.cs_);
                        }
                    } else {
                        qce = cudaMemsetAsync(dst_sel, 0xff,
                                              static_cast<size_t>(cuda::kMtpQsaReuseTotalInts) * sizeof(int32_t),
                                              d.cs_);
                    }
                    if (qce != cudaSuccess) {
                        err = std::string("mtp merged qsa_sel stage failed: ") + cudaGetErrorString(qce);
                        (void) cudaGetLastError();
                        return 0;
                    }
                }
            }
            if (any_coupled) std::atomic_thread_fence(std::memory_order_seq_cst);

            if (cudaGraphLaunch(exec, d.cs_) != cudaSuccess) {
                err = std::string("mtp merged batch launch: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }

            if (async_mode) {
                // ZERO blocking cudaStreamSynchronize. Copy device outputs asynchronously into caller's
                // per-group pinned host buffer (1 contiguous D2H when packed) and record `done_ev`.
                const size_t n_out_bytes = static_cast<size_t>(n_drafts) * static_cast<size_t>(S) * sizeof(int32_t);
                const size_t out_block_bytes =
                    static_cast<size_t>(kMergedStepMaxJ) * static_cast<size_t>(S) * sizeof(int32_t);
                const bool packed_d2h =
                    fast_stage &&
                    (reinterpret_cast<const uint8_t*>(st->d_out_probs) ==
                     reinterpret_cast<const uint8_t*>(st->d_out_ids) + out_block_bytes) &&
                    (reinterpret_cast<const uint8_t*>(pinned_out_probs) ==
                     reinterpret_cast<const uint8_t*>(pinned_out_drafts) + out_block_bytes);
                const bool d2h_ok = packed_d2h
                    ? (cudaMemcpyAsync(pinned_out_drafts, st->d_out_ids,
                                       out_block_bytes + n_out_bytes,
                                       cudaMemcpyDeviceToHost, d.cs_) == cudaSuccess)
                    : (cudaMemcpyAsync(pinned_out_drafts, st->d_out_ids, n_out_bytes,
                                       cudaMemcpyDeviceToHost, d.cs_) == cudaSuccess &&
                       cudaMemcpyAsync(pinned_out_probs, st->d_out_probs, n_out_bytes,
                                       cudaMemcpyDeviceToHost, d.cs_) == cudaSuccess);
                if (!d2h_ok ||
                    cudaEventRecord(static_cast<cudaEvent_t>(done_ev), d.cs_) != cudaSuccess) {
                    err = std::string("mtp wide async D2H/event: ") + cudaGetErrorString(cudaGetLastError());
                    return 0;
                }
                (void) cudaStreamQuery(d.cs_);
                for (int i = 0; i < chunk; ++i) {
                    const int orig_idx = order_ptr[base + i];
                    out_rank_for_item[orig_idx] = i;
                    ++items[orig_idx].slot->rounds;
                }
                *out_stride_ptr = S;
                return 1;
            }

            (void) cudaStreamQuery(d.cs_);

            // Overlap per-slot PLE prefetch while GPU runs the single merged graph
            int32_t ple_prev[kMtpMergedMaxSlots][2]{};
            strata::core::SessionState* ple_ss_arr[kMtpMergedMaxSlots]{};
            auto prefetch_slot_ple = [&](int i, int32_t tok) {
                strata::core::SessionState* pss = ple_ss_arr[i];
                if (pss == nullptr || tok < 0) return;
                uint32_t rows16[strata::kernels::PLE_N_HEADS];
                strata::kernels::ngram_rows(&tok, ple_prev[i], 1, pss->ple.consts, rows16);
                ple_prev[i][0] = ple_prev[i][1];
                ple_prev[i][1] = tok;
                pss->ple.table->prefetch_rows(rows16);
            };
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order_ptr[base + i]];
                strata::core::SessionState* pss = it.slot->ple_session();
                if (pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr) {
                    ple_ss_arr[i] = pss;
                    ple_prev[i][0] = pss->ple_prev[0];
                    ple_prev[i][1] = pss->ple_prev[1];
                    prefetch_slot_ple(i, it.tokens[it.keep - 1]);
                }
            }

            strata::core::progress_at("mtp merged batch draft: waiting for the GPU");
            if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
                err = std::string("mtp merged batch sync: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            strata_load_fence();
            const double chunk_ms = ms_since(t0);
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order_ptr[base + i]];
                for (int ds = 0; ds < n_drafts; ++ds) {
                    const int32_t dd = reinterpret_cast<const volatile int32_t*>(d.h_bm_out_)[ds * M + i];
                    const float pp = reinterpret_cast<const volatile float*>(d.h_bm_prob_)[ds * M + i];
                    it.out_drafts[ds] = dd;
                    if (it.out_prob != nullptr) it.out_prob[ds] = pp;
                    prefetch_slot_ple(i, dd);
                }
                for (int j = n_drafts; j < it.slot->max_t_ - 1; ++j) it.out_drafts[j] = 0;
                it.slot->ms_draft += chunk_ms / static_cast<double>(chunk);
                ++it.slot->rounds;
            }
        }
        return 1;
    }

    static int try_draft_slots(strata::core::MtpDrafter& d,
                               const strata::core::MtpDrafter::BatchSlotDraft* items,
                               int n_items, std::string& err, int n_drafts) {
        return try_draft_slots_core(d, items, n_items, err, n_drafts,
                                    /*async_mode=*/false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }

    // =============================================================================================
    // Single-Slot Rest Pass With Ephemeral Draft-KV LSE Overlay (j >= 1, Greedy & Coupled/Prob)
    // =============================================================================================
    static bool record_rest_single_overlay(strata::core::MtpDrafter& d, MtpMergedPassState& st,
                                           int j, bool coupled, int tier,
                                           int32_t* step_c_d, const int32_t* step_d_d,
                                           const int32_t* pos_d, cudaStream_t cs, std::string& err) {
        using namespace strata::kernels;
        if (!d.decode_ready(err)) return false;
        const strata::core::ModelGeometry& g = *d.g_;
        const strata::core::SessionState& ss = *d.ss_;
        const int T = 1;
        const int64_t N = g.n_embd, HC = g.hc, K = mtp_top_k_eff_agx(ss.k), NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
        const QsaShapes s = strata::core::qsa_shapes(g);
        const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
        int wt_q_proj = 0, wt_o_proj = 0;
        const void* wp_q_proj = d.wq("self_attn.q_proj.weight", wt_q_proj);
        const void* wp_o_proj = d.wq("self_attn.o_proj.weight", wt_o_proj);
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable(static_cast<int>(HD), static_cast<int>(s.n_rot));
        const int n_chunks = static_cast<int>((d.cap_ + 63) / 64);
        try {
            native_mmvq(wt_q_proj, wp_q_proj, d.xq_, d.qfull_, static_cast<int>(N), static_cast<int>(NH * 2 * HD), T, cs);
            if (fuse_nr) {
                native_qsa_rms_norm_rope(d.qfull_, static_cast<int>(2 * HD), d.f32("self_attn.q_norm.weight"),
                                         d.qcur_, static_cast<int>(NH), static_cast<int>(HD),
                                         static_cast<int>(s.n_rot), kMtpEps, rope_scaling(), pos_d, cs);
            } else {
                if (cudaMemcpy2DAsync(d.qcur_, static_cast<size_t>(HD) * 4u, d.qfull_, static_cast<size_t>(HD) * 8u,
                                      static_cast<size_t>(HD) * 4u, static_cast<size_t>(NH),
                                      cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "mtp merged single: q split failed";
                    return false;
                }
                d.norm_rope(d.qcur_, d.f32("self_attn.q_norm.weight"), static_cast<int>(NH), static_cast<int>(HD), pos_d, cs);
            }
            if (d.st_.kv_rot) fwht256_inplace_cuda(d.qcur_, NH, cs);

            // Read-only committed KV attention with window shrunk by j (exact cell-for-cell match)
            const QsaAttnPools pools = strata::core::qsa_attn_pools(d.st_);
            const int eff_win = compute_committed_window_for_draft_step(d.window_, j);
            const bool qsa_reused =
                (env().mtp_reuse_qsa_index && d.d_qsa_sel_ != nullptr && d.m_qsa_floor_ != nullptr) &&
                mtp_try_qsa_sparse_reuse_agx(d.d_qsa_sel_, d.m_qsa_floor_, step_c_d, 1,
                                             /*is_draft_step=*/true, d.ident_, d.cap_, eff_win, cs);
            if (!qsa_reused) {
                if (d.floor_on_ && d.m_floor_ != nullptr) {
                    window_ids_floor(step_c_d, 1, eff_win > 0 ? eff_win : 0x7fffffff, d.ident_, d.cap_, d.m_floor_, cs);
                } else if (eff_win > 0) {
                    window_ids(step_c_d, 1, eff_win, d.ident_, d.cap_, cs);
                }
            }
            {
                const ScopedDisableQsaWorkstealAgx disable_worksteal_for_lse_merge;
                qsa_decode_attn_batch(d.qcur_, pools, d.ident_, step_c_d, d.cap_, s, d.attn_scratch_, d.attn_, 1, cs);
                cuda::mtp_draft_kv_lse_merge_agx(d.qcur_, st.draft_kv_k, st.draft_kv_v,
                                                 d.attn_scratch_, step_c_d, d.attn_,
                                                 1, static_cast<int>(NH), static_cast<int>(NKV),
                                                 static_cast<int>(HD), n_chunks, 0ll,
                                                 /*n_draft_kv=*/j, kMtpMergedMaxDraftKv, 0, cs);
            }
            if (d.st_.kv_rot) fwht256_inplace_cuda(d.attn_, NH, cs);

            native_qsa_gate_apply(d.attn_, d.qfull_, d.attn32_, static_cast<int>(NH), static_cast<int>(HD), cs);
            native_quantize_q8_1(d.attn32_, d.xq_, static_cast<int>(NH * HD), 1, cs);
            native_mmvq(wt_o_proj, wp_o_proj, d.xq_, d.bo_, static_cast<int>(NH * HD), static_cast<int>(N), 1, cs);

            const bool qfuse_hc = qfuse_hc_env();
            FusedGrArgs fa{};
            fa.R = d.R_; fa.R_out = d.R_; fa.apply = true;
            fa.bo_prev = d.bo_; fa.inj_prev = d.inj_;
            fa.w_norm = d.f32("mlp_hyper_connection.hc_norm.weight");
            fa.w_down = d.bf16("mlp_hyper_connection.input_mix_weight_down.weight");
            fa.w_up = d.bf16("mlp_hyper_connection.input_mix_weight_up.weight");
            fa.w_inject = d.bf16("mlp_hyper_connection.block_inject_weight.weight");
            fa.eps = kMtpEps; fa.lo = d.lo_; fa.rs = d.rs_;
            fa.inject_out = d.inj2_; fa.mixed = d.mixed_;
            if (qfuse_hc) fa.q8_mixed = d.native_experts_ ? d.hit_xq_ : d.xq_;
            const bool q8_mlp = fused_gr_read_multi(&fa, 1, d.xn_, cs);

            NativeSharedWeights nsw;
            nsw.gate_data = d.wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
            nsw.up_data = d.wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
            nsw.down_data = d.wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
            nsw.q8_1 = d.xq_;
            if (q8_mlp) nsw.x_q8_1 = d.native_experts_ ? d.hit_xq_ : d.xq_;
            const SForm none{};
            const bool need_bf16_x = !shared_expert_native_bf16_enabled();
            const bool fuse_head_gr = fuse_head_gr_env() && fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
            const bool head_mix_multi_on = head_mix_multi_env();
            const bool use_branch = shared_branch_env() && d.side_ != nullptr && d.sh_fork_ != nullptr && d.sh_join_ != nullptr;
            struct SideBranchJoinGuard {
                cudaStream_t cs = nullptr;
                cudaStream_t side = nullptr;
                cudaEvent_t join_ev = nullptr;
                bool forked = false;
                bool join_recorded = false;
                bool joined = false;
                ~SideBranchJoinGuard() noexcept {
                    if (forked && !joined && cs != nullptr && side != nullptr && join_ev != nullptr) {
                        if (!join_recorded) (void) cudaEventRecord(join_ev, side);
                        (void) cudaStreamWaitEvent(cs, join_ev, 0);
                        (void) cudaGetLastError();
                    }
                }
            } branch_guard{cs, d.side_, d.sh_join_, false, false, false};
            cudaStream_t sh_cs = cs;
            if (use_branch) {
                if (cudaEventRecord(d.sh_fork_, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(d.side_, d.sh_fork_, 0) != cudaSuccess) {
                    err = "mtp merged single: shared expert fork failed";
                    return false;
                }
                branch_guard.forked = true;
                sh_cs = d.side_;
            }
            auto shared_row = [&]() {
                if (need_bf16_x) f32_to_bf16_bulk(d.mixed_, d.x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, d.x_bf16_, none, nullptr, nullptr, nullptr, none,
                              nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              d.bf16("mlp.shared_expert_gate.weight"), d.sh_scratch_,
                              d.shared_, N, g.n_ff, 32, sh_cs, d.mixed_, &nsw);
            };
            if (use_branch) {
                shared_row();
                if (cudaEventRecord(d.sh_join_, d.side_) != cudaSuccess) {
                    err = "mtp merged single: shared expert join failed";
                    return false;
                }
                branch_guard.join_recorded = true;
            }
#ifdef STRATA_Q4_OPT
            if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
                bf16_gemv_fp32_mmvf_multi(d.mixed_, N, d.bf16("mlp.gate.weight"), d.logits_,
                                           g.n_expert, static_cast<int>(N), static_cast<int>(g.n_expert), 1, cs);
                native_router_topk_logits(d.logits_, d.ids_, d.w_, 1, cs);
            } else
#endif
            {
                bf16_gemv_fp32_mmvf(d.mixed_, d.bf16("mlp.gate.weight"), d.logits_,
                                    static_cast<int>(N), static_cast<int>(g.n_expert), cs);
                if (native_router_enabled() && g.n_expert == 512 && K == 10)
                    native_router_top10(d.logits_, d.ids_, d.w_, cs);
                else
                    router_top10(d.logits_, 1, static_cast<int>(g.n_expert), static_cast<int>(K), d.ids_, d.w_, cs);
            }
            if (d.rr_res_ != nullptr && d.rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
                native_route_resident(d.logits_, d.ids_, d.w_, d.rr_res_, 1, d.rr_margin_, d.rr_lo_, d.rr_hi_, nullptr, cs);
            }
#if defined(STRATA_HAVE_Q4S)
            if (d.q4s_experts_) {
                moe_group_resident(d.ids_, static_cast<int>(K), static_cast<int>(K), d.experts_,
                                   static_cast<int64_t>(d.expert_blob_bytes_), d.grp_ptr_, d.grp_start_,
                                   d.grp_counts_, d.hit_dst_, d.hit_slot_, cs);
                q4s_fwht128(d.mixed_, d.q4s_xr_, 1, static_cast<int>(N), cs);
                q4s_expert_grouped(d.grp_ptr_, d.grp_start_, d.grp_counts_, d.hit_dst_, d.hit_slot_,
                                   K, K, d.q4s_xr_, d.hit_scratch_, d.parts_, static_cast<int>(N),
                                   static_cast<int>(g.n_ff), cs);
            } else if (d.native_experts_) {
#else
            if (d.native_experts_) {
#endif
                moe_group_resident(d.ids_, static_cast<int>(K), static_cast<int>(K), d.experts_,
                                   static_cast<int64_t>(d.expert_layout_.bytes), d.grp_ptr_, d.grp_start_,
                                   d.grp_counts_, d.hit_dst_, d.hit_slot_, cs);
                if (!q8_mlp) native_quantize_q8_1(d.mixed_, d.hit_xq_, static_cast<int>(N), 1, cs);
                native_expert_grouped(d.expert_layout_, d.grp_ptr_, d.grp_start_, d.grp_counts_,
                                      d.hit_dst_, d.hit_slot_, K, K, d.hit_xq_, d.hit_scratch_, d.parts_, cs);
            } else {
                moe_group_resident(d.ids_, static_cast<int>(K), static_cast<int>(K), d.experts_,
                                   static_cast<int64_t>(cpu::BLOB), d.grp_ptr_, d.grp_start_,
                                   d.grp_counts_, d.hit_dst_, d.hit_slot_, cs);
                quantize_q8_0_scaled(d.mixed_, d.hit_xq_, d.hit_xs_, N, cs);
                moe_grouped_s2(d.grp_ptr_, d.grp_start_, d.grp_counts_, d.hit_dst_, d.hit_slot_,
                               K, K, d.hit_xq_, d.hit_xs_, d.hit_scratch_, d.parts_, cs);
            }
            if (use_branch) {
                if (cudaStreamWaitEvent(cs, d.sh_join_, 0) != cudaSuccess) {
                    err = "mtp merged single: shared expert join wait failed";
                    return false;
                }
                branch_guard.joined = true;
            } else {
                shared_row();
            }
            if (native_moe_combine_enabled())
                native_moe_combine(d.parts_, d.w_, d.shared_, d.y_, N, K, cs);
            else
                moe_combine(d.parts_, d.w_, d.shared_, d.y_, N, K, cs);
            if (!fuse_head_gr) {
                if (no_multi_gr_env()) gr_write(d.R_, d.y_, d.inj2_, gs, d.R_, cs);
                else gr_write_multi(d.R_, d.y_, d.inj2_, gs, d.R_, 1, cs);
            }

            bool q8_head = false;
            if (fuse_head_gr || head_mix_multi_on) {
                FusedGrArgs fh{};
                fh.R = d.R_; fh.R_out = d.R_; fh.apply = fuse_head_gr;
                fh.bo_prev = fuse_head_gr ? d.y_ : nullptr;
                fh.inj_prev = fuse_head_gr ? d.inj2_ : nullptr;
                fh.w_norm = d.f32("hyper_connection_mixer.hc_norm.weight");
                fh.w_down = d.bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fh.w_up = d.bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fh.w_inject = nullptr;
                fh.eps = kMtpEps; fh.lo = d.lo_; fh.rs = d.rs_;
                fh.inject_out = d.dummy_inj_; fh.mixed = d.sample_;
                if (qfuse_hc) fh.q8_mixed = d.xq_;
                q8_head = fused_gr_read_multi(&fh, 1, d.xn_, cs);
            } else {
                gr_read(d.R_, d.f32("hyper_connection_mixer.hc_norm.weight"),
                        d.bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        d.bf16("hyper_connection_mixer.input_mix_weight_up.weight"),
                        nullptr, kMtpEps, gs, d.own_gr_, d.sample_, d.dummy_inj_, cs);
            }
            if (!q8_head) native_quantize_q8_1(d.sample_, d.xq_, static_cast<int>(N), 1, cs);
            const bool sub = d.dhead_ != nullptr;
            const int64_t nv = sub ? d.active_dvocab(tier) : d.n_vocab_;
            native_mmvq(sub ? d.dhead_type_ : d.head_->type(), sub ? d.dhead_ : d.head_->weights(),
                        d.xq_, d.head_logits_, static_cast<int>(N), static_cast<int>(nv), 1, cs);

            const int64_t HCN = HC * N;
            if (coupled) {
                // Pass `step_d_d` (TRUE draft cell `p + a + j`) so Philox counter = `p + a + j + 1` is exact.
                if (d.m_q_ != nullptr) {
                    if (fast_prob_sample_env() &&
                        spec_draft_sample_select(d.head_logits_, static_cast<int>(nv),
                                                 sub ? d.dvocab_ : nullptr, sub ? d.dinv_ : nullptr,
                                                 static_cast<int>(d.n_vocab_), d.cparams_, d.cring_,
                                                 strata::core::kCoupledHistCap, j, step_d_d,
                                                 d.cscratch_, d.R_, HCN, d.row_ + 1, d.Rin_, d.tok_,
                                                 d.out_ids_, d.probs_, d.m_q_, d.m_out_, d.m_prob_,
                                                 strata::core::spec_gate_pick(),
                                                 strata::core::spec_draft_temp_scale(), cs, nullptr)) {
                        return true;
                    }
                    spec_draft_sample(d.head_logits_, static_cast<int>(nv),
                                      sub ? d.dvocab_ : nullptr, sub ? d.dinv_ : nullptr,
                                      static_cast<int>(d.n_vocab_), d.cparams_, d.cring_,
                                      strata::core::kCoupledHistCap, j, step_d_d,
                                      d.cscratch_, d.out_ids_, d.probs_, d.m_q_,
                                      strata::core::spec_gate_pick(),
                                      strata::core::spec_draft_temp_scale(), cs);
                } else {
                    coupled_draft_sample(d.head_logits_, static_cast<int>(nv),
                                         sub ? d.dvocab_ : nullptr, sub ? d.dinv_ : nullptr,
                                         static_cast<int>(d.n_vocab_), d.cparams_, d.cring_,
                                         strata::core::kCoupledHistCap, j, step_d_d,
                                         d.cscratch_, d.out_ids_, d.probs_, cs);
                }
                mtp_select(d.R_, HCN, d.out_ids_, d.row_ + 1, d.Rin_, d.tok_, d.m_out_, j, cs, d.probs_, d.m_prob_);
                return true;
            }
            if (argmax_rows_wanted()) {
                argmax_rows(d.head_logits_, 1, static_cast<int>(nv), d.arg_scratch_, d.out_ids_, cs);
            } else {
                SamplerParams sp_g;
                sp_g.greedy = true;
                sp_g.temperature = 0.0f;
                sample_tokens(d.head_logits_, 1, static_cast<int>(nv), nullptr, 0, sp_g, d.out_ids_, cs);
            }
            if (multi_block_head_ops())
                row_top_prob_split(d.head_logits_, 1, static_cast<int>(nv), d.out_ids_, d.probs_, d.top_scratch_, cs);
            else
                row_top_prob(d.head_logits_, 1, static_cast<int>(nv), d.out_ids_, d.probs_, cs);
            if (sub) map_ids(d.out_ids_, d.dvocab_, 1, cs);
            mtp_select(d.R_, HCN, d.out_ids_, d.row_ + 1, d.Rin_, d.tok_, d.m_out_, j, cs, d.probs_, d.m_prob_);
            if (d.force_on_) force_token(d.tok_, d.m_force_, j, cs);
        } catch (const std::exception& e) {
            err = std::string("mtp merged single rest overlay: ") + e.what();
            return false;
        }
        return true;
    }

    // =============================================================================================
    // Single-Slot Graph Capture (Round T_acc = 1..32, Chained Step j = 1..7)
    // =============================================================================================
    static bool capture_single_round(strata::core::MtpDrafter& d, MtpMergedPassState& st,
                                     int T_acc, bool coupled, int tier, std::string& err) {
        if (T_acc < 1 || T_acc > st.cap_front || tier < 0 || tier > 1) {
            err = "mtp merged: single round T_acc out of range";
            return false;
        }
        const int ci = coupled ? 1 : 0;
        cudaGraphExec_t& exec = st.single_round_exec[ci][tier][T_acc];
        if (exec != nullptr) return true;

        using namespace strata::kernels;
        const strata::core::ModelGeometry& g = *d.g_;
        const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, NKV = g.n_head_kv, HCN = HC * N;
        const int ra = 2 * d.max_t_ - 1;
        const int q8_row_bytes = static_cast<int>(N / 32) * 36;
        constexpr int64_t kPtrWords = static_cast<int64_t>(sizeof(const float*) / sizeof(int32_t));

        if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
            err = std::string("mtp merged: pre-capture single round sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cudaStreamBeginCapture(d.cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "mtp merged: begin single round capture failed";
            return false;
        }
        bool ok = false;
        {
        const ScopedCaptureRelaxed relax_guard;
        struct ResetGuard {
            strata::core::MtpDrafter& dd;
            ~ResetGuard() {
                dd.tier_rec_ = 0;
                dd.coupled_rec_ = false;
                dd.select_j_ = -1;
                dd.fused_select_done_ = false;
                dd.have_pre_rec_ = false;
                dd.pre_next_rec_ = false;
                dd.kv_defer_rec_ = false;
                dd.kv_pending_ = false;
                dd.q_in_xq2_ = false;
                dd.cond_all_rows_ = false;
                dd.cond_copy_records_ = true;
                dd.cond_tail_ = {};
                dd.cond_gate_fused_ = false;
            }
        } rg{d};

        d.tier_rec_ = tier;
        d.have_pre_rec_ = false;
        d.pre_next_rec_ = false;
        d.kv_defer_rec_ = false;
        d.kv_pending_ = false;
        d.q_in_xq2_ = false;
        d.cond_all_rows_ = false;
        d.cond_copy_records_ = true;
        d.cond_tail_ = {};
        d.cond_gate_fused_ = false;

        if (coupled) coupled_draft_stage(d.m_cparams_, d.m_chist_, d.cparams_, d.cring_, strata::core::kCoupledHistCap, d.cs_);
        const MappedCopy in1[8] = {
            {st.d_f_tok, st.m_f_tok, T_acc},
            {st.d_f_step, st.m_f_step, static_cast<int64_t>(T_acc) * 4},
            {st.d_f_pos, st.m_f_pos, static_cast<int64_t>(T_acc) * NH},
            {st.d_f_pos_kv, st.m_f_pos_kv, static_cast<int64_t>(T_acc) * NKV},
            {st.d_f_R_src, st.m_f_R_src, static_cast<int64_t>(T_acc) * kPtrWords},
            {st.d_acc_idx, st.m_acc_idx, 1},
            {d.row_, d.m_row_, 2},
            {d.step_ + ra * 4, d.m_step_ + ra * 4, 4},
        };
        copy_from_mapped_multi(in1, 8, d.cs_);
        const MappedCopy in2[1] = {{d.pos_ + ra * NH, d.m_pos_ + ra * NH, NH}};
        copy_from_mapped_multi(in2, 1, d.cs_);

        gather_rows_indirect_f32(st.d_f_R_src, st.Rin, T_acc, HCN, d.cs_);
        strata::core::QsaState* s0 = &d.st_;
        int off0 = 0, ta0 = T_acc;
        ok = record_front_merged(d, st, T_acc, st.d_f_tok, st.d_f_step, st.d_f_pos, st.d_f_pos_kv,
                                 st.Rin, /*write_committed_kv=*/true, /*ephemeral_draft_step=*/-1,
                                 1, &off0, &ta0, &s0, nullptr, /*use_q8_hc_bm=*/false, d.cs_, err);
        if (ok) {
            cuda::mtp_compact_accepted_rows_agx(st.d_acc_idx, 1,
                                                st.R, st.inj, st.mixed, st.xq,
                                                d.R_, d.inj_, d.mixed_, d.xq_,
                                                static_cast<int>(HCN), static_cast<int>(HC),
                                                static_cast<int>(N), q8_row_bytes, d.cs_);
            d.coupled_rec_ = coupled;
            d.coupled_j_ = 0;
            d.select_j_ = coupled ? -1 : 0;
            d.fused_select_done_ = false;
            ok = d.record_rest(ra, d.cs_, err);
            d.coupled_rec_ = false;
            d.select_j_ = -1;
        }
        if (ok && !d.fused_select_done_) {
            mtp_select(d.R_, HCN, d.out_ids_, d.row_ + 1, d.Rin_, d.tok_, d.m_out_, 0, d.cs_, d.probs_, d.m_prob_);
        }
        d.fused_select_done_ = false;
        if (ok && d.force_on_ && !coupled) force_token(d.tok_, d.m_force_, 0, d.cs_);
        }
        return finish_merged_capture(d.cs_, ok, exec, coupled ? "single round (coupled)" : "single round", err);
    }

    static bool capture_single_step(strata::core::MtpDrafter& d, MtpMergedPassState& st,
                                    int j, bool coupled, int tier, std::string& err) {
        if (j < 1 || j > kMtpMergedMaxDraftKv || tier < 0 || tier > 1) {
            err = "mtp merged: single step j out of range";
            return false;
        }
        const int ci = coupled ? 1 : 0;
        cudaGraphExec_t& exec = st.single_step_exec[ci][tier][j];
        if (exec != nullptr) return true;

        using namespace strata::kernels;
        const strata::core::ModelGeometry& g = *d.g_;
        const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, NKV = g.n_head_kv, HCN = HC * N;
        const int S = st.cap_slots;
        const int q8_row_bytes = static_cast<int>(N / 32) * 36;

        if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
            err = std::string("mtp merged: pre-capture single step sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cudaStreamBeginCapture(d.cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "mtp merged: begin single step capture failed";
            return false;
        }
        bool ok = false;
        {
        const ScopedCaptureRelaxed relax_guard;
        const auto& dm = st.d_steps[static_cast<size_t>(j)];
        int32_t* st_c = dm.c_step;
        int32_t* st_d = dm.d_step;
        int32_t* ps_d = dm.d_pos;
        int32_t* pskv_d = dm.d_pos_kv;
        const MappedCopy in[4] = {
            {st_c, st.m_c_step + static_cast<size_t>(j) * S * 4, 4},
            {st_d, st.m_d_step + static_cast<size_t>(j) * S * 4, 4},
            {ps_d, st.m_d_pos + static_cast<size_t>(j) * S * NH, NH},
            {pskv_d, st.m_d_pos_kv + static_cast<size_t>(j) * S * NKV, NKV},
        };
        copy_from_mapped_multi(in, 4, d.cs_);

        // Ephemeral draft front (ZERO writes to committed QsaState d.st_!)
        strata::core::QsaState* s0 = &d.st_;
        ok = record_front_merged(d, st, 1, d.tok_, nullptr, ps_d, pskv_d, d.Rin_,
                                 /*write_committed_kv=*/false, /*ephemeral_draft_step=*/j - 1,
                                 1, nullptr, nullptr, &s0, nullptr, /*use_q8_hc_bm=*/false, d.cs_, err);
        if (ok) {
            if (cudaMemcpyAsync(d.R_, st.R, static_cast<size_t>(HCN) * sizeof(float), cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                cudaMemcpyAsync(d.inj_, st.inj, static_cast<size_t>(HC) * sizeof(float), cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                cudaMemcpyAsync(d.mixed_, st.mixed, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                cudaMemcpyAsync(d.xq_, st.xq, static_cast<size_t>(q8_row_bytes), cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess) {
                err = "mtp merged: single step front->rest copy failed";
                ok = false;
            }
        }
        if (ok) {
            ok = record_rest_single_overlay(d, st, j, coupled, tier, st_c, st_d, ps_d, d.cs_, err);
        }
        }
        return finish_merged_capture(d.cs_, ok, exec, coupled ? "single step (coupled)" : "single step", err);
    }

    // =============================================================================================
    // Single-Slot Entry Points (`draft`, `draft_long`, `prepare_chain`, `chain_launch`, `chain_extend`)
    // =============================================================================================
    static int try_draft_single(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                int64_t p, int a, int32_t* drafts, std::string& err,
                                float* probs, float min_p, int* n_drafts,
                                strata::core::MtpDrafter::DraftResult* result,
                                const float* override_rows = nullptr) {
        (void) T;
        if (catchup_all_env() || strata::core::MtpDrafter::top2_env() || d.mtp_sparse_kv_on_) return -1;
        const int T_acc = a + 1;
        if (T_acc < 1 || T_acc > kMtpMergedMaxFrontT) return -1;

        const bool cp = d.coupled_active_;
        const int tier = d.vocab_tier_.step_round(tokens, T_acc);
        const int max_steps = static_cast<int>(std::min<int64_t>(
            std::min(std::min(d.max_t_ - 1, d.max_drafts_), kMtpMergedMaxDraftKv + 1),
            d.st_.max_cells - (p + a)));
        if (max_steps > kMtpMergedMaxDraftKv + 1) return -1;

        const float* rows = override_rows ? override_rows
                                          : ((d.src_R_ != nullptr && d.src_R_ != d.window_R_) ? d.src_R_ : d.window_R_);
        if (rows == nullptr) { err = "mtp merged: no window rows bound"; return 0; }

        MtpMergedPassState* st = ensure_state(d, std::max(d.max_t_, T_acc), 1, err);
        if (st == nullptr) return 0;
        st->merged_chain_active = false;

        // Strictly committed prefix pages ONLY (`[p .. p + T_acc)`) — ZERO pages for speculative draft steps.
        if (d.st_.shared_kv) {
            const int64_t end_c = std::min<int64_t>(d.st_.max_cells, p + T_acc);
            if (end_c > p && !strata::core::shared_kv_prepare_write(*d.st_.shared_kv, p, end_c - p, d.cs_, err)) {
                return 0;
            }
        }

        // Cumulative early-stop tau resolution (mirrors upstream MtpDrafter::draft)
        float eff_tau = 0.0f;
        const float env_conf = strata::spec::mtp_conf_tau_env();
        const float env_stoch = strata::spec::mtp_stoch_tau_env();
        if (env_conf > 0.0f || env_stoch > 0.0f) {
            if (!d.chain_rule_) {
                if (cp && d.h_q_ != nullptr) {
                    if (!strata::core::spec_gate_pick()) eff_tau = env_stoch > 0.0f ? env_stoch : env_conf;
                } else if (cp) {
                    eff_tau = env_stoch > 0.0f ? env_stoch : env_conf;
                } else {
                    eff_tau = env_conf;
                }
            }
            strata::spec::mtp_round_cum_tau() = eff_tau;
        }

        if (!capture_single_round(d, *st, T_acc, cp, tier, err)) return 0;
        for (int j = 1; j < max_steps; ++j) {
            if (!capture_single_step(d, *st, j, cp, tier, err)) return 0;
        }

        const Clock::time_point t0 = Clock::now();
        const int64_t NH = d.g_->n_head, NKV = d.g_->n_head_kv, HCN = d.g_->hc * d.g_->n_embd;
        const int ra = 2 * d.max_t_ - 1;
        const int S = st->cap_slots;

        for (int k = 0; k < T_acc; ++k) {
            st->h_f_tok[k] = tokens[k];
            put_step_row(st->h_f_step, st->h_f_pos, st->h_f_pos_kv, k, p + k, NH, NKV);
            st->h_f_R_src[k] = rows + static_cast<size_t>(k) * HCN;
        }
        st->h_acc_idx[0] = a;
        put_step_row(d.h_step_, d.h_pos_, nullptr, ra, strata::core::coupled_draft_cell(p, a, 0), NH, NKV);
        for (int j = 1; j < max_steps; ++j) {
            put_step_row(st->h_c_step, nullptr, nullptr, j * S, p + a, NH, NKV);
            put_step_row(st->h_d_step, st->h_d_pos, st->h_d_pos_kv, j * S,
                         strata::core::coupled_draft_cell(p, a, j), NH, NKV);
        }
        for (int j = 0; j < max_steps; ++j) reinterpret_cast<volatile int32_t*>(d.h_out_)[j] = -1;
        d.h_row_[0] = a;
        d.h_row_[1] = 0;
        if (d.h_force_ != nullptr) {
            for (int j = 0; j < 16; ++j) d.h_force_[j] = -1;
        }
        if (env().mtp_reuse_qsa_index && d.d_qsa_sel_ != nullptr && d.h_qsa_floor_ != nullptr) {
            int64_t fl = d.first_needed();
            if (d.floor_on_ && d.h_floor_ != nullptr && *d.h_floor_ > fl) fl = *d.h_floor_;
            mtp_stage_qsa_reuse_agx(d.d_qsa_sel_, d.h_qsa_floor_, d.qsa_sel_row_, d.qsa_sel_cap_,
                                    static_cast<int32_t>(fl), d.cs_);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        strata::core::SessionState* const pss = d.ple_ss_ ? d.ple_ss_ : d.ss_;
        const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
        int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
        auto prefetch_ple = [&](int32_t tok) {
            if (!do_ple || tok < 0) return;
            uint32_t rows16[strata::kernels::PLE_N_HEADS];
            strata::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
            ple_prev[0] = ple_prev[1];
            ple_prev[1] = tok;
            pss->ple.table->prefetch_rows(rows16);
        };

        const int ci = cp ? 1 : 0;
        int n = 0;
        if (min_p <= 0.0f && eff_tau <= 0.0f && !d.chain_rule_ && max_steps > 0) {
            if (cudaGraphLaunch(st->single_round_exec[ci][tier][T_acc], d.cs_) != cudaSuccess) {
                err = std::string("mtp merged draft: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            for (int j = 1; j < max_steps; ++j) {
                if (cudaGraphLaunch(st->single_step_exec[ci][tier][j], d.cs_) != cudaSuccess) {
                    err = std::string("mtp merged draft step: ") + cudaGetErrorString(cudaGetLastError());
                    return 0;
                }
            }
            (void) cudaStreamQuery(d.cs_);
            prefetch_ple(tokens[a]);
            strata::core::progress_at("mtp merged draft: waiting for the GPU");
            for (int j = 0; j + 1 < max_steps; ++j) {
                uint32_t spins = 0;
                while (reinterpret_cast<const volatile int32_t*>(d.h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                    strata_cpu_pause();
#endif
                    if ((++spins & 1023u) == 0 && cudaStreamQuery(d.cs_) != cudaErrorNotReady) break;
                }
                strata_load_fence();
                const int32_t dj = reinterpret_cast<const volatile int32_t*>(d.h_out_)[j];
                const float pj = reinterpret_cast<const volatile float*>(d.h_prob_)[j];
                drafts[j] = dj;
                if (probs) probs[j] = pj;
                n = j + 1;
                prefetch_ple(dj);
            }
            if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
                err = std::string("mtp merged draft sync: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            const int last = max_steps - 1;
            drafts[last] = reinterpret_cast<const volatile int32_t*>(d.h_out_)[last];
            if (probs) probs[last] = reinterpret_cast<const volatile float*>(d.h_prob_)[last];
            prefetch_ple(drafts[last]);
            n = max_steps;
        } else if (max_steps > 0) {
            if (cudaGraphLaunch(st->single_round_exec[ci][tier][T_acc], d.cs_) != cudaSuccess) {
                err = std::string("mtp merged draft: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
            (void) cudaStreamQuery(d.cs_);
            prefetch_ple(tokens[a]);
            strata::core::progress_at("mtp merged draft: waiting for the GPU");
            auto wait_step = [&](int j) {
                uint32_t spins = 0;
                while (reinterpret_cast<const volatile int32_t*>(d.h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                    strata_cpu_pause();
#endif
                    if ((++spins & 1023u) == 0 && cudaStreamQuery(d.cs_) != cudaErrorNotReady) break;
                }
                strata_load_fence();
            };
            wait_step(0);
            drafts[0] = reinterpret_cast<const volatile int32_t*>(d.h_out_)[0];
            float pj = reinterpret_cast<const volatile float*>(d.h_prob_)[0];
            if (probs) probs[0] = pj;
            n = 1;
            float cum_p = 1.0f;
            auto keep_going = [&](int prev_j, float p_prev) -> bool {
                if (d.chain_rule_) return d.chain_rule_(prev_j, p_prev);
                return strata::spec::mtp_continue_draft(p_prev, min_p, eff_tau, cum_p);
            };
            for (int j = 1; j < max_steps && keep_going(j - 1, pj); ++j) {
                if (cudaGraphLaunch(st->single_step_exec[ci][tier][j], d.cs_) != cudaSuccess) {
                    err = std::string("mtp merged draft step: ") + cudaGetErrorString(cudaGetLastError());
                    return 0;
                }
                (void) cudaStreamQuery(d.cs_);
                prefetch_ple(drafts[j - 1]);
                wait_step(j);
                drafts[j] = reinterpret_cast<const volatile int32_t*>(d.h_out_)[j];
                pj = reinterpret_cast<const volatile float*>(d.h_prob_)[j];
                if (probs) probs[j] = pj;
                ++n;
            }
            if (d.chain_rule_ && n >= max_steps) (void) d.chain_rule_(n - 1, pj);
            prefetch_ple(drafts[n - 1]);
            if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
                err = std::string("mtp merged draft sync: ") + cudaGetErrorString(cudaGetLastError());
                return 0;
            }
        }
        for (int j = n; j < d.max_t_ - 1; ++j) {
            drafts[j] = 0;
            if (probs) probs[j] = 0.0f;
        }
        if (n_drafts) *n_drafts = n;
        if (result) *result = {n, max_steps};
        d.ms_draft += ms_since(t0);
        ++d.rounds;
        return 1;
    }

    static int try_draft_long(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                              int64_t p, int a, int32_t* drafts, std::string& err,
                              float* probs, float min_p, int* n_drafts,
                              strata::core::MtpDrafter::DraftResult* result) {
        if (d.kv_skipped_ || catchup_all_env() || strata::core::MtpDrafter::top2_env() || d.mtp_sparse_kv_on_) {
            return -1;
        }
        const int T_acc = a + 1;
        if (T_acc < 1 || T_acc > kMtpMergedMaxFrontT) return -1;
        const float* rows = (d.src_R_ != nullptr && d.src_R_ != d.window_R_) ? d.src_R_ : d.window_R_;
        if (rows == nullptr) { err = "mtp merged: no window rows bound"; return 0; }
        if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
        if (!d.decode_ready(err)) return 0;
        const strata::core::OnDevice on_d(d.device_);
        const strata::core::KqpFastDraftScope kqp_fast(strata::core::kqp_parallel_active());
        if (!d.drain_pending(err)) return 0;
        if (d.chain_live_) { err = "mtp merged: a pipelined chain is still in flight"; return 0; }
        return try_draft_single(d, T, tokens, p, a, drafts, err, probs, min_p, n_drafts, result, rows);
    }

    static bool prepare_chain(strata::core::MtpDrafter& d, std::string& err) {
        if (d.kv_skipped_ || !d.owns_arena_ || catchup_all_env() || d.mtp_sparse_kv_on_) return true;
        MtpMergedPassState* st = ensure_state(d, d.max_t_, 1, err);
        if (st == nullptr) return false;
        const int n_tiers = d.vocab_tier_.enabled() ? 2 : 1;
        const int max_j = std::min(d.max_t_ - 2, kMtpMergedMaxDraftKv);
        for (int tr = 0; tr < n_tiers; ++tr) {
            for (int t = 1; t <= d.max_t_; ++t) {
                if (!capture_single_round(d, *st, t, false, tr, err)) return false;
            }
            for (int j = 1; j <= max_j; ++j) {
                if (!capture_single_step(d, *st, j, false, tr, err)) return false;
            }
        }
        return true;
    }

    static int try_chain_launch(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                int64_t p, int a, const int32_t* force, int n_force,
                                int n_out, int n_early, std::string& err) {
        (void) T;
        if (catchup_all_env() || d.mtp_sparse_kv_on_ || n_out > kMtpMergedMaxDraftKv + 1) return -1;
        // Strictly trim T_acc = a + 1 (upstream chain_launch passed untrimmed T = blk.n,
        // wasting front compute and writing rejected rows [a+1..T-1] into committed MTP KV).
        const int T_acc = a + 1;
        if (T_acc < 1 || T_acc > d.max_t_ || T_acc > kMtpMergedMaxFrontT) return -1;
        MtpMergedPassState* st = mtp_ext_merged_state_peek_agx(d.agx_);
        if (st == nullptr || st->cap_front < T_acc) return -1;
        const int tier = d.vocab_tier_.step_round(tokens, T_acc);
        if (st->single_round_exec[0][tier][T_acc] == nullptr) return -1;
        for (int j = 1; j < n_out; ++j) {
            if (st->single_step_exec[0][tier][j] == nullptr) return -1;
        }
        const float* rows = (d.src_R_ != nullptr && d.src_R_ != d.window_R_) ? d.src_R_ : d.window_R_;
        if (rows == nullptr) { err = "mtp merged chain: no source rows"; return 0; }

        const Clock::time_point t0 = Clock::now();
        // Strictly committed prefix SharedKvPool pages `[p .. p + T_acc)` ONLY (0 pages for draft steps)
        if (d.st_.shared_kv) {
            const int64_t end_c = std::min<int64_t>(d.st_.max_cells, p + T_acc);
            if (end_c > p && !strata::core::shared_kv_prepare_write(*d.st_.shared_kv, p, end_c - p, d.cs_, err)) {
                return 0;
            }
        }

        const int64_t NH = d.g_->n_head, NKV = d.g_->n_head_kv, HCN = d.g_->hc * d.g_->n_embd;
        const int ra = 2 * d.max_t_ - 1;
        const int S = st->cap_slots;
        for (int k = 0; k < T_acc; ++k) {
            st->h_f_tok[k] = tokens[k];
            put_step_row(st->h_f_step, st->h_f_pos, st->h_f_pos_kv, k, p + k, NH, NKV);
            st->h_f_R_src[k] = rows + static_cast<size_t>(k) * HCN;
        }
        st->h_acc_idx[0] = a;
        put_step_row(d.h_step_, d.h_pos_, nullptr, ra, p + a, NH, NKV);
        const int max_ext_j = std::min(d.max_t_ - 2, kMtpMergedMaxDraftKv);
        for (int j = 1; j <= max_ext_j; ++j) {
            put_step_row(st->h_c_step, nullptr, nullptr, j * S, p + a, NH, NKV);
            put_step_row(st->h_d_step, st->h_d_pos, st->h_d_pos_kv, j * S, p + a + j, NH, NKV);
        }
        for (int j = 0; j < 16; ++j) d.h_force_[j] = (j < n_force) ? force[j] : -1;
        d.h_row_[0] = a;
        d.h_row_[1] = 0;
        if (env().mtp_reuse_qsa_index && d.d_qsa_sel_ != nullptr && d.h_qsa_floor_ != nullptr) {
            int64_t fl = d.first_needed();
            if (d.floor_on_ && d.h_floor_ != nullptr && *d.h_floor_ > fl) fl = *d.h_floor_;
            mtp_stage_qsa_reuse_agx(d.d_qsa_sel_, d.h_qsa_floor_, d.qsa_sel_row_, d.qsa_sel_cap_,
                                    static_cast<int32_t>(fl), d.cs_);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        d.chain_tier_ = tier;
        d.chain_early_ = std::max(0, std::min(n_early, n_out));
        bool ok = cudaGraphLaunch(st->single_round_exec[0][tier][T_acc], d.cs_) == cudaSuccess;
        if (ok && d.chain_early_ >= 1) ok = cudaEventRecord(d.ev_step_[0], d.cs_) == cudaSuccess;
        for (int j = 1; ok && j < n_out; ++j) {
            ok = cudaGraphLaunch(st->single_step_exec[0][tier][j], d.cs_) == cudaSuccess;
            if (ok && j < d.chain_early_) ok = cudaEventRecord(d.ev_step_[j], d.cs_) == cudaSuccess;
        }
        if (!ok || cudaEventRecord(d.ev_chain_, d.cs_) != cudaSuccess) {
            err = std::string("mtp merged chain: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        (void) cudaStreamQuery(d.cs_);
        d.steps_seen_ = 0;
        d.chain_live_ = true;
        d.chain_n_ = n_out;
        st->merged_chain_active = true;
        d.ms_draft += ms_since(t0);
        ++d.rounds;
        return 1;
    }

    static int try_chain_extend(strata::core::MtpDrafter& d, int n_out, std::string& err) {
        MtpMergedPassState* st = mtp_ext_merged_state_peek_agx(d.agx_);
        if (st == nullptr || !st->merged_chain_active) return -1;
        if (!d.decode_ready(err)) return 0;
        if (n_out > d.max_t_ - 1 || n_out > kMtpMergedMaxDraftKv + 1 || d.chain_early_ != d.chain_n_) {
            err = "mtp merged chain_extend: arguments out of range";
            return 0;
        }
        for (int j = d.chain_n_; j < n_out; ++j) {
            if (st->single_step_exec[0][d.chain_tier_][j] == nullptr) {
                err = "mtp merged chain_extend: graphs not prepared";
                return 0;
            }
        }
        const Clock::time_point t0 = Clock::now();
        if (!d.chain_live_) d.steps_seen_ = d.chain_n_;
        bool ok = true;
        for (int j = d.chain_n_; ok && j < n_out; ++j) {
            ok = cudaGraphLaunch(st->single_step_exec[0][d.chain_tier_][j], d.cs_) == cudaSuccess &&
                 cudaEventRecord(d.ev_step_[j], d.cs_) == cudaSuccess;
        }
        if (!ok || cudaEventRecord(d.ev_chain_, d.cs_) != cudaSuccess) {
            err = std::string("mtp merged chain_extend: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        (void) cudaStreamQuery(d.cs_);
        d.chain_early_ = n_out;
        d.chain_live_ = true;
        d.chain_n_ = n_out;
        d.ms_draft += ms_since(t0);
        return 1;
    }

    static int try_launch_cond_sam_handoff(strata::core::MtpDrafter& d,
                                           const GpuSamTrieDevView& sam_view,
                                           GpuSamLookupBatch* m_sam_lb,
                                           const float* src_rows,
                                           const int32_t* tokens,
                                           int64_t p, int keep, int n_out,
                                           void* wait_ev, void* done_ev,
                                           bool (*on_ready_ingest)(void* ctx, void* stream, std::string& err),
                                           void* on_ready_ctx,
                                           std::string& err) {
        if (!cuda::gpu_sam_cond_graph_supported_agx() || !sam_view.valid() ||
            m_sam_lb == nullptr || src_rows == nullptr || tokens == nullptr) {
            return -1;
        }
        if (catchup_all_env() || d.mtp_sparse_kv_on_ || d.coupled_active_ ||
            d.kv_skipped_ || !d.owns_arena_ || !d.decode_ready(err)) {
            err.clear();
            return -1;
        }
        const int T_acc = keep;
        if (T_acc < 1 || T_acc > d.max_t_ || T_acc > kMtpMergedMaxFrontT ||
            n_out < 1 || n_out > kMtpMergedMaxDraftKv + 1 || n_out > d.max_t_ - 1) {
            return -1;
        }
        const strata::core::OnDevice on_d(d.device_);
        if (!d.drain_pending(err)) return 0;
        if (d.chain_live_) { err = "mtp cond-sam: chain already live"; return 0; }

        MtpMergedPassState* st = ensure_state(d, std::max(d.max_t_, T_acc), 1, err);
        if (st == nullptr) return 0;

        const int saved_vt_hold = d.vocab_tier_.hold_rounds;
        const int saved_vt_active = d.vocab_tier_.active_tier;
        const int tier = d.vocab_tier_.step_round(tokens, T_acc);
        const std::vector<uintptr_t> gkey = {
            static_cast<uintptr_t>(T_acc),
            static_cast<uintptr_t>(n_out),
            static_cast<uintptr_t>(tier),
            reinterpret_cast<uintptr_t>(m_sam_lb),
            reinterpret_cast<uintptr_t>(sam_view.ring),
        };
        auto git = st->cond_sam_graphs.find(gkey);
        if (git == st->cond_sam_graphs.end()) {
            if (st->cond_sam_graphs.size() >= 32u) {
                (void) cudaStreamSynchronize(d.cs_);
                for (auto& kv : st->cond_sam_graphs) {
                    cuda::gpu_sam_destroy_cond_mtp_graph_agx(kv.second);
                }
                st->cond_sam_graphs.clear();
            }
            using namespace strata::kernels;
            const strata::core::ModelGeometry& g = *d.g_;
            const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, NKV = g.n_head_kv, HCN = HC * N;
            const int S = st->cap_slots;
            const int ra = 2 * d.max_t_ - 1;
            const int q8_row_bytes = static_cast<int>(N / 32) * 36;
            constexpr int64_t kPtrWords = static_cast<int64_t>(sizeof(const float*) / sizeof(int32_t));

            // Prefix (unconditional inside root_g): committed blk.40 KV catch-up so KV stays 100% coherent
            // even when SAM hits and the CU_GRAPH_COND_TYPE_IF body skips blk.40 MoE + draft head.
            auto capture_prefix = [&](void* p_stream) -> bool {
                const ScopedCaptureRelaxed relax_guard;
                cudaStream_t pcs = static_cast<cudaStream_t>(p_stream);
                d.tier_rec_ = tier;
                d.have_pre_rec_ = false;
                d.pre_next_rec_ = false;
                d.kv_defer_rec_ = false;
                d.kv_pending_ = false;
                d.q_in_xq2_ = false;
                d.cond_all_rows_ = false;
                d.cond_copy_records_ = true;
                d.cond_tail_ = {};
                d.cond_gate_fused_ = false;
                const MappedCopy in1[8] = {
                    {st->d_f_tok, st->m_f_tok, T_acc},
                    {st->d_f_step, st->m_f_step, static_cast<int64_t>(T_acc) * 4},
                    {st->d_f_pos, st->m_f_pos, static_cast<int64_t>(T_acc) * NH},
                    {st->d_f_pos_kv, st->m_f_pos_kv, static_cast<int64_t>(T_acc) * NKV},
                    {st->d_f_R_src, st->m_f_R_src, static_cast<int64_t>(T_acc) * kPtrWords},
                    {st->d_acc_idx, st->m_acc_idx, 1},
                    {d.row_, d.m_row_, 2},
                    {d.step_ + ra * 4, d.m_step_ + ra * 4, 4},
                };
                copy_from_mapped_multi(in1, 8, pcs);
                const MappedCopy in2[1] = {{d.pos_ + ra * NH, d.m_pos_ + ra * NH, NH}};
                copy_from_mapped_multi(in2, 1, pcs);
                gather_rows_indirect_f32(st->d_f_R_src, st->Rin, T_acc, HCN, pcs);
                strata::core::QsaState* s0 = &d.st_;
                int off0 = 0, ta0 = T_acc;
                return record_front_merged(d, *st, T_acc, st->d_f_tok, st->d_f_step, st->d_f_pos,
                                           st->d_f_pos_kv, st->Rin, /*write_committed_kv=*/true,
                                           /*ephemeral_draft_step=*/-1, 1, &off0, &ta0, &s0, nullptr,
                                           /*use_q8_hc_bm=*/false, pcs, err);
            };

            // Conditional IF body (runs ONLY when GPU SAM reports all_matched == 0 -> ZERO host sync):
            // Executes blk.40 MoE + draft head for steps 0 .. n_out - 1.
            auto capture_body = [&](void* b_stream) -> bool {
                const ScopedCaptureRelaxed relax_guard;
                cudaStream_t bcs = static_cast<cudaStream_t>(b_stream);
                cuda::mtp_compact_accepted_rows_agx(st->d_acc_idx, 1,
                                                    st->R, st->inj, st->mixed, st->xq,
                                                    d.R_, d.inj_, d.mixed_, d.xq_,
                                                    static_cast<int>(HCN), static_cast<int>(HC),
                                                    static_cast<int>(N), q8_row_bytes, bcs);
                d.coupled_rec_ = false;
                d.coupled_j_ = 0;
                d.select_j_ = 0;
                d.fused_select_done_ = false;
                bool ok = d.record_rest(ra, bcs, err);
                d.select_j_ = -1;
                if (ok && !d.fused_select_done_) {
                    mtp_select(d.R_, HCN, d.out_ids_, d.row_ + 1, d.Rin_, d.tok_, d.m_out_, 0, bcs, d.probs_, d.m_prob_);
                }
                d.fused_select_done_ = false;
                if (ok && d.force_on_) force_token(d.tok_, d.m_force_, 0, bcs);

                for (int j = 1; ok && j < n_out; ++j) {
                    const auto& dm = st->d_steps[static_cast<size_t>(j)];
                    int32_t* st_c = dm.c_step;
                    int32_t* st_d = dm.d_step;
                    int32_t* ps_d = dm.d_pos;
                    int32_t* pskv_d = dm.d_pos_kv;
                    const MappedCopy step_in[4] = {
                        {st_c, st->m_c_step + static_cast<size_t>(j) * S * 4, 4},
                        {st_d, st->m_d_step + static_cast<size_t>(j) * S * 4, 4},
                        {ps_d, st->m_d_pos + static_cast<size_t>(j) * S * NH, NH},
                        {pskv_d, st->m_d_pos_kv + static_cast<size_t>(j) * S * NKV, NKV},
                    };
                    copy_from_mapped_multi(step_in, 4, bcs);
                    strata::core::QsaState* s0 = &d.st_;
                    ok = record_front_merged(d, *st, 1, d.tok_, nullptr, ps_d, pskv_d, d.Rin_,
                                             /*write_committed_kv=*/false, /*ephemeral_draft_step=*/j - 1,
                                             1, nullptr, nullptr, &s0, nullptr, /*use_q8_hc_bm=*/false, bcs, err);
                    if (ok) {
                        if (cudaMemcpyAsync(d.R_, st->R, static_cast<size_t>(HCN) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, bcs) != cudaSuccess ||
                            cudaMemcpyAsync(d.inj_, st->inj, static_cast<size_t>(HC) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, bcs) != cudaSuccess ||
                            cudaMemcpyAsync(d.mixed_, st->mixed, static_cast<size_t>(N) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, bcs) != cudaSuccess ||
                            cudaMemcpyAsync(d.xq_, st->xq, static_cast<size_t>(q8_row_bytes),
                                            cudaMemcpyDeviceToDevice, bcs) != cudaSuccess) {
                            err = "mtp cond-sam: front->rest copy failed";
                            ok = false;
                        }
                    }
                    if (ok) {
                        ok = record_rest_single_overlay(d, *st, j, false, tier, st_c, st_d, ps_d, bcs, err);
                    }
                }
                d.tier_rec_ = 0;
                return ok;
            };

            cuda::GpuSamCondMtpGraph built{};
            const bool built_ok = cuda::gpu_sam_build_cond_mtp_graph_agx(
                d.device_, sam_view, m_sam_lb, /*max_slots=*/1,
                capture_body, static_cast<void*>(d.cs_), built, err, capture_prefix);
            d.tier_rec_ = 0;
            if (!built_ok) {
                d.vocab_tier_.hold_rounds = saved_vt_hold;
                d.vocab_tier_.active_tier = saved_vt_active;
                if (is_mtp_fatal_hw_or_oom_error_agx(err)) return 0;
                err.clear();
                return -1;
            }
            git = st->cond_sam_graphs.emplace(gkey, built).first;
        }

        // Strictly committed prefix SharedKvPool pages `[p .. p + T_acc)` ONLY.
        if (d.st_.shared_kv) {
            const int64_t end_c = std::min<int64_t>(d.st_.max_cells, p + T_acc);
            if (end_c > p && !strata::core::shared_kv_prepare_write(*d.st_.shared_kv, p, end_c - p, d.cs_, err)) {
                return 0;
            }
        }
        if (wait_ev != nullptr &&
            cudaStreamWaitEvent(d.cs_, static_cast<cudaEvent_t>(wait_ev), 0) != cudaSuccess) {
            err = "mtp cond-sam: wait_ev failed";
            return 0;
        }
        if (on_ready_ingest != nullptr &&
            !on_ready_ingest(on_ready_ctx, static_cast<void*>(d.cs_), err)) {
            if (err.empty()) err = "mtp cond-sam: on_ready_ingest failed";
            return 0;
        }

        const int64_t NH = d.g_->n_head, NKV = d.g_->n_head_kv, HCN = d.g_->hc * d.g_->n_embd;
        const int a = T_acc - 1;
        const int ra = 2 * d.max_t_ - 1;
        const int S = st->cap_slots;
        for (int k = 0; k < T_acc; ++k) {
            st->h_f_tok[k] = tokens[k];
            put_step_row(st->h_f_step, st->h_f_pos, st->h_f_pos_kv, k, p + k, NH, NKV);
            st->h_f_R_src[k] = src_rows + static_cast<size_t>(k) * HCN;
        }
        st->h_acc_idx[0] = a;
        put_step_row(d.h_step_, d.h_pos_, nullptr, ra, p + a, NH, NKV);
        for (int j = 1; j < n_out; ++j) {
            put_step_row(st->h_c_step, nullptr, nullptr, j * S, p + a, NH, NKV);
            put_step_row(st->h_d_step, st->h_d_pos, st->h_d_pos_kv, j * S, p + a + j, NH, NKV);
        }
        for (int j = 0; j < n_out; ++j) reinterpret_cast<volatile int32_t*>(d.h_out_)[j] = -1;
        if (d.h_force_ != nullptr) {
            for (int j = 0; j < 16; ++j) d.h_force_[j] = -1;
        }
        d.h_row_[0] = a;
        d.h_row_[1] = 0;
        if (env().mtp_reuse_qsa_index && d.d_qsa_sel_ != nullptr && d.h_qsa_floor_ != nullptr) {
            int64_t fl = d.first_needed();
            if (d.floor_on_ && d.h_floor_ != nullptr && *d.h_floor_ > fl) fl = *d.h_floor_;
            mtp_stage_qsa_reuse_agx(d.d_qsa_sel_, d.h_qsa_floor_, d.qsa_sel_row_, d.qsa_sel_cap_,
                                    static_cast<int32_t>(fl), d.cs_);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        if (!cuda::gpu_sam_launch_cond_mtp_graph_agx(git->second, static_cast<void*>(d.cs_))) {
            err = std::string("mtp cond-sam launch: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        {
            static std::atomic<bool> s_logged_sam_handoff{false};
            if (!s_logged_sam_handoff.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] mtp_sam_direct_handoff: active\n");
            }
        }
        if (done_ev != nullptr &&
            cudaEventRecord(static_cast<cudaEvent_t>(done_ev), d.cs_) != cudaSuccess) {
            err = "mtp cond-sam: done_ev record failed";
            return 0;
        }
        (void) cudaStreamQuery(d.cs_);
        ++d.rounds;
        return 1;
    }

    // =============================================================================================
    // Multi-Pool Captured Full-Chain CU_GRAPH_COND_TYPE_IF WideLaunchBundle
    // (`STRATA_MTP_FULL_CHAIN_GRAPH=1`, default=0)
    // =============================================================================================
    static bool capture_full_chain_cond_batch_slots(
        strata::core::MtpDrafter& d, MtpMergedPassState& st,
        const MtpBatchGraphKey& key,
        int n_front, int n_slots, int n_drafts,
        const int* slot_front_off, const int* slot_t_acc,
        strata::core::QsaState* const* states_acc,
        strata::core::MtpDrafter* const* slot_ptrs,
        bool any_coupled,
        int64_t sl_win, int64_t sl_cap,
        bool has_floor, bool indirect, bool use_host_q4_mirror,
        int kv_mode, bool kv_fp8,
        const uint32_t* m_all_matched_dev,
        cudaGraphExec_t& out_exec, std::string& err,
        bool* out_cap_err = nullptr) {
        if (out_cap_err) *out_cap_err = false;
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(unsigned long long),
                      "cudaGraphConditionalHandle must fit in unsigned long long");
        if (st.full_chain_cond_last_hit >= 0 &&
            st.full_chain_cond_last_hit < st.full_chain_cond_cache_n) {
            auto& ce = st.full_chain_cond_cache[static_cast<size_t>(st.full_chain_cond_last_hit)];
            if (ce.key == key && ce.graph.valid()) {
                ce.used = ++st.full_chain_cond_tick;
                out_exec = static_cast<cudaGraphExec_t>(ce.graph.exec);
                return true;
            }
        }
        for (int i = 0; i < st.full_chain_cond_cache_n; ++i) {
            auto& ce = st.full_chain_cond_cache[static_cast<size_t>(i)];
            if (ce.key == key && ce.graph.valid()) {
                ce.used = ++st.full_chain_cond_tick;
                st.full_chain_cond_last_hit = i;
                out_exec = static_cast<cudaGraphExec_t>(ce.graph.exec);
                return true;
            }
        }
        if (m_all_matched_dev == nullptr || d.cs_ == nullptr) {
            err = "mtp full-chain cond: invalid gate pointer or stream";
            return false;
        }
        cudaStreamCaptureStatus cur_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(d.cs_, &cur_st) != cudaSuccess || cur_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            if (out_cap_err) *out_cap_err = true;
            err = "mtp full-chain cond: stream already capturing";
            return false;
        }
        if (st.full_chain_cond_cache_n >= static_cast<int>(kMtpMergedGraphLimit)) {
            int victim = 0;
            for (int i = 1; i < st.full_chain_cond_cache_n; ++i) {
                if (st.full_chain_cond_cache[static_cast<size_t>(i)].used <
                    st.full_chain_cond_cache[static_cast<size_t>(victim)].used) {
                    victim = i;
                }
            }
            (void) cudaStreamSynchronize(d.cs_);
            destroy_full_chain_cond_graph(st.full_chain_cond_cache[static_cast<size_t>(victim)].graph);
            --st.full_chain_cond_cache_n;
            if (victim != st.full_chain_cond_cache_n) {
                st.full_chain_cond_cache[static_cast<size_t>(victim)] =
                    st.full_chain_cond_cache[static_cast<size_t>(st.full_chain_cond_cache_n)];
            }
            st.full_chain_cond_cache[static_cast<size_t>(st.full_chain_cond_cache_n)] = {};
            st.full_chain_cond_last_hit = -1;
        }

        using namespace strata::kernels;
        const strata::core::ModelGeometry& g = *d.g_;
        const int64_t N = g.n_embd, HC = g.hc, HCN = HC * N;
        const int q8_row_bytes = static_cast<int>(N / 32) * 36;
        uint8_t* const rest_xq = d.bm_xq_ ? d.bm_xq_ : d.xq_;

        cudaGraph_t root_g = nullptr;
        auto fail = [&](const char* stage, cudaError_t ce) -> bool {
            const cudaError_t sticky_ce = cudaGetLastError();
            if (root_g != nullptr) {
                (void) cudaGraphDestroy(root_g);
                root_g = nullptr;
            }
            if (err.empty()) {
                err = std::string("mtp full-chain cond: ") + stage + ": " +
                      (ce != cudaSuccess ? cudaGetErrorString(ce) : "capture failed");
            }
            if (out_cap_err) {
#if STRATA_AGX_CAPTURE_RELAXED_AVAILABLE
                const bool ce_cap = cuda_is_capture_error(ce, d.cs_) || cuda_is_capture_error(sticky_ce, d.cs_);
#else
                const bool ce_cap = false;
                (void) sticky_ce;
#endif
                *out_cap_err = !is_mtp_fatal_hw_or_oom_error_agx(err) &&
                               (ce_cap || is_mtp_capture_fallback_error_agx(err));
            }
            (void) cudaGetLastError();
            return false;
        };

        cudaError_t ce = cudaGraphCreate(&root_g, 0);
        if (ce != cudaSuccess) return fail("cudaGraphCreate", ce);

        cudaGraphConditionalHandle cond_h{};
        ce = cudaGraphConditionalHandleCreate(&cond_h, root_g, 0, cudaGraphCondAssignDefault);
        if (ce != cudaSuccess) return fail("cudaGraphConditionalHandleCreate", ce);

        // 1. Unconditional prefix captured into root_g:
        //    staging + indirect gather + committed multi-slot blk.40 KV catch-up + conditional gate node
        //    reading portable mapped `m_all_matched_dev` via coherent `ld.global.cv.u32` (0 host sync).
        if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
            return fail("pre-capture sync", cudaGetLastError());
        }
        ce = cudaStreamBeginCaptureToGraph(d.cs_, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) return fail("BeginCaptureToGraph(root)", ce);

        bool prefix_ok = false;
        {
        const ScopedCaptureRelaxed relax_guard;
        // Batch staging (`st.d_f_*`, `st.d_acc_*`, `st.d_d_*`, `st.d_c_*`) is uploaded on `d.cs_`
        // from the 8-slot pinned `h_batch_stage_ring` right before `cudaGraphLaunch`.
        if (any_coupled && slot_ptrs != nullptr) {
            for (int i = 0; i < n_slots; ++i) {
                strata::core::MtpDrafter* sl = slot_ptrs[i];
                if (sl != nullptr && sl->coupled_active_) {
                    coupled_draft_stage(sl->m_cparams_, sl->m_chist_, sl->cparams_, sl->cring_,
                                        strata::core::kCoupledHistCap, d.cs_);
                }
            }
        }
        gather_rows_indirect_f32(st.d_f_R_src, st.Rin, n_front, HCN, d.cs_);
        prefix_ok = record_front_merged(d, st, n_front, st.d_f_tok, st.d_f_step, st.d_f_pos, st.d_f_pos_kv,
                                        st.Rin, /*write_committed_kv=*/true, /*ephemeral_draft_step=*/-1,
                                        n_slots, slot_front_off, slot_t_acc, states_acc,
                                        indirect ? st.d_f_pools : nullptr, /*use_q8_hc_bm=*/true, d.cs_, err,
                                        (indirect && use_host_q4_mirror) ? st.d_f_host_q4 : nullptr);
        if (prefix_ok) {
            prefix_ok = cuda::try_mtp_full_chain_cond_gate_agx(
                m_all_matched_dev, static_cast<unsigned long long>(cond_h), static_cast<void*>(d.cs_));
        }
        }

        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        const cudaGraphNode_t* raw_deps = nullptr;
        size_t n_deps = 0;
        const cudaError_t de = mtp_cond_capture_deps(d.cs_, &cst, &raw_deps, &n_deps);
        std::vector<cudaGraphNode_t> prev_deps;
        if (de == cudaSuccess && raw_deps != nullptr && n_deps > 0) {
            prev_deps.assign(raw_deps, raw_deps + n_deps);
        }
        cudaGraph_t cap_out = nullptr;
        ce = cudaStreamEndCapture(d.cs_, &cap_out);
        if (cap_out != nullptr && cap_out != root_g) (void) cudaGraphDestroy(cap_out);
        if (!prefix_ok || de != cudaSuccess || ce != cudaSuccess || prev_deps.empty()) {
            return fail("EndCapture(root)", ce != cudaSuccess ? ce : de);
        }

        // 2. Add CU_GRAPH_COND_TYPE_IF node depending on prefix + gate node.
        cudaGraphNodeParams cparams{};
        cparams.type = cudaGraphNodeTypeConditional;
        cparams.conditional.handle = cond_h;
        cparams.conditional.type = cudaGraphCondTypeIf;
        cparams.conditional.size = 1;
        cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
        ce = cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), nullptr, prev_deps.size(), &cparams);
#else
        ce = cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), prev_deps.size(), &cparams);
#endif
        if (ce != cudaSuccess) return fail("cudaGraphAddNode(IF)", ce);

        // 3. Capture WideLaunchBundle (d=1..n_drafts) into conditional IF body (runs ONLY when all_matched == 0).
        cudaGraph_t body_g = cparams.conditional.phGraph_out[0];
        ce = cudaStreamBeginCaptureToGraph(d.cs_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) return fail("BeginCaptureToGraph(body)", ce);

        bool body_ok = false;
        {
        const ScopedCaptureRelaxed relax_guard;
        cuda::mtp_compact_accepted_rows_agx(st.d_acc_idx, n_slots,
                                            st.R, st.inj, st.mixed, st.xq,
                                            d.R_, d.inj_, d.mixed_, rest_xq,
                                            static_cast<int>(HCN), static_cast<int>(HC),
                                            static_cast<int>(N), q8_row_bytes, d.cs_);
        body_ok = record_rest_slots_overlay(d, st, n_slots, st.d_steps[0].d_step, st.d_steps[0].d_step,
                                            st.d_steps[0].d_pos,
                                            states_acc, slot_ptrs, any_coupled, d.cs_, err,
                                            sl_win, sl_cap, /*out_step=*/0, /*n_draft_kv=*/0,
                                            has_floor ? st.d_acc_floor : nullptr,
                                            indirect ? st.d_acc_pools : nullptr, kv_mode, kv_fp8,
                                            /*write_mapped_out=*/false);
        for (int ds = 1; body_ok && ds < n_drafts; ++ds) {
            if (cudaMemcpyAsync(st.d_d_tok, d.out_ids_, static_cast<size_t>(n_slots) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                cudaMemcpyAsync(st.Rin, d.R_, static_cast<size_t>(n_slots) * static_cast<size_t>(HCN) * sizeof(float),
                                cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess) {
                err = std::string("mtp full-chain cond: chain step D2D failed: ") + cudaGetErrorString(cudaGetLastError());
                body_ok = false;
                break;
            }
            const auto& dm = st.d_steps[static_cast<size_t>(ds)];
            const int32_t* ps_d = dm.d_pos;
            const int32_t* pskv_d = dm.d_pos_kv;
            int32_t* st_c_d = dm.c_step;
            const int32_t* st_d_d = dm.d_step;
            body_ok = record_front_merged(d, st, n_slots, st.d_d_tok, nullptr, ps_d, pskv_d, st.Rin,
                                          /*write_committed_kv=*/false, /*ephemeral_draft_step=*/ds - 1,
                                          n_slots, nullptr, nullptr, states_acc, nullptr,
                                          /*use_q8_hc_bm=*/true, d.cs_, err);
            if (body_ok) {
                if (cudaMemcpyAsync(d.R_, st.R, static_cast<size_t>(n_slots) * static_cast<size_t>(HCN) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                    cudaMemcpyAsync(d.inj_, st.inj, static_cast<size_t>(n_slots) * static_cast<size_t>(HC) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                    cudaMemcpyAsync(d.mixed_, st.mixed, static_cast<size_t>(n_slots) * static_cast<size_t>(N) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess ||
                    cudaMemcpyAsync(rest_xq, st.xq, static_cast<size_t>(n_slots) * static_cast<size_t>(q8_row_bytes),
                                    cudaMemcpyDeviceToDevice, d.cs_) != cudaSuccess) {
                    err = std::string("mtp full-chain cond: front->rest D2D failed: ") + cudaGetErrorString(cudaGetLastError());
                    body_ok = false;
                    break;
                }
                body_ok = record_rest_slots_overlay(d, st, n_slots, st_c_d, st_d_d, ps_d, states_acc, slot_ptrs,
                                                    any_coupled, d.cs_, err,
                                                    sl_win, sl_cap, /*out_step=*/ds, /*n_draft_kv=*/ds,
                                                    has_floor ? st.d_acc_floor : nullptr,
                                                    indirect ? st.d_acc_pools : nullptr, kv_mode, kv_fp8,
                                                    /*write_mapped_out=*/false);
            }
        }
        }

        cudaGraph_t body_out = nullptr;
        ce = cudaStreamEndCapture(d.cs_, &body_out);
        if (body_out != nullptr && body_out != body_g) (void) cudaGraphDestroy(body_out);
        if (!body_ok || ce != cudaSuccess) return fail("EndCapture(body)", ce);

        cudaGraphExec_t exec = nullptr;
        ce = cudaGraphInstantiate(&exec, root_g, 0);
        if (ce != cudaSuccess) return fail("cudaGraphInstantiate", ce);

        (void) cudaGraphDestroy(root_g);
        if (cudaGraphUpload(exec, d.cs_) != cudaSuccess) {
            (void) cudaGetLastError();
        } else if (!mtp_fast_stage_enabled_agx()) {
            if (cudaStreamSynchronize(d.cs_) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }

        MtpFullChainCondGraph entry{};
        entry.exec = static_cast<void*>(exec);
        entry.cond_handle = static_cast<unsigned long long>(cond_h);
        entry.device = d.device_;
        const int slot = st.full_chain_cond_cache_n++;
        st.full_chain_cond_cache[static_cast<size_t>(slot)] = {key, entry, ++st.full_chain_cond_tick};
        st.full_chain_cond_last_hit = slot;
        out_exec = exec;
        return true;
#else
        (void) d; (void) st; (void) key; (void) n_front; (void) n_slots; (void) n_drafts;
        (void) slot_front_off; (void) slot_t_acc; (void) states_acc; (void) slot_ptrs;
        (void) any_coupled; (void) sl_win; (void) sl_cap; (void) has_floor; (void) indirect;
        (void) use_host_q4_mirror; (void) kv_mode; (void) kv_fp8; (void) m_all_matched_dev;
        (void) out_exec; (void) out_cap_err;
        err = "mtp full-chain cond: requires CUDA >= 12.4";
        return false;
#endif
    }

    static int try_launch_full_chain_cond_wide(
        strata::core::MtpDrafter& d,
        const strata::core::MtpDrafter::BatchSlotDraft* items,
        int n_items, int n_drafts,
        const uint32_t* m_all_matched_dev,
        void* wait_res_ev, void* wait_sam_ev, void* done_ev,
        int32_t* pinned_out_drafts, float* pinned_out_probs,
        int* out_rank_for_item, int& out_stride,
        std::string& err,
        bool skip_can_draft_check = false) {
        if (!cuda::mtp_full_chain_cond_graph_supported_agx() ||
            items == nullptr || n_items < 2 || n_items > kMtpMergedMaxSlots ||
            n_drafts < 1 || n_drafts > 5 ||
            m_all_matched_dev == nullptr || wait_sam_ev == nullptr || done_ev == nullptr ||
            pinned_out_drafts == nullptr || pinned_out_probs == nullptr || out_rank_for_item == nullptr) {
            return -1;
        }
        if (catchup_all_env() || strata::core::MtpDrafter::top2_env()) return -1;
        for (int i = 0; i < n_items; ++i) {
            const strata::core::MtpDrafter* sl = items[i].slot;
            if (sl == nullptr) return -1;
            if (sl->coupled_active_ &&
                (sl->cparams_ == nullptr || sl->cring_ == nullptr || sl->cscratch_ == nullptr ||
                 sl->max_t_ < n_drafts)) {
                return -1;
            }
        }

        const strata::core::OnDevice on_d(d.device_);
        if (!d.decode_ready(err)) return 0;
        if (!skip_can_draft_check && !d.can_draft_slots(items, n_items, n_drafts)) return -1;
        if (!d.drain_pending(err)) return 0;
        if (!d.ensure_batch_mtp_buffers(err, items[0].slot->cap_)) return 0;

        const int64_t NH = d.g_->n_head;
        const int64_t NKV = d.g_->n_head_kv;
        const int64_t HCN = d.g_->hc * d.g_->n_embd;
        const int M = d.bm_max_t_;
        const int xq_cap = (d.bm_xq_ != nullptr) ? M : std::max(8, d.max_t_);
        const int max_rest = mtp_merged_max_rest_slots(
            std::min(M, xq_cap), strata::kernels::kWindowMaxT, static_cast<int>(d.ss_->k));
        if (max_rest < 2) return -1;

        MtpMergedPassState* st = ensure_state(d, kMtpMergedMaxFrontT, std::max(max_rest, kMtpMergedMaxSlots), err);
        if (st == nullptr) return 0;

        int order[kMtpMergedMaxSlots]{};
        for (int i = 0; i < n_items; ++i) order[i] = i;
        std::sort(order, order + n_items, [&](int a, int b) { return items[a].slot < items[b].slot; });

        int keeps_sorted[kMtpMergedMaxSlots]{};
        for (int i = 0; i < n_items; ++i) keeps_sorted[i] = items[order[i]].keep;
        MtpMergedChunkSlice slices[kMtpMergedMaxSlots]{};
        const int n_slices = partition_merged_chunks_into(
            keeps_sorted, n_items, max_rest, slices, kMtpMergedMaxSlots, st->cap_front);
        if (n_slices != 1) return -1;

        const bool fast_stage = mtp_fast_stage_enabled_agx();
        const bool native_rope_on = strata::kernels::native_rope_enabled();
        const int chunk = slices[0].count;
        const int64_t sl_win = items[0].slot->window_;
        const int64_t sl_cap = items[0].slot->cap_;
        static const bool split_attn_on = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const int S = st->cap_slots;
        const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());

        strata::core::QsaState* states_acc[kMtpMergedMaxSlots]{};
        strata::core::MtpDrafter* slot_ptrs[kMtpMergedMaxSlots]{};
        uintptr_t state_ptrs_u[kMtpMergedMaxSlots]{};
        uintptr_t slot_tagged_u[kMtpMergedMaxSlots]{};
        int slot_front_off[kMtpMergedMaxSlots]{};
        int slot_t_acc[kMtpMergedMaxSlots]{};
        bool any_host_spill = false;
        bool all_q4_host_indirect_ok = true;
        bool any_kv_hybrid = false;
        bool all_same_kv = true;
        bool kv_fp8 = false;
        bool any_kv_fp8 = false;
        bool has_floor = false;
        bool any_coupled = false;

        int front_cursor = 0;
        for (int i = 0; i < chunk; ++i) {
            const auto& it = items[order[i]];
            strata::core::QsaState* st_i = &it.slot->kv_state_rw();
            states_acc[i] = st_i;
            slot_ptrs[i] = it.slot;
            state_ptrs_u[i] = reinterpret_cast<uintptr_t>(st_i);
            const uint64_t cp_tag = (it.slot->coupled_active_ ? 1ull : 0ull) |
                                    (it.slot->m_q_ != nullptr ? 2ull : 0ull);
            slot_tagged_u[i] = reinterpret_cast<uintptr_t>(it.slot) ^ static_cast<uintptr_t>(cp_tag);
            slot_front_off[i] = front_cursor;
            slot_t_acc[i] = it.keep;
            front_cursor += it.keep;
            if (it.slot->coupled_active_) any_coupled = true;
            if (st_i->host.k_pool != nullptr || st_i->host.k_q != nullptr || st_i->host.k_q4 != nullptr)
                any_host_spill = true;
            if (st_i->kv_hybrid) any_kv_hybrid = true;
            const bool fp8_i = strata::kernels::qsa_pools_fp8(strata::core::qsa_attn_pools(*st_i));
            any_kv_fp8 |= fp8_i;
            if (!mtp_slot_q4_indirect_host_ok_agx(
                    st_i->kv_mode, st_i->host.k_q4, st_i->host.v_q4,
                    st_i->host_device_base, st_i->host_cpu_base,
                    st_i->kv_q4, st_i->kv_int8, fp8_i, st_i->kv_hybrid)) {
                all_q4_host_indirect_ok = false;
            }
            if (i == 0) {
                kv_fp8 = fp8_i;
            } else if (st_i->kv_q4 != states_acc[0]->kv_q4 || st_i->kv_int8 != states_acc[0]->kv_int8 ||
                       st_i->kv_rot != states_acc[0]->kv_rot || fp8_i != kv_fp8) {
                all_same_kv = false;
            }
            if (it.slot->cell_floor() > 0) has_floor = true;
        }
        const int n_front = front_cursor;
        const int kv_mode = strata::core::mtp_indirect::attn_kv_mode_of(states_acc[0]->kv_q4, states_acc[0]->kv_int8);
        const uint32_t kv_tag = strata::core::mtp_indirect::kv_mode_tag(
            states_acc[0]->kv_q4, states_acc[0]->kv_int8, kv_fp8, states_acc[0]->kv_rot);
        const bool eff_host_spill = any_host_spill && !(fast_stage && all_q4_host_indirect_ok);
        const bool front_kv_indirect =
            (fast_stage || !any_coupled) &&
            strata::core::mtp_indirect::can_use_indirect_pools(
                /*mode=*/1, /*buffers_ready=*/true, eff_host_spill, any_kv_hybrid, all_same_kv,
                native_rope_on, split_attn_on, d.bm_indirect_disabled_, any_kv_fp8);
        const bool use_host_q4_mirror = front_kv_indirect && fast_stage && d.st_.kv_q4;

        // Strictly committed prefix SharedKvPool write preparation (ZERO speculative draft pages)
        int64_t chunk_need = 0;
        strata::core::SharedKvArena* chunk_arena = nullptr;
        for (int i = 0; i < chunk; ++i) {
            const auto& it = items[order[i]];
            const strata::core::QsaState& st_i = *states_acc[i];
            if (st_i.shared_kv && st_i.shared_kv->arena) {
                chunk_arena = st_i.shared_kv->arena.get();
                const int64_t est = strata::core::shared_kv_estimate_write_pages(*st_i.shared_kv, it.pos0, it.keep);
                if (est < 0) { err = "shared_kv_pool: invalid full-chain cond MTP write range"; return 0; }
                chunk_need += est;
            }
        }
        if (chunk_arena != nullptr && chunk_need > chunk_arena->free_pages()) {
            err = "shared_kv_pool: out of physical pages (full-chain cond MTP needs " + std::to_string(chunk_need) +
                  ", " + std::to_string(chunk_arena->free_pages()) + " free)";
            return 0;
        }
        for (int i = 0; i < chunk; ++i) {
            const auto& it = items[order[i]];
            strata::core::QsaState& st_i = *states_acc[i];
            if (st_i.shared_kv &&
                !strata::core::shared_kv_prepare_write(*st_i.shared_kv, it.pos0, it.keep, d.cs_, err)) {
                (void) cudaStreamSynchronize(d.cs_);
                return 0;
            }
        }

        const int tier_tag = d.vocab_tier_.enabled() ? d.vocab_tier_.active_tier : 0;
        const MtpBatchGraphKey gkey = mtp_make_full_chain_cond_graph_key_agx(
            front_kv_indirect, any_coupled, n_front, chunk, n_drafts,
            kv_tag, tier_tag, has_floor, sl_win, sl_cap,
            reinterpret_cast<uintptr_t>(m_all_matched_dev),
            state_ptrs_u, slot_t_acc, slot_tagged_u);

        cudaGraphExec_t exec = nullptr;
        bool cap_err = false;
        if (!capture_full_chain_cond_batch_slots(d, *st, gkey, n_front, chunk, n_drafts,
                                                 slot_front_off, slot_t_acc, states_acc, slot_ptrs,
                                                 any_coupled, sl_win, sl_cap, has_floor, front_kv_indirect,
                                                 use_host_q4_mirror, kv_mode, kv_fp8, m_all_matched_dev,
                                                 exec, err, &cap_err)) {
            if (is_mtp_fatal_hw_or_oom_error_agx(err)) return 0;
            const bool can_fb = cap_err || is_mtp_capture_fallback_error_agx(err) ||
                                err.find("requires CUDA") != std::string::npos ||
                                err.find("not supported") != std::string::npos ||
                                err.find("unsupported") != std::string::npos ||
                                err.find("unavailable") != std::string::npos;
            if (can_fb) {
                err.clear();
                return -1;
            }
            return 0;
        }

        // Stage batch metadata into an idle pinned ring slot and enqueue one stream-ordered H2D copy
        // BEFORE waiting on `wait_res_ev`/`wait_sam_ev` and launching `exec` (0 CPU sync on `prev_ev`!).
        const int stage_slot = st->acquire_batch_stage_slot();
        const MtpMergedPassState::BatchStagePtrs& sp = st->h_batch_stage[static_cast<size_t>(stage_slot)];
        int32_t* const f_pos_dst = (fast_stage && native_rope_on) ? nullptr : sp.f_pos;
        for (int i = 0; i < chunk; ++i) {
            const auto& it = items[order[i]];
            const int off = slot_front_off[i];
            const strata::kernels::QsaAttnPools pool_i = strata::core::qsa_attn_pools(*states_acc[i]);
            const MtpIndirectHostQ4 host_q4_i =
                (states_acc[i]->host.k_q4 != nullptr)
                    ? MtpIndirectHostQ4{states_acc[i]->host.k_q4, states_acc[i]->host.v_q4}
                    : MtpIndirectHostQ4{nullptr, nullptr};
            for (int k = 0; k < it.keep; ++k) {
                const int r = off + k;
                sp.f_tok[r] = it.tokens[k];
                put_step_row(sp.f_step, f_pos_dst, sp.f_pos_kv, r, it.pos0 + k, NH, NKV);
                sp.f_R_src[r] = it.R_rows + static_cast<size_t>(k) * HCN;
                if (front_kv_indirect) {
                    sp.f_pools[r] = pool_i;
                    if (use_host_q4_mirror) sp.f_host_q4[r] = host_q4_i;
                }
            }
            const int a = it.keep - 1;
            sp.acc_idx[i] = off + a;
            sp.acc_floor[i] = static_cast<int32_t>(std::min<int64_t>(it.slot->cell_floor(), 0x7fffffff));
            if (front_kv_indirect) sp.acc_pools[i] = pool_i;
            for (int ds = 0; ds < n_drafts; ++ds) {
                const auto& dm = sp.steps[static_cast<size_t>(ds)];
                put_step_row(dm.d_step, dm.d_pos, dm.d_pos_kv, i,
                             strata::core::coupled_draft_cell(it.pos0, a, ds), NH, NKV);
                put_step_row(dm.c_step, nullptr, nullptr, i, it.pos0 + a, NH, NKV);
            }
        }
        const uint8_t* const h_stage_src =
            st->h_batch_stage_ring + static_cast<size_t>(stage_slot) * static_cast<size_t>(st->batch_stage_bytes);
        const size_t active_stage_bytes = static_cast<size_t>(
            st->batch_stage_layout.active_bytes(n_drafts, fast_stage, native_rope_on, kMergedStepMaxJ));
        if (cudaMemcpyAsync(st->d_stage_begin, h_stage_src, active_stage_bytes,
                            cudaMemcpyHostToDevice, d.cs_) != cudaSuccess ||
            cudaEventRecord(st->batch_stage_ev[static_cast<size_t>(stage_slot)], d.cs_) != cudaSuccess) {
            err = std::string("mtp full-chain cond stage H2D: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        st->batch_stage_ev_rec[static_cast<size_t>(stage_slot)] = 1;

        // Order `d.cs_` behind BOTH group residual arrival (`wait_res_ev`) AND GPU SAM lookup completion
        // (`wait_sam_ev`, cross-device safe without P2P so `h_sam_grp[gi].all_matched` is visible via ld.global.cv).
        if (wait_res_ev != nullptr &&
            cudaStreamWaitEvent(d.cs_, static_cast<cudaEvent_t>(wait_res_ev), 0) != cudaSuccess) {
            err = std::string("mtp full-chain cond wait_res_ev: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        if (cudaStreamWaitEvent(d.cs_, static_cast<cudaEvent_t>(wait_sam_ev), 0) != cudaSuccess) {
            err = std::string("mtp full-chain cond wait_sam_ev: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }

        if (env().mtp_reuse_qsa_index && st->d_qsa_sel_slots != nullptr) {
            for (int i = 0; i < chunk; ++i) {
                const auto& it = items[order[i]];
                int32_t* dst_sel = st->d_qsa_sel_slots + static_cast<size_t>(i) * cuda::kMtpQsaReuseTotalInts;
                cudaError_t qce = cudaSuccess;
                if (it.slot->qsa_sel_row_ != nullptr && it.slot->qsa_sel_cap_ > 0) {
                    const int cp_n = std::min(it.slot->qsa_sel_cap_, 2051);
                    qce = cudaMemcpyAsync(dst_sel, it.slot->qsa_sel_row_, static_cast<size_t>(cp_n) * sizeof(int32_t),
                                          cudaMemcpyDeviceToDevice, d.cs_);
                    if (qce == cudaSuccess && cp_n < cuda::kMtpQsaReuseHalfInts) {
                        qce = cudaMemsetAsync(dst_sel + cp_n, 0xff,
                                              static_cast<size_t>(cuda::kMtpQsaReuseHalfInts - cp_n) * sizeof(int32_t),
                                              d.cs_);
                    }
                    if (qce == cudaSuccess) {
                        qce = cudaMemsetAsync(dst_sel + cuda::kMtpQsaReuseCountIdx, 0xff, sizeof(int32_t), d.cs_);
                    }
                } else {
                    qce = cudaMemsetAsync(dst_sel, 0xff,
                                          static_cast<size_t>(cuda::kMtpQsaReuseTotalInts) * sizeof(int32_t),
                                          d.cs_);
                }
                if (qce != cudaSuccess) {
                    err = std::string("mtp full-chain qsa_sel stage failed: ") + cudaGetErrorString(qce);
                    (void) cudaGetLastError();
                    return 0;
                }
            }
        }
        if (any_coupled) std::atomic_thread_fence(std::memory_order_seq_cst);

        if (cudaGraphLaunch(exec, d.cs_) != cudaSuccess) {
            err = std::string("mtp full-chain cond launch: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        const size_t n_out_bytes = static_cast<size_t>(n_drafts) * static_cast<size_t>(S) * sizeof(int32_t);
        const size_t out_block_bytes =
            static_cast<size_t>(kMergedStepMaxJ) * static_cast<size_t>(S) * sizeof(int32_t);
        const bool packed_d2h =
            fast_stage &&
            (reinterpret_cast<const uint8_t*>(st->d_out_probs) ==
             reinterpret_cast<const uint8_t*>(st->d_out_ids) + out_block_bytes) &&
            (reinterpret_cast<const uint8_t*>(pinned_out_probs) ==
             reinterpret_cast<const uint8_t*>(pinned_out_drafts) + out_block_bytes);
        const bool d2h_ok = packed_d2h
            ? (cudaMemcpyAsync(pinned_out_drafts, st->d_out_ids,
                               out_block_bytes + n_out_bytes,
                               cudaMemcpyDeviceToHost, d.cs_) == cudaSuccess)
            : (cudaMemcpyAsync(pinned_out_drafts, st->d_out_ids, n_out_bytes,
                               cudaMemcpyDeviceToHost, d.cs_) == cudaSuccess &&
               cudaMemcpyAsync(pinned_out_probs, st->d_out_probs, n_out_bytes,
                               cudaMemcpyDeviceToHost, d.cs_) == cudaSuccess);
        if (!d2h_ok ||
            cudaEventRecord(static_cast<cudaEvent_t>(done_ev), d.cs_) != cudaSuccess) {
            err = std::string("mtp full-chain cond D2H/event: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
        (void) cudaStreamQuery(d.cs_);
        {
            static std::atomic<bool> s_logged_full_chain{false};
            if (!s_logged_full_chain.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] mtp_full_chain_graph: active (dev=%d, slots=%d, drafts=%d)\n",
                             d.device_, chunk, n_drafts);
            }
        }
        for (int i = 0; i < chunk; ++i) {
            const int orig_idx = order[i];
            out_rank_for_item[orig_idx] = i;
            ++items[orig_idx].slot->rounds;
        }
        out_stride = S;
        return 1;
    }

    static void on_destroy(strata::core::MtpDrafter& d) noexcept {
        MtpMergedPassState* st = mtp_ext_merged_state_peek_agx(d.agx_);
        if (st != nullptr) {
            st->cleanup(d.cs_);
            delete st;
            mtp_ext_merged_state_agx(d.agx_) = nullptr;
        }
    }
};

// =================================================================================================
// Public Sidecar Entry Points
// =================================================================================================

void mtp_merged_on_destroy_agx(strata::core::MtpDrafter& d) noexcept {
    MtpMergedPassFriend::on_destroy(d);
}

bool mtp_merged_or_wide_slots_needed_agx(const strata::core::MtpDrafter::BatchSlotDraft* items,
                                         int n_items) noexcept {
    if (items == nullptr || n_items < 2) return false;
    if (env().mtp_merged_catchup_draft) return true;
    return env().mtp_chain_wide && MtpMergedPassFriend::any_slot_coupled(items, n_items);
}

int mtp_try_draft_single_merged_agx(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                    int64_t p, int a, int32_t* drafts, std::string& err,
                                    float* probs, float min_p, int* n_drafts,
                                    strata::core::MtpDrafter::DraftResult* result) {
    // Guard against solo C1 hijack (+20-35% C1 regression): solo single-slot drafting stays on
    // zero-overhead upstream MtpDrafter::draft; merged pass is strictly multi-slot (n_items >= 2).
    (void) d; (void) T; (void) tokens; (void) p; (void) a; (void) drafts; (void) err;
    (void) probs; (void) min_p; (void) n_drafts; (void) result;
    return -1;
}

int mtp_try_draft_long_merged_agx(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                  int64_t p, int a, int32_t* drafts, std::string& err,
                                  float* probs, float min_p, int* n_drafts,
                                  strata::core::MtpDrafter::DraftResult* result) {
    (void) d; (void) T; (void) tokens; (void) p; (void) a; (void) drafts; (void) err;
    (void) probs; (void) min_p; (void) n_drafts; (void) result;
    return -1;
}

bool mtp_prepare_chain_merged_agx(strata::core::MtpDrafter& d, std::string& err) {
    // Solo chain_launch stays on upstream path; avoid capturing unused solo merged graphs.
    (void) d; (void) err;
    return true;
}

int mtp_try_chain_launch_merged_agx(strata::core::MtpDrafter& d, int T, const int32_t* tokens,
                                    int64_t p, int a, const int32_t* force, int n_force,
                                    int n_out, int n_early, std::string& err) {
    (void) d; (void) T; (void) tokens; (void) p; (void) a; (void) force; (void) n_force;
    (void) n_out; (void) n_early; (void) err;
    return -1;
}

int mtp_try_chain_extend_merged_agx(strata::core::MtpDrafter& d, int n_out, std::string& err) {
    (void) d; (void) n_out; (void) err;
    return -1;
}

int mtp_try_draft_slots_merged_agx(strata::core::MtpDrafter& d,
                                   const strata::core::MtpDrafter::BatchSlotDraft* items,
                                   int n_items, std::string& err, int n_drafts) {
    if (n_items < 2) return -1;
    return MtpMergedPassFriend::try_draft_slots(d, items, n_items, err, n_drafts);
}

int mtp_launch_wide_slots_async_agx(strata::core::MtpDrafter& d,
                                    const strata::core::MtpDrafter::BatchSlotDraft* items,
                                    int n_items, int n_drafts,
                                    void* wait_ev, void* done_ev,
                                    int32_t* pinned_out_drafts, float* pinned_out_probs,
                                    int* out_rank_for_item, int& out_stride,
                                    std::string& err,
                                    bool skip_can_draft_check) {
    if (n_items < 2) return -1;
    return MtpMergedPassFriend::try_draft_slots_core(
        d, items, n_items, err, n_drafts, /*async_mode=*/true,
        wait_ev, done_ev, pinned_out_drafts, pinned_out_probs, out_rank_for_item, &out_stride,
        skip_can_draft_check);
}

int mtp_try_launch_cond_sam_handoff_agx(strata::core::MtpDrafter& d,
                                        const GpuSamTrieDevView& sam_view,
                                        GpuSamLookupBatch* m_sam_lb,
                                        const float* src_rows,
                                        const int32_t* tokens,
                                        int64_t p, int keep, int n_out,
                                        void* wait_ev, void* done_ev,
                                        bool (*on_ready_ingest)(void* ctx, void* stream, std::string& err),
                                        void* on_ready_ctx,
                                        std::string& err) noexcept {
    try {
        return MtpMergedPassFriend::try_launch_cond_sam_handoff(
            d, sam_view, m_sam_lb, src_rows, tokens, p, keep, n_out, wait_ev, done_ev,
            on_ready_ingest, on_ready_ctx, err);
    } catch (const std::exception& e) {
        err = std::string("mtp cond-sam: ") + e.what();
        return 0;
    }
}

int mtp_try_launch_full_chain_cond_wide_agx(strata::core::MtpDrafter& d,
                                            const strata::core::MtpDrafter::BatchSlotDraft* items,
                                            int n_items, int n_drafts,
                                            const uint32_t* m_all_matched_dev,
                                            void* wait_res_ev, void* wait_sam_ev, void* done_ev,
                                            int32_t* pinned_out_drafts, float* pinned_out_probs,
                                            int* out_rank_for_item, int& out_stride,
                                            std::string& err,
                                            bool skip_can_draft_check) noexcept {
    try {
        return MtpMergedPassFriend::try_launch_full_chain_cond_wide(
            d, items, n_items, n_drafts, m_all_matched_dev, wait_res_ev, wait_sam_ev, done_ev,
            pinned_out_drafts, pinned_out_probs, out_rank_for_item, out_stride, err,
            skip_can_draft_check);
    } catch (const std::exception& e) {
        err = std::string("mtp full-chain cond: ") + e.what();
        return 0;
    }
}

}  // namespace strata::agx
