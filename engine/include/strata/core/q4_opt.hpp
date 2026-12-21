// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B (q4_lite shape) decode / prefill speed-ups ported from alesha-pro/Strata qwen4-opt (0d42d69f1a).
//
// STRATA_Q4_OPT is defined by cmake/strata_geometry.cmake for the q4_lite shape only.  Every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...)
// leaves it undefined and compiles the text it had before: the changes sit inside #ifdef STRATA_Q4_OPT, and `q4_opt_enabled()` is a constant false there.
// In a q4_lite build STRATA_Q4_OPT=0 in the environment switches the changes off again (the unpatched engine's paths, for an A/B on the same binary).
//
// On HIP the paths are OFF at run time except on the cards that switch them on: the STRATA_RDNA23 cards (rdna23_active(), strata/core/rdna23_opt.hpp) and, in a build
// with -DSTRATA_HALO_Q4_BUILD=ON (off by default), the Strix Halo with STRATA_HALO_Q4=1 (gfx1151, 40 CUs, integrated: strata/core/halo_q4.hpp).  A gfx1100 or any
// other card running that binary takes the paths it took before.  STRATA_HALO_Q4_EXACT=1 keeps the bitwise parts only (the 256 x 8 router on the
// logits rounds its weights differently from router_top10: q4_router_fast is false there).
#pragma once

#include "strata/core/q4_arch_switch.hpp"

#include <cstdlib>
#ifdef STRATA_Q4_OPT
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#endif

#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/r9700_q4.hpp"
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
#include "strata/core/halo_q4.hpp"
#endif
#endif

namespace strata::core {

#if defined(STRATA_Q4_OPT)
inline bool q4_opt_enabled() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // The HIP q4_lite build defines STRATA_Q4_OPT only so the STRATA_RDNA23 cards (RX 7900 XT, RX 6700 XT) can take these paths: on HIP they are on
    // only where rdna23_active() says so, and STRATA_Q4_OPT=0 switches them off there.  Every other AMD card runs what a build without the macro ran
    // (0.1.75.1), whatever STRATA_Q4_OPT says; the compile-time-only sites (native_bf16.cu, verify_kernels.cu) ask this through their `fast` bits.
    static const bool env_off = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        return v != nullptr && v[0] == '0';
    }();
    if (env_off) return false;
    if (strata::core::rdna23_active()) return true;
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact()) return true;
    if (strata::core::q4_arch_enabled()) return true;
#if defined(STRATA_HALO_Q4_BUILD)
    return strata::core::halo_q4_active();   // the Strix Halo (STRATA_HALO_Q4=1 on a gfx1151, 40 CUs, integrated); a build without STRATA_HALO_Q4_BUILD never asks
#else
    return false;
#endif
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_OPT"); return v == nullptr || v[0] != '0'; }();
    return on;
#endif
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

/// a q4_lite speed-up that does not round exactly as the path it replaces: on CUDA whenever q4_opt_enabled() (as before); on the HIP Strix Halo build
/// not under STRATA_HALO_Q4_EXACT=1, and under STRATA_Q4_ARCH=1 not under STRATA_Q4_ARCH_EXACT=1 / STRATA_EXACT=1
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !halo_q4_exact() && !r9700_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !r9700_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#else
inline bool q4_opt_lossy() { return q4_opt_enabled() && !(q4_arch_enabled() && q4_arch_exact()); }
#endif

/// the 256 experts / top-8 router shape of Qwen4-35B-A3B (the fused router and plan kernels exist for this shape only).  The router on the logits
/// picks the same experts as router_top10 but its weights are within fp32 rounding of it: a lossy part.
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_lossy() && n_expert == 256 && k == 8; }

#ifdef STRATA_Q4_OPT
inline bool q4_gdn_inline_commit() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GDN_INLINE_COMMIT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool q4_moe_nc8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_MOE_NC8");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_dedup_qsa_proj() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_DEDUP_QSA_PROJ");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_c1_route_plan() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_C1_ROUTE_PLAN");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool q4_mtp_hc_q8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_MTP_HC_Q8");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool q4_gdn_state_bf16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GDN_STATE_BF16");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_mtp_quad_fast_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_MTP_QUAD_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_pmtp_launch_first_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_PMTP_LAUNCH_FIRST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_moe_nc8_down_only() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_MOE_NC8_DOWN_ONLY");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_gdn_t2_skip_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GDN_T2_SKIP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on && !q4_gdn_state_bf16_enabled();
}

/// Opt-in (STRATA_QWEN4_GDN_PINGPONG=1, default 0): zero-copy 2-buffer (S + conv4) GDN ping-pong
/// for T<=2 speculative decode (skips gdn_step_commit_layers_meta & gdn_conv_commit_layers_meta
/// D2D/replay work at 0-ULP bitwise parity; CPU-authoritative cur_buf broadcast across PP4).
inline bool qwen4_gdn_pingpong_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GDN_PINGPONG");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on && !q4_gdn_state_bf16_enabled();
#endif
}

/// Opt-in (STRATA_QWEN4_INGRAPH_ZERO_EPOCH=1, default 0): replace per-step host cudaMemsetAsync
/// calls on decode scratch/reject-cleanse buffers with 1 single-CTA uint4 zeroing kernel node
/// inside the captured CUDA graph (with monotonic epoch guard).
inline bool qwen4_ingraph_zero_epoch_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_INGRAPH_ZERO_EPOCH");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
#endif
}

inline bool qwen4_gr_fuse_zero_ulp_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GR_FUSE_ZERO_ULP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_gr_up_zero_ulp_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GR_UP_ZERO_ULP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_graph_collapse_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GRAPH_COLLAPSE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline bool qwen4_split_head_host_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_SPLIT_HEAD_HOST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

/// Opt-in (STRATA_QWEN4_FRONTIER_ZERO=1, default 0): boot-zero full QSA KV + idx_pooled pools once
/// at init, then on slot reset/hydrate/truncate/advance zero only the [L .. ceil(L, 256) + 256)
/// frontier guard band (with per-slot dirty high-water-mark tracking and per-step MTP reject cleanse).
inline bool qwen4_frontier_zero_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_FRONTIER_ZERO");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
#endif
}

/// Opt-in (STRATA_QWEN4_PF_CKPT_ASYNC_D2H=1, default 0): per-stage VRAM-shadow + sliced D2H
/// asynchronous GDN/QSA checkpoint capture during multi-GPU prefill (0-ULP, zero compute-stream drain).
inline bool qwen4_pf_ckpt_async_d2h_enabled() {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_PF_CKPT_ASYNC_D2H");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
#endif
}

/// Opt-in (STRATA_QWEN4_BATCH_GROUP_GRAPHS=1, default 0): bounded batch-group CUDA graphs
/// across Verifier (tiered verify + single standalone collapsed commit), 1D indirect Batch-MTP
/// on GPU1 via mtp_gather_R_meta + sentinel page, dummy-row expert_id=-1 / slot_id=-1 masking,
/// boot PinnedPool, and >= 768 MiB per-device tier pre-warm.
inline bool qwen4_batch_group_graphs_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_BATCH_GROUP_GRAPHS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
#endif
}

/// Opt-in (STRATA_QWEN4_SHORT_CKPT_GATE=512 or =1 with STRATA_QWEN4_SHORT_CKPT_MIN_TOKENS=512, default 0):
/// returns the minimum token threshold (0 = disabled) below which non-pinned turn_at/message_at
/// checkpoints and short-slot checkpoints/eviction parks are skipped (0 D2H), while deleting the
/// serial 4-GPU cudaDeviceSynchronize() loop in slot_checkpoint and tracking gpu_pos vs ckpt_pos.
inline int64_t qwen4_short_ckpt_gate_tokens() {
#if defined(STRATA_GPU_METAL)
    return 0;
#else
    static const int64_t thresh = []() -> int64_t {
        const char* v = std::getenv("STRATA_QWEN4_SHORT_CKPT_GATE");
        if (v == nullptr || v[0] == '\0') return 0;
        const int64_t gate = std::atoll(v);
        if (gate <= 0) return 0;
        if (gate > 1) return gate;
        const char* mv = std::getenv("STRATA_QWEN4_SHORT_CKPT_MIN_TOKENS");
        if (mv != nullptr && mv[0] != '\0') {
            const int64_t m = std::atoll(mv);
            if (m > 0) return m;
        }
        return 512;
    }();
    return q4_opt_enabled() ? thresh : 0;
#endif
}

inline std::atomic<uint64_t>& qwen4_split_head_peer_vram_slot(int dev) {
    static std::atomic<uint64_t> slots[16]{};
    return slots[(dev >= 0 && dev < 16) ? dev : 0];
}

inline uint64_t qwen4_split_head_peer_vram_bytes(int dev) {
    if (dev < 0 || dev >= 16) return 0;
    return qwen4_split_head_peer_vram_slot(dev).load(std::memory_order_relaxed);
}

inline void qwen4_set_split_head_peer_vram_bytes(int dev, uint64_t bytes) {
    if (dev >= 0 && dev < 16) qwen4_split_head_peer_vram_slot(dev).store(bytes, std::memory_order_relaxed);
}

inline std::atomic<int64_t>& qwen4_shared_kv_vram_saved_slot(int dev) {
    static std::atomic<int64_t> slots[16]{};
    return slots[(dev >= 0 && dev < 16) ? dev : 0];
}

inline int64_t qwen4_shared_kv_vram_saved_bytes(int dev) {
    if (dev < 0 || dev >= 16) return 0;
    return qwen4_shared_kv_vram_saved_slot(dev).load(std::memory_order_relaxed);
}

inline void qwen4_set_shared_kv_vram_saved_bytes(int dev, int64_t bytes) {
    if (dev >= 0 && dev < 16) qwen4_shared_kv_vram_saved_slot(dev).store(bytes, std::memory_order_relaxed);
}

/// Opt-in (STRATA_QWEN4_PF_NOBLOCK_SYNC=1, default 0): non-blocking 3-slot q8_host/bf16_host
/// ring with ev_h2d_consumed cudaEventQuery guards, double-buffered Sn<128 host scratch, and
/// drainless concurrent BGENB/BADMIT entry with 2-phase lock-free READY_PENDING_GPU + 4-GPU event polling.
inline bool qwen4_pf_noblock_sync_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PF_NOBLOCK_SYNC");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_ADAPTIVE_BYIELD=1, default 0): adaptive BYIELD micro-chunking
/// (n >= 2048, C_eff % 256 == 0, <256 tail-merge, lm_run stop_at_chunk 4-stage drain, stream priorities,
/// and uncapped decode interleaving decoupled from request-level yield cap).
inline bool qwen4_adaptive_byield_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_ADAPTIVE_BYIELD");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE=N, default 0): active-decode PP4 micro-chunk token size
/// when STRATA_QWEN4_ADAPTIVE_BYIELD=1 and active_decode >= 4 (recommended 1024; clamped >= 512, % 256 == 0).
inline int64_t qwen4_pf_micro_chunk_active_size() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return 0;
#else
    if (!q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE");
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 512) return 0;
    const int64_t aligned = (static_cast<int64_t>(parsed) / 256) * 256;
    return aligned >= 512 ? aligned : 0;
#endif
}

/// Opt-in (STRATA_QWEN4_PP4_GROUP_BALANCE=1, default 0): deficit-weighted stage-0 PGroup dispatch
/// when fewer than 4 decode groups are active, plus a 0.5 ms grace fallback to launch with drafts=0
/// for a single lagging MTP slot when pipeline occupancy < 2 instead of idling stage 0.
inline bool qwen4_pp4_group_balance_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PP4_GROUP_BALANCE");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_BADMIT_CONC_PREFILL=1, default 0): when STRATA_PIPED_CONCURRENT=1, skip
/// pre-BADMIT pipe_drain() for memory-disjoint inactive slots and run sp.run_batch_slots() on an
/// off-host reader thread with Doorbells active while the main thread pumps active decode PGroups.
inline bool qwen4_badmit_conc_prefill_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_BADMIT_CONC_PREFILL");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Cold BADMIT cohort slot cap (STRATA_QWEN4_BADMIT_COLD_CAP, default 2, clamped to [2, 64])
/// honored by generate.cpp when STRATA_QWEN4_BADMIT_CONC_PREFILL=1.
inline int qwen4_badmit_cold_cap_env() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return 2;
#else
    const char* v = std::getenv("STRATA_QWEN4_BADMIT_COLD_CAP");
    char* end = nullptr;
    const long parsed = v != nullptr && v[0] != '\0' ? std::strtol(v, &end, 10) : 2;
    if (v != nullptr && v[0] != '\0' && end == v) return 2;
    return parsed < 2 ? 2 : (parsed > 64 ? 64 : static_cast<int>(parsed));
#endif
}

/// Cold BADMIT max prompt delta (STRATA_QWEN4_BADMIT_COLD_MAX_DELTA, default 8704, clamped to [256, 131072])
/// honored by generate.cpp when STRATA_QWEN4_BADMIT_CONC_PREFILL=1 so 8K payload + chat-template
/// tokens fit cleanly without falling back to serial prefill.
inline int64_t qwen4_badmit_cold_max_delta_env() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return 2048;
#else
    const char* v = std::getenv("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA");
    char* end = nullptr;
    const long long parsed = v != nullptr && v[0] != '\0' ? std::strtoll(v, &end, 10) : 8704;
    if (v != nullptr && v[0] != '\0' && end == v) return 8704;
    return parsed < 256 ? int64_t(256) : (parsed > 131072 ? int64_t(131072) : static_cast<int64_t>(parsed));
#endif
}

inline int qwen4_badmit_effective_max(int batch_admit_max, bool badmit_conc_prefill_on) {
    if (!badmit_conc_prefill_on) return batch_admit_max;
    const int cold_cap = qwen4_badmit_cold_cap_env();
    return cold_cap > batch_admit_max ? cold_cap : batch_admit_max;
}

inline int64_t qwen4_badmit_effective_cold_max_delta(int64_t batch_admit_max_delta, bool badmit_conc_prefill_on) {
    if (!badmit_conc_prefill_on) return batch_admit_max_delta;
    const int64_t cold_max_delta = qwen4_badmit_cold_max_delta_env();
    return cold_max_delta > batch_admit_max_delta ? cold_max_delta : batch_admit_max_delta;
}

/// Opt-in (STRATA_QWEN4_SHORT_CKPT_GATE=1, default 0): skip synchronous prompt-end / turn-boundary
/// GDN checkpoints for short prompts (< max(conversation_cache_min_tokens, 512) tokens), and route
/// >= threshold prompt-end saves through AsyncStageCheckpointCapturer when
/// STRATA_QWEN4_PF_CKPT_ASYNC_D2H=1 (0-ULP, zero cudaDeviceSynchronize on TTFT/ITL).
inline bool qwen4_short_ckpt_gate_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_SHORT_CKPT_GATE");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

inline int64_t qwen4_short_ckpt_min_tokens(int64_t conv_cache_min_tokens) {
    return conv_cache_min_tokens > 512 ? conv_cache_min_tokens : int64_t(512);
}

inline bool qwen4_short_ckpt_should_skip(bool gate_on, int64_t prompt_tokens, int64_t conv_cache_min_tokens) {
    return gate_on && prompt_tokens < qwen4_short_ckpt_min_tokens(conv_cache_min_tokens);
}

/// Overflow-safe BADMIT prompt + max_new context check mirroring GEN/BGEN (o.max_context - 8).
inline bool qwen4_badmit_exceeds_context(int64_t max_context, int64_t n_i, int64_t max_new) {
    return max_context < 8 || n_i < 0 || max_new < 0 ||
           n_i > max_context - 8 || max_new > max_context - 8 - n_i;
}

/// True when BADMIT prompt-end checkpoints should route through AsyncStageCheckpointCapturer.
inline bool qwen4_badmit_async_ckpt_enabled(bool short_ckpt_gate_on, bool pf_ckpt_async_d2h_on) {
    return short_ckpt_gate_on && pf_ckpt_async_d2h_on;
}

/// True when a BADMIT ticket with `prompt_tokens` should use async D2H checkpointing (>= threshold).
inline bool qwen4_badmit_should_async_ckpt(bool short_ckpt_gate_on, bool pf_ckpt_async_d2h_on,
                                           int64_t prompt_tokens, int64_t conv_cache_min_tokens) {
    return qwen4_badmit_async_ckpt_enabled(short_ckpt_gate_on, pf_ckpt_async_d2h_on) &&
           !qwen4_short_ckpt_should_skip(short_ckpt_gate_on, prompt_tokens, conv_cache_min_tokens);
}

/// Bounded per-stage shared capturer pool size for BADMIT async checkpoints (<= 33 MiB/GPU transient, 0 MiB idle).
inline constexpr size_t kQwen4BadmitAsyncCkptPoolSize = 2;
/// Host MemAvailable floor for allocating BADMIT async pinned staging buffers (matches solo stage_ckpt_async).
inline constexpr uint64_t kQwen4BadmitAsyncCkptMinHostAvailBytes = uint64_t(18) << 30;
/// Free-VRAM reserve floor for BADMIT async shadow buffers (respects gemm.cu 600 MiB floor while keeping
/// GPU2/GPU3 above kW8AutoReserve=1400 MiB transiently under K=2 <= 33 MiB and 0 MiB after release()).
inline constexpr size_t kQwen4BadmitAsyncCkptMinFreeVramBytes = size_t(600) << 20;

inline size_t qwen4_badmit_async_ckpt_pool_size(size_t n_slots) {
    return n_slots == 0 ? 0 : (n_slots < kQwen4BadmitAsyncCkptPoolSize ? n_slots : kQwen4BadmitAsyncCkptPoolSize);
}

inline bool qwen4_badmit_async_ckpt_host_budget_ok(uint64_t mem_avail_bytes,
                                                   bool segpool_v2_active,
                                                   bool segpool_allow_admit) {
    return mem_avail_bytes >= kQwen4BadmitAsyncCkptMinHostAvailBytes &&
           (!segpool_v2_active || segpool_allow_admit);
}

/// Token-identity guard for deferred checkpoints: requires non-empty exact prefix match against slot tokens.
inline bool qwen4_deferred_ckpt_ids_match(const int32_t* ckpt_ids, size_t ckpt_n,
                                          const int32_t* slot_ids, size_t slot_n) {
    return ckpt_ids != nullptr && slot_ids != nullptr && ckpt_n > 0 && ckpt_n <= slot_n &&
           std::equal(ckpt_ids, ckpt_ids + ckpt_n, slot_ids);
}

/// Only keep a slot's prior deferred checkpoint on BADMIT when resuming from an existing slot prefix (not cold/NVMe).
inline bool qwen4_badmit_keep_deferred_ckpt(int64_t pfx, bool nvme_restored) {
    return pfx > 0 && !nvme_restored;
}

/// nan_flush must taint and discard deferred checkpoints for both active and READY_PENDING_GPU slots.
inline bool qwen4_nan_flush_slot_running(bool active, bool pending_gpu) {
    return active || pending_gpu;
}

/// Require all expected stage events non-null and recorded before trusting deferred snapshot wait or READY_PENDING_GPU.
inline bool qwen4_prefill_done_events_complete(int n_rec, size_t expected_stages, bool all_nonnull) {
    return all_nonnull && expected_stages > 0 && n_rec == static_cast<int>(expected_stages);
}

inline std::atomic<uint64_t>& qwen4_boot_prewarm_vram_slot(int dev) {
    static std::atomic<uint64_t> slots[16]{};
    return slots[(dev >= 0 && dev < 16) ? dev : 0];
}

inline uint64_t qwen4_boot_prewarm_vram_bytes(int dev) {
    if (dev < 0 || dev >= 16) return 0;
    return qwen4_boot_prewarm_vram_slot(dev).load(std::memory_order_relaxed);
}

inline void qwen4_add_boot_prewarm_vram_bytes(int dev, uint64_t delta) {
    if (dev >= 0 && dev < 16 && delta > 0) {
        qwen4_boot_prewarm_vram_slot(dev).fetch_add(delta, std::memory_order_relaxed);
    }
}

/// Opt-in (STRATA_QWEN4_GEMM_BOOT_INVARIANCE=1, default 0): snapshot post-boot effective free VRAM once
/// before any prompt runs so dense FP8 prefill weight caching (w8_n) is invariant to T>=256 vs T<256 arrival order.
inline bool qwen4_gemm_boot_invariance_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_GEMM_BOOT_INVARIANCE");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
}

inline std::atomic<uint64_t>& qwen4_boot_ready_fb_eff_slot(int dev) {
    static std::atomic<uint64_t> slots[16]{};
    return slots[(dev >= 0 && dev < 16) ? dev : 0];
}

inline uint64_t qwen4_boot_ready_fb_eff_bytes(int dev) {
    if (dev < 0 || dev >= 16) return 0;
    return qwen4_boot_ready_fb_eff_slot(dev).load(std::memory_order_relaxed);
}

inline void qwen4_set_boot_ready_fb_eff_bytes(int dev, uint64_t bytes) {
    if (dev >= 0 && dev < 16) {
        qwen4_boot_ready_fb_eff_slot(dev).store(bytes, std::memory_order_relaxed);
    }
}

/// Opt-in (STRATA_ASYNC_BASE_SAVE=1, default 0): move immutable base-prefix snapshot D2H and
/// pin-checkpoint materialization off the pre-Token-1 TTFT critical path via zero-VRAM refcount
/// pinning (`SharedKvBasePin`), double-buffered 2x4 MiB pinned D2H, pre-capture queue budget
/// check, and singleflight pending-base coordination for concurrent BaseClone followers.
inline bool async_base_save_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_ASYNC_BASE_SAVE");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_SUFFIX_BATCH_APPEND=1, default 0): pass prompt token arrays to SuffixDrafter::append
/// and extra_sources_append in one batch call instead of a per-token scalar loop so epoch-table
/// windowing runs on all CUDA/RTX cards before Token 1.
inline bool suffix_batch_append_enabled() {
    const char* v = std::getenv("STRATA_SUFFIX_BATCH_APPEND");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Opt-in (STRATA_QSA_IDX_FP8=1, default 0): store QSA pooled indexer keys as FP8 E4M3 (1 B/elem, 128 B/block),
/// halving qsa_select DRAM traffic and SharedKvArena array[4] VRAM footprint vs FP16 (256 B/block).
inline bool qsa_idx_fp8_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_IDX_FP8");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
#endif
}

/// Opt-in (STRATA_QSA_TOPK_GVR=1, default 0): temporal exact Guess-Verify-Refine top-K selection
/// for decode QSA (scores previous step's top-512 blocks to bound threshold, fuses 64-bit deterministic
/// threshold-collect into block scoring with SMEM refine and automatic exact fallback; KL = 0.0).
inline bool qsa_topk_gvr_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QSA_TOPK_GVR");
    return q4_opt_enabled() && v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
#endif
}

/// Opt-in (STRATA_QSA_SHARED_PREFIX_DEDUP=1, default 0): deduplicate SharedKvArena immutable shared-prefix
/// idx_pooled DRAM reads across co-scheduled slots in decode QSA, strictly excluding partial CoW split
/// boundary pages (0-ULP exact, KL = 0.0).
inline bool qsa_shared_prefix_dedup_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QSA_SHARED_PREFIX_DEDUP");
    return q4_opt_enabled() && v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
#endif
}

/// Opt-in (STRATA_QWEN4_SPLIT_HEAD_GPU0=1, default 0): when STRATA_QWEN4_SPLIT_HEAD_HOST=1
/// is active on a multi-GPU layer split, place the split output head's peer half on primary
/// GPU0 (primary_dev) instead of the preceding stage GPU (e.g. bottleneck GPU2), reclaiming
/// ~199 MiB on GPU2 with 0-ULP parity (KL = 0.0).
inline bool qwen4_split_head_gpu0_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_SPLIT_HEAD_GPU0");
    return q4_opt_enabled() && v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
#endif
}

inline int qwen4_resolve_split_head_peer_dev(bool is_last_stage, bool split_head_host,
                                             bool split_head_gpu0, int primary_dev,
                                             int prev_stage_dev, int last_stage_dev) noexcept {
    if (!is_last_stage || !split_head_host) return -1;
    if (split_head_gpu0 && primary_dev >= 0 && primary_dev != last_stage_dev) {
        return primary_dev;
    }
    return prev_stage_dev >= 0 ? prev_stage_dev : 0;
}

/// Opt-in (STRATA_ADAPTIVE_BYIELD=1, default 0): depth-adaptive BYIELD chunk scaling by active
/// context depth (<=128K -> 2048, 128K..256K -> 1024, >256K -> 512) during concurrent batch
/// decoding so long prefills never stall active decoding agents, plus idle main_ss SharedKvArena
/// auto-release after batch handoff/yield (KL = 0.0).
inline bool qwen4_depth_adaptive_byield_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_ADAPTIVE_BYIELD");
    return q4_opt_enabled() && v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
#endif
}

/// Context-depth-adaptive BYIELD chunk threshold:
///   depth_tok <= 131072 (128K) -> 2048
///   131072 < depth_tok <= 262144 (256K) -> 1024
///   depth_tok > 262144 (>256K) -> 512
inline int64_t qwen4_depth_adaptive_byield_chunk(int64_t depth_tok) noexcept {
    if (depth_tok <= 131072) return 2048;
    if (depth_tok <= 262144) return 1024;
    return 512;
}

/// Opt-in (STRATA_MAIN_SS_AUTO_RELEASE=1, default 0; also enabled when STRATA_ADAPTIVE_BYIELD=1
/// unless explicitly set to 0): auto-release idle main_ss SharedKvArena pages after batch slot
/// handoff or invalidation once all async main_ss copies and base captures settle (KL = 0.0).
inline bool qwen4_main_ss_auto_release_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    if (!q4_opt_enabled()) return false;
    const char* v = std::getenv("STRATA_MAIN_SS_AUTO_RELEASE");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    return qwen4_depth_adaptive_byield_enabled();
#endif
}

inline bool qwen4_main_ss_can_auto_release(bool enabled, int64_t active_pages,
                                           bool main_ss_in_use, bool in_prompt_read,
                                           bool in_conc_prompt_read, bool main_ss_copy_inflight,
                                           bool async_base_busy, bool handed_to_slot,
                                           bool live_ok) noexcept {
    if (!enabled || active_pages <= 0) return false;
    if (main_ss_in_use || in_prompt_read || in_conc_prompt_read || main_ss_copy_inflight || async_base_busy) {
        return false;
    }
    return handed_to_slot || !live_ok;
}
/// Opt-in (STRATA_GR_DOWN_LOWREG=1, default 0): low-register Q8_0 hyper-connection down kernel
/// that stages R/bo/w_norm in 2-token waves before loading Q8_0 weights so register usage stays
/// <= 128 (2 CTAs/SM on sm_86 and sm_89) with STACK:0 LOCAL:0 and 0-ULP parity vs gr_down_q8_fast_kernel.
inline bool gr_down_lowreg_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_GR_DOWN_LOWREG");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_GDN_AB_SPLIT_T=1, default 0): split independent tokens across grid.y in
/// gdn_ab_multi (up to 4 token tiles -> up to 128 CTAs at h_v=32, T>=4) with 0-ULP parity.
inline bool gdn_ab_split_t_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_GDN_AB_SPLIT_T");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_MMVQ_IL_V2_EXT=1, default 0): extend native_mmvq_il_v2 to n_in <= 4096
/// (multiples of 256) and Q4_K (type 12) with STACK:0 LOCAL:0 on sm_86 and sm_89.
inline bool mmvq_il_v2_ext_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_MMVQ_IL_V2_EXT");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_PLE_HUGEPAGE_RAM=1, default 0): back `--ple-io ram` (`PleIo::Mmap` + `io.lock`)
/// with an anonymous hugepage mapping (1 GiB MAP_HUGETLB when available, else 2 MiB-aligned
/// anonymous RAM + madvise(MADV_HUGEPAGE)) loaded via chunked pread, replacing 4 KiB ext4 file-mmap
/// to eliminate 4 KiB dTLB thrash on multi-GiB PLE tables.
inline bool ple_hugepage_ram_enabled() {
    const char* v = std::getenv("STRATA_PLE_HUGEPAGE_RAM");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Opt-in (STRATA_PLE_GATHER_POOL=1, default 0): reuse a persistent worker thread pool for
/// multi-threaded PLE gathers (`copy_raw_rows`, `gather_raw_iq4nl`, `gather_batch`) instead of
/// spawning/joining OS threads per prefill chunk, with lookahead software prefetch (i + 16).
inline bool ple_gather_pool_enabled() {
    const char* v = std::getenv("STRATA_PLE_GATHER_POOL");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Opt-in (STRATA_PF_GR_FUSED_UPMIX=1, default 0): wire CUDA gr_down_silu and L2-strip-mined
/// FP32 gr_write_norm_rs_fused_upmix across intra-GPU prefill sub-layer transitions (KL = 0.0).
inline bool pf_gr_fused_upmix_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_PF_GR_FUSED_UPMIX");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_TAIL_FUSE=1, default 0): keep final <2048-token remainder after a
/// turn checkpoint boundary inside the same PP4 sp.run() pipeline pass while capturing the
/// anchor asynchronously in-stream (zero PP4 drain, KL = 0.0).
inline bool qwen4_pf_tail_fuse_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PF_TAIL_FUSE");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_ACTIVE_1K_KV_MIN=N|auto, default 0): depth-gate the active-decode
/// 1024-token prefill micro-chunk downshift so kv < threshold keeps 2048-token chunks while
/// 1-tile MoE preemption protects ITL. "auto" resolves to 65536 on sm_89/4-stage and 32768 on sm_86/2-stage.
inline int64_t qwen4_pf_active_1k_kv_min(int stage_count = 0, int cc_major = 0, int cc_minor = 0) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    (void) stage_count; (void) cc_major; (void) cc_minor;
    return 0;
#else
    if (!q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_QWEN4_PF_ACTIVE_1K_KV_MIN");
    if (!v || !*v) return 0;
    if ((v[0] == 'a' || v[0] == 'A') && (v[1] == 'u' || v[1] == 'U') &&
        (v[2] == 't' || v[2] == 'T') && (v[3] == 'o' || v[3] == 'O') && v[4] == '\0') {
        if (cc_major == 8 && cc_minor == 6) return int64_t(32768);
        if (stage_count > 0 && stage_count <= 2) return int64_t(32768);
        return int64_t(65536);
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed <= 0) return 0;
    return static_cast<int64_t>(parsed);
#endif
}

/// Opt-in (STRATA_ZERO_COPY_CKPT=1, default 0): immutable shared_ptr<const ConvCheckpointPayload>
/// with custom pool-recycling deleter so slot/BYIELD/gave_back/ConversationCache checkpoint sharing
/// bumps an atomic refcount instead of memcpy'ing 62.8 MiB GDN blobs.
inline bool zero_copy_ckpt_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_ZERO_COPY_CKPT");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_ZERO_COPY_BYIELD=1, default 0): zero-copy SharedKvPool page-table transfer and
/// immutable checkpoint handle transfer on BYIELD with partial tail-page COW isolation and stream event fence.
inline bool zero_copy_byield_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_ZERO_COPY_BYIELD");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_PARK_SLOT_ASYNC=1, default 0): stage slot GDN + delta QSA [base_dedup_len..n_tok) +
/// compact MTP into a pre-allocated pinned staging ring on stage copy streams, run host assembly and
/// eviction asynchronously on park_worker, and expose an inflight_parks_ read-through map.
inline bool park_slot_async_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_PARK_SLOT_ASYNC");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_MERKLE_CURSOR=1, default 0): 33 us AVX2 exact MerkleCursor prefix/fork detection
/// (zero CRC32 collision risk), prompt-tail 2K-floor Tier-0 anchor capture, and safe BADMIT turn_k
/// GDN/QSA/MTP checkpoint rewind.
inline bool merkle_cursor_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_MERKLE_CURSOR");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_MTP_QUAD_OPT=1, default 0): MTP quad-chain & batch optimizations:
///   (1) honor STRATA_MTP_2TIER_VOCAB (active_dvocab(tier)) inside record_rest_quad with lossless Tier-0 -> Tier-1 fallback;
///   (2) fused multi-slot coupled_draft_stage_quad + spec_draft_sample_quad / coupled_draft_sample_quad;
///   (3) deduplicate mixed_->hit_xq_ Q8_1 quantization across shared & routed experts (zero cross-stream race);
///   (4) batch fc_hidden across all T*HC rows in record_front_pair8 and record_front_quad_step.
inline bool qwen4_mtp_quad_opt_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_QUAD_OPT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return q4_opt_enabled() && on;
#endif
}

/// Opt-in (STRATA_QWEN4_SPLIT_HEAD_DIST_TOPK=1, default 0): when split-head verify is active on
/// sampled decoding, run per-block Top-K (k <= 64) reduction locally on each split-head GPU,
/// transfer only partial int2 candidates (31x+ less PCIe than full FP32 materialize_logits), skip
/// wasted in-graph greedy argmax, and merge all <= 64 blocks on dev0 at 0-ULP parity. Cleanly falls
/// back to full materialize_logits whenever top_k > 64, logit_bias/grammar, logprobs, or non-split
/// sampler paths require full logits.
inline bool qwen4_split_head_dist_topk_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_SPLIT_HEAD_DIST_TOPK");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_SPLIT_HEAD_ZERO_DRAM=1, default 0): fuse per-block Top-64 reduction directly
/// into the BM=64 Q6_K/Q5_K split LM head epilogue (y = nullptr, zero FP32 logits DRAM R+W,
/// 0-ULP bit-exact vs BM64 FP32 logits + sample_dist_split_part_slots) on dedicated
/// penalty-free / bias-free / top_k <= 64 / no-logprobs CUDA graphs.
inline bool qwen4_split_head_zero_dram_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_SPLIT_HEAD_ZERO_DRAM");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_SHARED_KV_PREFIX_EPOCH=1, default 0): split SharedKvBinding::prefix_epoch
/// (bumped only when shared prefix blocks are created, mutated, CoW-split, cloned, truncated, or
/// evicted) from tail-only pt_epoch appends so prefix_len_cache stays warm across decode tail
/// tokens and avoids O(131K * g_n) CPU scans while holding SharedKvArena::mu.
inline bool shared_kv_prefix_epoch_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("STRATA_SHARED_KV_PREFIX_EPOCH");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_PLE_VRAM_CACHE_MIB=N, default 0): Stage-0 O(1) bijective 4-way quotient-tag
/// hot VRAM PLE cache pool budget in MiB (e.g. 2048, 4096, 8192 for BF16; 2304, 4608 for Q8_0).
/// 0 keeps the exact baseline host PLE gather path.
inline uint64_t ple_vram_cache_mib() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return 0;
#else
    if (!q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_PLE_VRAM_CACHE_MIB");
    if (!v || !*v) return 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed <= 0) return 0;
    return static_cast<uint64_t>(parsed);
#endif
}

/// Opt-in (STRATA_PARTIAL_P2P=1, default 0): enable per-pair direct GPU-to-GPU P2P only on
/// peer-capable stage hops (e.g. direct CPU-root PCIe hops), cleanly skipping non-peer hops
/// (e.g. chipset-routed GPU0) with pinned host-bounce fallback instead of all-or-nothing refusal.
inline bool partial_p2p_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_PARTIAL_P2P");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_HANDOFF_Q8_P2P=1, default 0): use per-pair direct cudaMemcpyPeerAsync
/// on peer-capable hops for Path D Block-32 Q8_0 prefill handoffs (also enabled when
/// STRATA_PARTIAL_P2P=1); non-peer hops automatically keep host-bounced async Q8_0 transfers.
inline bool qwen4_handoff_q8_p2p_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    if (partial_p2p_enabled()) return true;
    const char* v = std::getenv("STRATA_QWEN4_HANDOFF_Q8_P2P");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_PIPED_MTP_WIDE=1, default 0): lift the per-group piped MTP verify window clamp
/// from kVerifyNarrowT (8) up to kVerifyMaxT (16 on -DSTRATA_WINDOW_MAX_T=16 builds) so high-
/// concurrency batch groups (e.g. 20/24 slots across 4 groups, or 12 slots across 2 groups) run
/// with --batch-mtp without clamping.
inline bool piped_mtp_wide_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_PIPED_MTP_WIDE");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_W8I8_KGRP=1|2, default 0): enable per-K_GRP fine-grained INT8
/// IMMA.16832 (660.6/284.7 TOPS) for un-normalized K>=N output projections (ssm_out, attn_output),
/// while leaving STRATA_QWEN4_W8_SAFE N>K protection intact when off:
///   =1     -> K_GRP=32 (native Q8_0 32-element granularity)
///   =2|128 -> K_GRP=128 (exact 1 GDN head S=128 / half QSA head, 4x fewer rescales than K_GRP=32)
inline int qwen4_pf_w8i8_kgrp_size() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return 0;
#else
    if (!q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_QWEN4_PF_W8I8_KGRP");
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 32;
    if ((v[0] == '2' && v[1] == '\0') ||
        (v[0] == '1' && v[1] == '2' && v[2] == '8' && v[3] == '\0')) return 128;
    return 0;
#endif
}

inline bool qwen4_pf_w8i8_kgrp_enabled() {
    return qwen4_pf_w8i8_kgrp_size() > 0;
}

/// Opt-in (STRATA_QWEN4_PF_GDN_BF16OUT=1, default 0): emit BF16 qkv/z from INT8 TC GDN input
/// projections (and online LoRA B add when active) and FP16 recurrence output y into gdn_out_norm,
/// halving GDN DRAM traffic while keeping all 3 recurrent state-path products (K.S, T.Y, S+) in FP32.
inline bool qwen4_pf_gdn_bf16out_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PF_GDN_BF16OUT");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_HC_IMMA=1, default 0): route Qwen4 hyper-connection down+SiLU and
/// up+mix projections directly through Q8_0 (AoS or warp-coalesced uint4 SOA128, 0 extra VRAM) /
/// BF16 -> INT8 IMMA.16832, unblock STRATA_PF_GR_FUSED_UPMIX alongside STRATA_PF_HCDOWN_CUDA=1,
/// and extend L2-strip-mined HC fusion to both FP32 R and STRATA_PF_R16=1 scaled-FP16 R16.
inline bool qwen4_pf_hc_imma_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PF_HC_IMMA");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_SHEXP_IMMA=1, default 0): unpack native Q8_0 shared-expert projections
/// directly at native K_GRP=32 granularity (0 weight re-quantization loss, MIN_MIB=1 override for
/// RMSNorm'd 512x2048 gate/up and W8_SAFE=0 2048x512 down) onto INT8 IMMA.16832 with fused gate+up
/// (1024x2048) and fused FP32 scale accumulation.
inline bool qwen4_pf_shexp_imma_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PF_SHEXP_IMMA");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PLE_BATCH_GATHER=1, default 0): collapse Stage-0 per-token PLE meta
/// postops + history advance + snapshot loops (8 nodes/token: 96 nodes at T=12, 128 at T=16)
/// into a single CUDA-graph-capturable kernel covering all T=1..16 tokens at 0-ULP parity,
/// compatible with both the 4 GiB hot VRAM BF16/Q8_0 PLE cache and host-UVA/mapped fallback.
inline bool qwen4_ple_batch_gather_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PLE_BATCH_GATHER");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_GROUP_DISTRIBUTED_MTP=1, default 0): group-coherent 2-pool distributed MTP
/// across {last_dev (even groups), first_dev (odd groups)} under --batch-mtp-mode shared when
/// n_devices >= 2 and peer post-load VRAM headroom >= 1,200 MiB (graceful fallback to last_dev-only
/// otherwise), paired with single-copy per-group group_mtp_R[gi] staging (async X570 pinned
/// host-bounce for cross-device groups) and packed WideLaunchBundle H2D + single leader event
/// (0-ULP exact, KL = 0.0).
inline bool qwen4_group_distributed_mtp_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_GROUP_DISTRIBUTED_MTP");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_SHARED_KV_BATCH_PREP=1, default 0): batch per-window SharedKvPool page-table
/// prepare_write under one arena lock, zero fresh pages and scatter page-table updates via a single
/// fused CUDA kernel (`shared_kv_zero_pages_kernel`), skip redundant empty `upload_ingraph_zero_desc`,
/// and fast-guard `PleVramCache::maybe_install_promoted` before `cudaStreamIsCapturing` (0-ULP exact).
inline bool shared_kv_batch_prep_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_SHARED_KV_BATCH_PREP");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_HC_VEC128=1, default 0): decouple 128-bit vectorized HC write+norm+inject
/// (gr_write_norm_rs_tok_vec128_kernel) from STRATA_PF_GR_FUSED_UPMIX=1 so both half==0 and half==1
/// use uint4 Dm16/xn16/w_inj transfers and L2 next-stream prefetch even under --prefill-slim-workspace.
inline bool qwen4_pf_hc_vec128_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PF_HC_VEC128");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}

/// Opt-in (STRATA_QWEN4_PF_HC_FP8=1|2, default 0): pre-quantize Qwen4 hyper-connection down (K_GRP=64 INT8)
/// and up (per-row K=256 INT8) weights once per GPU (with >= 768 MiB free VRAM headroom guard and <= 96 MiB
/// cap), fuse inline K_GRP=64 xn quantization into gr_write_norm_rs (zero-VRAM aliased onto m.xn16, both
/// FP32 R vec128 and R16), and execute full-rate IMMA.16832 (660.6 TOPS sm_89 / 284.7 TOPS sm_86) fused
/// down+SiLU and up+mix kernels without per-half hc_bf16_view dequantization.
/// =1 activates for T >= 256; =2 forces all T >= 1 for odd-tail parity.
inline int qwen4_pf_hc_fp8_mode() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return 0;
#else
    if (!q4_opt_enabled()) return 0;
    const char* v = std::getenv("STRATA_QWEN4_PF_HC_FP8");
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return 0;
#endif
}

inline bool qwen4_pf_hc_fp8_enabled(int64_t T = 256) {
    const int mode = qwen4_pf_hc_fp8_mode();
    return mode == 2 || (mode == 1 && T >= 256);
}

/// Opt-in (STRATA_QWEN4_PLE_POSTOPS_FAST=1, default 0): upgrade Stage-0 batched PLE postops to a
/// parallel H x n_runs (24-CTA at BG=4) coalesced-history register-resident kernel (0-ULP exact)
/// and enable BF16 Tensor Core `bf16_gemm_tc_kernel<1>` at n_tok >= 4 (unlocks c=16 T=8 TC path).
inline bool qwen4_ple_postops_fast_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL)
    return false;
#else
    const char* v = std::getenv("STRATA_QWEN4_PLE_POSTOPS_FAST");
    return q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
}
#endif

}  // namespace strata::core
