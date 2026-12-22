// include/strata/agx/env_prefill.hpp - Centralized Lane A (Prefill / GDN / MoE / FP8) opt-in flags.
//
// Header-only so both `strata_pf_own` (MoE prefill sidecars + standalone IQ tests) and
// `strata_prefill` (GEMM / GDN / HC / staged prefill sidecars) read the exact same cached
// configuration without introducing a link dependency on `strata_engine`.
//
// Every performance flag defaults to 0 / false (strict opt-in). All lossy paths (T < 256)
// are clamped so short prompts and decode-parity suites stay 0-ULP / KL = 0.0.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::agx::prefill {

struct PrefillFlags {
    // ---- MoE Prefill FP8 E4M3_ASYNC + DM16 (sm_89+ strictly gated, C-02) ----
    bool e4m3_async_dm16 = false;          // STRATA_E4M3_ASYNC_DM16 (umbrella)
    bool moe_async_pipe = false;           // STRATA_QWEN4_PF_MOE_ASYNC_PIPE | STRATA_QWEN4_PF_F16A_FAST=2 (sm_89+ T>=256)
    bool pf_dm16 = false;                  // STRATA_PF_DM16
    bool moe_kscalar_fp8 = false;          // STRATA_QWEN4_PF_MOE_KSCALAR_FP8
    bool moe_iq1m_fused = false;           // STRATA_QWEN4_PF_MOE_IQ1M_FUSED
    bool moe_preempt_nonpersistent = false; // STRATA_PF_MOE_PREEMPT_NONPERSISTENT

    // ---- MoE Prefill Unified sm_80+ INT8 TC (B-12: IQ3_I8TC-v4 + KSCALAR_I8TC TR128-blk32) ----
    bool moe_iq3_i8tc = false;             // STRATA_QWEN4_PF_MOE_IQ3_I8TC
    bool moe_kscalar_i8tc = false;         // STRATA_QWEN4_PF_MOE_KSCALAR_I8TC
    bool moe_kscalar_tr128 = false;        // STRATA_QWEN4_PF_MOE_KSCALAR_TR128
    int64_t moe_kscalar_min_t = 256;       // STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T (default 256)

    // ---- GDN NP<3 skip + GDN_TC_NP=2 + K_GRP=128 + GDN_BF16OUT (B-07, T>=256 clamped) ----
    bool gdn_fuse = false;                 // STRATA_QWEN4_PF_GDN_FUSE
    bool gdn_bf16out = false;              // STRATA_GDN_BF16OUT | STRATA_QWEN4_PF_GDN_BF16OUT
    bool gdn_tc_vec128 = false;            // STRATA_GDN_TC_VEC128
    int gdn_tc_np = 3;                     // STRATA_GDN_TC_NP (1|2|3, clamped to 3 when T < 256)
    bool gdn_tc_fuse = true;               // STRATA_GDN_TC_FUSE (default 1 when GDN_FUSE active)
    bool gdn_tc_any_sms = false;           // STRATA_GDN_TC_ANY_SMS
    int gdn_tc_sm_split = 0;               // STRATA_QWEN4_GDN_TC_SM_SPLIT (0=auto, 1/2/4/8)

    // ---- Dense GEMM: FUSED_SCALE_EPILOGUE + SHEXP_IMMA + W8I8_KGRP + Ada FP8 Cache (B-11/C-04/C-06) ----
    bool gemm_fused_scale_epilogue = false; // STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE
    bool shexp_imma = false;                // STRATA_SHEXP_IMMA | STRATA_QWEN4_PF_SHEXP_IMMA
    int w8i8_mode = 0;                      // STRATA_QWEN4_PF_W8I8 (0=off, 1=N>K, 2=all)
    int w8i8_t256 = 0;                      // STRATA_QWEN4_PF_W8I8_T256 (0=off, 1/2=T>=256 INT8 TC)
    bool w8i8_g3 = false;                   // STRATA_QWEN4_PF_W8I8_G3
    int w8i8_kgrp = 0;                      // STRATA_GDN_KGRP128 | STRATA_QWEN4_PF_W8I8_KGRP (0=off, 1=32/256, 2/128=128)

    // ---- Ada FP8 Dense Cache (sm_89+ strictly guarded; sm_86 refused via C-06) ----
    bool pf_w8_cache = false;               // STRATA_PF_W8_CACHE
    int64_t pf_w8_cache_mib = 0;            // STRATA_PF_W8_CACHE_MIB (0=auto)
    int64_t pf_w8_min_weight_mib = 0;       // STRATA_PF_W8_MIN_WEIGHT_MIB
    bool pf_w8_per_row = false;             // STRATA_PF_W8_PER_ROW
    bool pf_w8_size_priority = false;       // STRATA_PF_W8_SIZE_PRIORITY
    bool pf_w8_freeze_on_serve = false;     // STRATA_PF_W8_FREEZE_ON_SERVE
    int w8_safe_mode = 0;                   // STRATA_QWEN4_W8_SAFE (0|1|2|3)
    int64_t w8_reserve_mib = 0;             // STRATA_QWEN4_W8_RESERVE_MIB
    int64_t pf_fp8_min_t = 256;             // STRATA_PF_FP8_MIN_T (default 256)
    bool pf_fp8_per_token = false;          // STRATA_PF_FP8_PER_TOKEN
    bool pf_fp8_fused_amax = false;         // STRATA_PF_FP8_FUSED_AMAX
    bool pf_fp8_pad_small_t = false;        // STRATA_PF_FP8_PAD_SMALL_T
    bool pf_fp8_pad_align16 = false;        // STRATA_PF_FP8_PAD_ALIGN16
    bool pf_fp8_small_t_reuse = false;      // STRATA_PF_FP8_SMALL_T_REUSE
    bool fp8_fast_accum = false;            // STRATA_QWEN4_FP8_FAST_ACCUM
    bool pf_pool_barriers = false;          // STRATA_QWEN4_PF_POOL_BARRIERS

    // ---- Hyper-Connection vec128 write & Exact FP64 Prefill Router (B-11 / B-05b) ----
    bool hc_vec128_write = false;           // STRATA_HC_VEC128_WRITE | STRATA_QWEN4_PF_COMBINE_GR_FUSE
    bool pf_router_fp64 = false;            // STRATA_PF_ROUTER_FP64 (exact FP64 warp softmax/renorm)

    // ---- Staged Prefill Async PP4 (B-17) ----
    bool pf_async_pp4 = false;              // STRATA_QWEN4_PF_ASYNC_PP4
    bool pf_pipeline_overlap = false;       // STRATA_QWEN4_PF_PIPELINE_OVERLAP
    int pf_async_ring_wins = 0;             // STRATA_QWEN4_PF_ASYNC_RING_WINS (0=off, 2..4=ring)
    int64_t pf_micro_chunk = 0;             // STRATA_QWEN4_PF_MICRO_CHUNK (0=off)
    int64_t pf_micro_chunk_active = 0;      // STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE (0=off)
    bool adaptive_byield = false;           // STRATA_QWEN4_ADAPTIVE_BYIELD
    bool partial_p2p = false;               // STRATA_PARTIAL_P2P
    bool handoff_q8 = false;                // STRATA_QWEN4_HANDOFF_Q8
    bool handoff_bf16 = false;              // STRATA_HANDOFF_BF16
    bool dynamic_prefill = false;           // STRATA_DYNAMIC_PREFILL

    // ---- Layer-major batched dense projections & stage-R VRAM (BADMIT R29) ----
    bool lm_batch_dense_projs = false;      // STRATA_LM_BATCH_DENSE_PROJS
    bool lm_stage_r_vram = false;           // STRATA_LM_STAGE_R_VRAM
};

namespace detail {

inline bool env_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

inline bool env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

inline int env_int(const char* name, int def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::atoi(v);
}

inline int64_t env_i64(const char* name, int64_t def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return static_cast<int64_t>(std::atoll(v));
}

inline PrefillFlags read_prefill_flags() noexcept {
    PrefillFlags f;
    // MoE FP8 / DM16
    f.e4m3_async_dm16 = env_on("STRATA_E4M3_ASYNC_DM16");
    f.moe_async_pipe = f.e4m3_async_dm16 || env_on("STRATA_QWEN4_PF_MOE_ASYNC_PIPE") ||
                       (env_int("STRATA_QWEN4_PF_F16A_FAST", 0) == 2);
    f.pf_dm16 = f.e4m3_async_dm16 || env_on("STRATA_PF_DM16");
    f.moe_kscalar_fp8 = env_on("STRATA_QWEN4_PF_MOE_KSCALAR_FP8");
    f.moe_iq1m_fused = env_on("STRATA_QWEN4_PF_MOE_IQ1M_FUSED");
    f.moe_preempt_nonpersistent = env_on("STRATA_PF_MOE_PREEMPT_NONPERSISTENT");

    // MoE Unified sm_80+ INT8 TC
    f.moe_iq3_i8tc = env_on("STRATA_QWEN4_PF_MOE_IQ3_I8TC");
    f.moe_kscalar_i8tc = env_on("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC");
    f.moe_kscalar_tr128 = env_on("STRATA_QWEN4_PF_MOE_KSCALAR_TR128");
    const int64_t ks_min_t = env_i64("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T", 256);
    f.moe_kscalar_min_t = ks_min_t > 0 ? ks_min_t : 256;

    // GDN
    f.gdn_bf16out = env_on("STRATA_GDN_BF16OUT") || env_on("STRATA_QWEN4_PF_GDN_BF16OUT");
    f.gdn_tc_vec128 = env_on("STRATA_GDN_TC_VEC128");
    const int np_raw = env_int("STRATA_GDN_TC_NP", 3);
    f.gdn_tc_np = (np_raw == 1 || np_raw == 2) ? np_raw : 3;
    f.gdn_tc_fuse = env_default_on("STRATA_GDN_TC_FUSE");
    f.gdn_tc_any_sms = env_on("STRATA_GDN_TC_ANY_SMS");
    f.gdn_tc_sm_split = env_int("STRATA_QWEN4_GDN_TC_SM_SPLIT", 0);
    f.gdn_fuse = env_on("STRATA_QWEN4_PF_GDN_FUSE") || f.gdn_bf16out || f.gdn_tc_vec128 || (f.gdn_tc_np < 3);

    // Dense GEMM
    f.gemm_fused_scale_epilogue = env_on("STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE");
    f.shexp_imma = env_on("STRATA_SHEXP_IMMA") || env_on("STRATA_QWEN4_PF_SHEXP_IMMA");
    f.w8i8_mode = std::max(0, env_int("STRATA_QWEN4_PF_W8I8", 0));
    f.w8i8_t256 = std::max(0, env_int("STRATA_QWEN4_PF_W8I8_T256", 0));
    f.w8i8_g3 = env_on("STRATA_QWEN4_PF_W8I8_G3");
    int kgrp = env_int("STRATA_QWEN4_PF_W8I8_KGRP", 0);
    if (kgrp == 0 && env_on("STRATA_GDN_KGRP128")) kgrp = 2;
    f.w8i8_kgrp = (kgrp == 128) ? 2 : std::max(0, kgrp);

    // Ada FP8 Dense Cache
    f.pf_w8_cache = env_on("STRATA_PF_W8_CACHE");
    f.pf_w8_cache_mib = std::max<int64_t>(0, env_i64("STRATA_PF_W8_CACHE_MIB", 0));
    f.pf_w8_min_weight_mib = std::max<int64_t>(0, env_i64("STRATA_PF_W8_MIN_WEIGHT_MIB", 0));
    f.pf_w8_per_row = env_on("STRATA_PF_W8_PER_ROW");
    f.pf_w8_size_priority = env_on("STRATA_PF_W8_SIZE_PRIORITY");
    f.pf_w8_freeze_on_serve = env_on("STRATA_PF_W8_FREEZE_ON_SERVE");
    const int w8s = env_int("STRATA_QWEN4_W8_SAFE", 0);
    f.w8_safe_mode = (w8s >= 1 && w8s <= 3) ? w8s : 0;
    f.w8_reserve_mib = std::max<int64_t>(0, env_i64("STRATA_QWEN4_W8_RESERVE_MIB", 0));
    const int64_t fp8_mt = env_i64("STRATA_PF_FP8_MIN_T", 256);
    f.pf_fp8_min_t = fp8_mt > 0 ? fp8_mt : 256;
    f.pf_fp8_per_token = env_on("STRATA_PF_FP8_PER_TOKEN");
    f.pf_fp8_fused_amax = env_on("STRATA_PF_FP8_FUSED_AMAX");
    f.pf_fp8_pad_small_t = env_on("STRATA_PF_FP8_PAD_SMALL_T");
    f.pf_fp8_pad_align16 = env_on("STRATA_PF_FP8_PAD_ALIGN16");
    f.pf_fp8_small_t_reuse = env_on("STRATA_PF_FP8_SMALL_T_REUSE");
    f.fp8_fast_accum = env_on("STRATA_QWEN4_FP8_FAST_ACCUM");
    f.pf_pool_barriers = env_on("STRATA_QWEN4_PF_POOL_BARRIERS");

    // HC vec128 + FP64 Router
    f.hc_vec128_write = env_on("STRATA_HC_VEC128_WRITE") || env_on("STRATA_QWEN4_PF_COMBINE_GR_FUSE");
    f.pf_router_fp64 = env_on("STRATA_PF_ROUTER_FP64");

    // Staged Prefill Async PP4
    f.pf_async_pp4 = env_on("STRATA_QWEN4_PF_ASYNC_PP4");
    f.pf_pipeline_overlap = env_on("STRATA_QWEN4_PF_PIPELINE_OVERLAP");
    const int rw = env_int("STRATA_QWEN4_PF_ASYNC_RING_WINS", 0);
    f.pf_async_ring_wins = (rw >= 2 && rw <= 4) ? rw : 0;
    const int64_t mc = env_i64("STRATA_QWEN4_PF_MICRO_CHUNK", 0);
    f.pf_micro_chunk = mc > 0 ? mc : 0;
    const int64_t mca = env_i64("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", 0);
    f.pf_micro_chunk_active = mca > 0 ? mca : 0;
    f.adaptive_byield = env_on("STRATA_QWEN4_ADAPTIVE_BYIELD");
    f.partial_p2p = env_on("STRATA_PARTIAL_P2P");
    f.handoff_q8 = env_on("STRATA_QWEN4_HANDOFF_Q8");
    f.handoff_bf16 = env_on("STRATA_HANDOFF_BF16");
    f.dynamic_prefill = env_on("STRATA_DYNAMIC_PREFILL");
    f.lm_batch_dense_projs = env_on("STRATA_LM_BATCH_DENSE_PROJS");
    f.lm_stage_r_vram = env_on("STRATA_LM_STAGE_R_VRAM");
    return f;
}

inline PrefillFlags& mutable_prefill_flags() noexcept {
    static PrefillFlags cached = read_prefill_flags();
    return cached;
}

}  // namespace detail

/// Process-wide cached snapshot of Lane A prefill opt-in flags (all default 0).
inline const PrefillFlags& flags() noexcept { return detail::mutable_prefill_flags(); }

/// Re-reads environment variables (intended for unit tests only).
inline const PrefillFlags& reload_prefill_flags_for_test() noexcept {
    detail::mutable_prefill_flags() = detail::read_prefill_flags();
    return detail::mutable_prefill_flags();
}

// ---- Mandatory T >= 256 precision clamps & sm_89 / sm_86 hardware guards ----

/// GDN_BF16OUT is strictly clamped to T >= 256 so T < 256 stays 0-ULP / KL = 0.0.
inline bool gdn_bf16out_effective(int64_t T) noexcept {
    return T >= 256 && flags().gdn_bf16out;
}

/// GDN_TC_NP < 3 (NP=2 / NP=1) is strictly clamped to T >= 256 so T < 256 stays bit-exact NP=3.
inline int gdn_tc_np_effective(int64_t T) noexcept {
    return (T >= 256) ? flags().gdn_tc_np : 3;
}

/// W8I8_KGRP (1 = K_GRP 32/256, 2 = K_GRP 128 single-head INT8 TC) strictly clamped to T >= 256.
inline int w8i8_kgrp_effective(int64_t T) noexcept {
    return (T >= 256) ? flags().w8i8_kgrp : 0;
}

/// Ada FP8 dense cache (C-04 / C-06): strictly sm_89+ (refused on sm_86 / Ampere).
inline bool fp8_dense_allowed_on_cc(int cc) noexcept {
    return cc >= 89;
}

/// Ada FP8 E4M3_ASYNC MoE prefill + DM16 (C-02): strictly sm_89+ (refused on sm_86 / Ampere).
inline bool e4m3_moe_allowed_on_cc(int cc) noexcept {
    return cc >= 89;
}

/// Unified sm_80+ INT8 TC MoE prefill (IQ3_I8TC-v4, KSCALAR_I8TC TR128-blk32, B-12): sm_80+.
inline bool i8tc_moe_allowed_on_cc(int cc) noexcept {
    return cc >= 80;
}

/// Effective T threshold for K-scalar / FP8 dense paths (always >= 256 unless explicitly overridden in test).
inline int64_t fp8_dense_min_t_effective() noexcept {
    return std::max<int64_t>(256, flags().pf_fp8_min_t);
}

// ---- Per-thread activation-write epoch tracker (B-05a 11-site X-cache invalidation invariant) ----
// Bumped whenever kernels.cu overwrites an activation buffer (to_f16 PLE e16, gr_norm_rs,
// gr_write_norm_rs*, gr_upmix, gr_mix_r) so Gemm::native() never reuses stale quantized X
// across PLE sub-batches or HC halves in either run_impl() or lm_run().
struct ActEpochSlot {
    const void* stream = nullptr;
    uint64_t epoch = 1;
};

inline uint64_t& act_epoch_ref(const void* stream) noexcept {
    thread_local ActEpochSlot slots[8]{};
    thread_local uint64_t global_fallback = 1;
    if (stream == nullptr) return global_fallback;
    for (auto& s : slots) {
        if (s.stream == stream) return s.epoch;
    }
    for (auto& s : slots) {
        if (s.stream == nullptr) {
            s.stream = stream;
            s.epoch = 1;
            return s.epoch;
        }
    }
    return global_fallback;
}

inline uint64_t bump_act_write_epoch(const void* stream) noexcept {
    return ++act_epoch_ref(stream);
}

inline uint64_t current_act_write_epoch(const void* stream) noexcept {
    return act_epoch_ref(stream);
}

}  // namespace strata::agx::prefill
