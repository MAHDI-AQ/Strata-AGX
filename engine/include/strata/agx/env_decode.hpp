// include/strata/agx/env_decode.hpp - Centralized Strata-AGX Lane B (decode/verify/QSA/sampler/LoRA/PLE) flags.
//
// Every flag is strictly opt-in (default = 0 / false) and compiles to constant false/0 when
// STRATA_AGX_EXT is undefined (guaranteeing 0-byte / 0-symbol diff on flash_next builds).
// Upstream-merged duplicates & lossy paths (HC_BF16TC v3, dense_q6k_cpasync, HANDOFF_FP8,
// LM_HEAD_FP8, QSA_TAU_PRUNE, GDN_STATE_BF16) are intentionally excluded.
// Note: STRATA_GRAPH_KEY_COLLAPSE / STRATA_GRAPH_S_TIERS are NOT upstream-merged in v0.2.37;
// kept here for the batch_meta_collapsed_ sidecar restoration.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION)
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#include <cuda_runtime.h>
#define STRATA_AGX_DECODE_HAS_CUDA 1
#else
#define STRATA_AGX_DECODE_HAS_CUDA 0
#endif
#else
#define STRATA_AGX_DECODE_HAS_CUDA 0
#endif

namespace strata::agx::decode_env {

inline bool parse_flag_01(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline int parse_flag_int(const char* name, int dflt = 0) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::atoi(v);
}

inline uint64_t parse_flag_u64(const char* name, uint64_t dflt = 0) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    char* endp = nullptr;
    const unsigned long long parsed = std::strtoull(v, &endp, 10);
    if (endp == v) return dflt;
    return static_cast<uint64_t>(parsed);
}

#ifdef STRATA_AGX_EXT

/// Query compute capability major/minor for CUDA device `dev` (cached per device, capture-safe outside capture).
inline bool cuda_device_is_sm89_plus(int dev = -1) noexcept {
#if STRATA_AGX_DECODE_HAS_CUDA
    static std::atomic<int> cached[64]{};
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= 64) return false;
    const int c = cached[dev].load(std::memory_order_acquire);
    if (c != 0) return c > 0;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (major > 8) || (major == 8 && minor >= 9);
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
#else
    (void) dev;
    return false;
#endif
}

// ---- 1. Zero-Tax Static LoRA (A-16) ----
inline bool lora_static_merge_q8() noexcept {
    return parse_flag_01("STRATA_LORA_STATIC_MERGE_Q8") || parse_flag_01("STRATA_LORA_STATIC_MERGE_PROMOTE_Q8");
}
inline bool lora_static_merge_promote_q8() noexcept { return parse_flag_01("STRATA_LORA_STATIC_MERGE_PROMOTE_Q8"); }
inline bool lora_fast_bf16() noexcept { return parse_flag_01("STRATA_LORA_FAST_BF16"); }
inline bool rmsnorm_hoist() noexcept { return parse_flag_01("STRATA_RMSNORM_HOIST"); }

// ---- 2. PLE THP Hugepage RAM, GatherPool, 4 GiB Hot VRAM Cache (A-15) & 24-CTA PLE Postops (C-03) ----
inline bool ple_hugepage_ram() noexcept { return parse_flag_01("STRATA_PLE_HUGEPAGE_RAM"); }
inline bool ple_gather_pool() noexcept { return parse_flag_01("STRATA_PLE_GATHER_POOL"); }
inline uint64_t ple_vram_cache_mib() noexcept { return parse_flag_u64("STRATA_PLE_VRAM_CACHE_MIB", 0); }
inline bool ple_batch_gather() noexcept { return parse_flag_01("STRATA_QWEN4_PLE_BATCH_GATHER"); }

/// C-03: 24-CTA Coalesced PLE Postops — strictly sm_89+ gated (default 0 everywhere, forced OFF on sm_86!).
inline bool ple_postops_fast(int dev = -1) noexcept {
    if (!parse_flag_01("STRATA_QWEN4_PLE_POSTOPS_FAST")) return false;
    return cuda_device_is_sm89_plus(dev);
}

// ---- 3. Zero-DRAM Split-Head BM=64 Top-64 & DIST_TOPK (B-08) ----
inline bool split_head_zero_dram() noexcept {
    return parse_flag_01("STRATA_SPLIT_HEAD_ZERO_DRAM") || parse_flag_01("STRATA_ZERO_DRAM_SAMPLER");
}
inline bool split_head_dist_topk() noexcept { return parse_flag_01("STRATA_QWEN4_SPLIT_HEAD_DIST_TOPK"); }
inline bool split_head_host() noexcept { return parse_flag_01("STRATA_QWEN4_SPLIT_HEAD_HOST"); }
inline int split_head_gpu0() noexcept { return parse_flag_int("STRATA_QWEN4_SPLIT_HEAD_GPU0", -1); }
inline bool sampler_async() noexcept { return parse_flag_01("STRATA_SAMPLER_ASYNC"); }
inline bool async_stage_wait() noexcept { return parse_flag_01("STRATA_ASYNC_STAGE_WAIT"); }
inline bool batch_doorbell() noexcept { return parse_flag_01("STRATA_BATCH_DOORBELL"); }
inline bool sampler_batch_rows() noexcept { return parse_flag_01("STRATA_SAMPLER_BATCH_ROWS"); }

// ---- 4. Exact FP64 Warp Router (B-05b) & Resident Plan Fast (B-13) ----
inline bool exact_fp64_warp_router() noexcept { return parse_flag_01("STRATA_AGX_EXACT_FP64_ROUTER"); }
inline bool c1_route_plan() noexcept { return parse_flag_01("STRATA_QWEN4_C1_ROUTE_PLAN"); }
inline int resident_plan_fast() noexcept {
    const int v = parse_flag_int("STRATA_RESIDENT_PLAN_FAST", 0);
    if (v != 0) return v;
    return parse_flag_int("STRATA_QWEN4_RESIDENT_PLAN_FAST", 0);
}

// ---- 5. Decode Handoff BF16/Q8 (B-09) & Graph Coalesce / PingPong / Slot Resolve (B-13) ----
inline int dec_handoff_mode() noexcept {
    if (parse_flag_01("STRATA_QWEN4_DEC_HANDOFF_Q8")) return 2;
    if (parse_flag_01("STRATA_QWEN4_DEC_HANDOFF_BF16")) return 1;
    return 0;
}
inline bool dec_handoff_bf16() noexcept { return parse_flag_01("STRATA_QWEN4_DEC_HANDOFF_BF16"); }
inline bool dec_handoff_q8() noexcept { return parse_flag_01("STRATA_QWEN4_DEC_HANDOFF_Q8"); }
inline bool handoff_q8_p2p() noexcept { return parse_flag_01("STRATA_QWEN4_HANDOFF_Q8_P2P"); }
inline bool pp4_fused_handoff() noexcept { return parse_flag_01("STRATA_PP4_FUSED_HANDOFF"); }
inline bool graph_coalesce() noexcept { return parse_flag_01("STRATA_QWEN4_GRAPH_COALESCE"); }
inline bool gdn_pingpong() noexcept { return parse_flag_01("STRATA_QWEN4_GDN_PINGPONG"); }
inline bool gdn_t2_skip() noexcept { return parse_flag_01("STRATA_QWEN4_GDN_T2_SKIP"); }
inline bool gdn_inline_commit() noexcept { return parse_flag_01("STRATA_QWEN4_GDN_INLINE_COMMIT"); }
inline bool gdn_ab_occ16() noexcept { return parse_flag_01("STRATA_GDN_AB_OCC16"); }
inline bool gdn_ab_split_t() noexcept { return parse_flag_01("STRATA_GDN_AB_SPLIT_T"); }
inline bool gdn_step_vec128() noexcept { return parse_flag_01("STRATA_GDN_STEP_VEC128"); }
inline bool gdn_groups_qfuse_commit() noexcept { return parse_flag_01("STRATA_GDN_GROUPS_QFUSE_COMMIT"); }
inline bool gdn_norm_qfuse() noexcept { return parse_flag_01("STRATA_GDN_NORM_QFUSE"); }
inline bool ingraph_zero_epoch() noexcept { return parse_flag_01("STRATA_QWEN4_INGRAPH_ZERO_EPOCH"); }
inline bool kv_resolve_batch() noexcept { return parse_flag_01("STRATA_KV_RESOLVE_BATCH"); }
inline bool kv_stage_sel_gpu() noexcept { return parse_flag_01("STRATA_KV_STAGE_SEL_GPU"); }
inline bool kv_stream_wide() noexcept { return parse_flag_01("STRATA_KV_STREAM_WIDE"); }
inline bool dec_t8_batch_fuse() noexcept { return parse_flag_01("STRATA_QWEN4_DEC_T8_BATCH_FUSE"); }
inline bool dec_t16_fuse() noexcept { return parse_flag_01("STRATA_QWEN4_DEC_T16_FUSE"); }
inline bool verify_hetero_batch() noexcept { return parse_flag_01("STRATA_VERIFY_HETERO_BATCH"); }
inline bool batch_group_graphs() noexcept { return parse_flag_01("STRATA_QWEN4_BATCH_GROUP_GRAPHS"); }
inline bool graph_key_collapse_env() noexcept { return parse_flag_01("STRATA_GRAPH_KEY_COLLAPSE"); }
inline bool graph_key_collapse() noexcept { return graph_key_collapse_env() || batch_group_graphs(); }
inline bool graph_s_tiers() noexcept {
    return batch_group_graphs() || (graph_key_collapse() && parse_flag_01("STRATA_GRAPH_S_TIERS"));
}

// ---- 6. SH9_VEC128, Q5K/IQ4XS_BM64_DEC, SoA128 HC mid T<=8 (B-14), W64 TC, IlQ5K (B-04) ----
inline int sh9_vec128() noexcept { return parse_flag_int("STRATA_SH9_VEC128", 0); }
inline bool sh9_iq3s() noexcept { return parse_flag_01("STRATA_SH9_IQ3S"); }
inline bool iq3_sh9() noexcept { return parse_flag_01("STRATA_IQ3_SH9"); }
inline bool decode_moe_kscalar() noexcept { return parse_flag_01("STRATA_QWEN4_DECODE_MOE_KSCALAR"); }
inline bool moe_w64_tc() noexcept { return parse_flag_01("STRATA_QWEN4_MOE_W64_TC"); }
inline bool moe_nc8() noexcept { return parse_flag_01("STRATA_QWEN4_MOE_NC8"); }
inline bool moe_nc8_down_only() noexcept { return parse_flag_01("STRATA_QWEN4_MOE_NC8_DOWN_ONLY"); }
inline bool q6k_bm64_dec() noexcept { return parse_flag_01("STRATA_Q6K_BM64_DEC"); }
inline bool q8_bm64_dec() noexcept { return parse_flag_01("STRATA_Q8_BM64_DEC"); }
inline bool qwen4_dec_bm64_ext() noexcept { return parse_flag_01("STRATA_QWEN4_DEC_BM64_EXT"); }
inline bool gr_down_lowreg() noexcept { return parse_flag_01("STRATA_GR_DOWN_LOWREG"); }
inline bool gr_smem_swizzle() noexcept { return parse_flag_01("STRATA_GR_SMEM_SWIZZLE"); }
inline bool gr_up_3cta() noexcept { return parse_flag_01("STRATA_GR_UP_3CTA"); }
inline bool gr_fuse_zero_ulp() noexcept { return parse_flag_01("STRATA_QWEN4_GR_FUSE_ZERO_ULP"); }
inline bool gr_up_zero_ulp() noexcept { return parse_flag_01("STRATA_QWEN4_GR_UP_ZERO_ULP"); }
inline bool mmvq_il_v2() noexcept { return parse_flag_01("STRATA_MMVQ_IL_V2"); }
inline bool mmvq_il_v2_ext() noexcept { return parse_flag_01("STRATA_MMVQ_IL_V2_EXT"); }
inline bool mmvq_il_89_wide() noexcept { return parse_flag_01("STRATA_MMVQ_IL_89_WIDE"); }
inline bool mmvq_small_rows() noexcept { return parse_flag_01("STRATA_MMVQ_SMALL_ROWS"); }
inline bool ilq5k_nospill() noexcept { return parse_flag_01("STRATA_AGX_ILQ5K_NOSPILL"); }

// ---- 7. QSA Q4_0 Attn (B-15) & QSA Selection (B-16) ----
inline bool qsa_smem_carveout() noexcept { return parse_flag_01("STRATA_QSA_SMEM_CARVEOUT"); }
inline bool qsa_q4_coalesce() noexcept { return parse_flag_01("STRATA_QSA_Q4_COALESCE"); }
inline bool qsa_attn_fast() noexcept { return parse_flag_01("STRATA_QSA_ATTN_FAST"); }
inline int attn_nosplit_min_chunks() noexcept { return parse_flag_int("STRATA_ATTN_NOSPLIT_MIN_CHUNKS", 0); }
inline bool attn_split_head() noexcept { return parse_flag_01("STRATA_ATTN_SPLIT_HEAD"); }
inline bool mtp_attn_chunk256() noexcept { return parse_flag_01("STRATA_MTP_ATTN_CHUNK256"); }
inline int qsa_merge_split_min() noexcept { return parse_flag_int("STRATA_QSA_MERGE_SPLIT_MIN", 0); }
inline bool qsa_wave_align() noexcept { return parse_flag_01("STRATA_QSA_WAVE_ALIGN"); }
inline bool pa_fp16_tc() noexcept { return parse_flag_01("STRATA_QWEN4_PA_FP16_TC"); }
inline bool pa_f16tc_fast() noexcept { return parse_flag_01("STRATA_QWEN4_PA_F16TC_FAST"); }
inline int pa_fp16_tc_min_nq() noexcept { return parse_flag_int("STRATA_QWEN4_PA_FP16_TC_MIN_NQ", 0); }
inline bool prompt_attn_q4_imma() noexcept { return parse_flag_01("STRATA_PROMPT_ATTN_Q4_IMMA"); }
inline bool prompt_attn_split_kv() noexcept { return parse_flag_01("STRATA_PROMPT_ATTN_SPLIT_KV"); }
inline bool qsa_prompt_attn_pow2() noexcept { return parse_flag_01("STRATA_QSA_PROMPT_ATTN_POW2"); }
inline bool qsa_prompt_attn_shared_kv() noexcept { return parse_flag_01("STRATA_QSA_PROMPT_ATTN_SHARED_KV"); }
inline bool qsa_pa_imma() noexcept { return parse_flag_01("STRATA_QWEN4_QSA_PA_IMMA"); }
inline bool frontier_zero() noexcept { return parse_flag_01("STRATA_QWEN4_FRONTIER_ZERO"); }
inline bool qsa_topk_reg_nospill() noexcept { return parse_flag_01("STRATA_QSA_TOPK_REG_NOSPILL"); }
inline bool qsa_topk_gvr() noexcept { return parse_flag_01("STRATA_QSA_TOPK_GVR"); }
inline bool qsa_tp_score1_i8() noexcept { return parse_flag_01("STRATA_QSA_TP_SCORE1_I8"); }
inline bool qsa_idx_fp8() noexcept { return parse_flag_01("STRATA_QSA_IDX_FP8"); }
inline bool qsa_idx_fp16() noexcept { return parse_flag_01("STRATA_QSA_IDX_FP16"); }
inline bool qsa_shared_prefix_dedup() noexcept { return parse_flag_01("STRATA_QSA_SHARED_PREFIX_DEDUP"); }
inline bool qsa_dedup_proj() noexcept { return parse_flag_01("STRATA_QWEN4_DEDUP_QSA_PROJ"); }
inline bool qsa_paged_tc() noexcept { return parse_flag_01("STRATA_QWEN4_QSA_PAGED_TC"); }

// ---- 8. L2 Persistence (B-02) & Boot Weight Integrity CRC (A-17) ----
inline bool l2_persist() noexcept { return parse_flag_01("STRATA_L2_PERSIST"); }
inline bool boot_weight_crc() noexcept { return parse_flag_01("STRATA_BOOT_WEIGHT_CRC"); }

#else  // !STRATA_AGX_EXT (0-byte / 0-symbol diff on flash_next)

inline constexpr bool cuda_device_is_sm89_plus(int = -1) noexcept { return false; }
inline constexpr bool lora_static_merge_q8() noexcept { return false; }
inline constexpr bool lora_static_merge_promote_q8() noexcept { return false; }
inline constexpr bool lora_fast_bf16() noexcept { return false; }
inline constexpr bool rmsnorm_hoist() noexcept { return false; }
inline constexpr bool ple_hugepage_ram() noexcept { return false; }
inline constexpr bool ple_gather_pool() noexcept { return false; }
inline constexpr uint64_t ple_vram_cache_mib() noexcept { return 0; }
inline constexpr bool ple_batch_gather() noexcept { return false; }
inline constexpr bool ple_postops_fast(int = -1) noexcept { return false; }
inline constexpr bool split_head_zero_dram() noexcept { return false; }
inline constexpr bool split_head_dist_topk() noexcept { return false; }
inline constexpr bool split_head_host() noexcept { return false; }
inline constexpr int split_head_gpu0() noexcept { return -1; }
inline constexpr bool sampler_async() noexcept { return false; }
inline constexpr bool async_stage_wait() noexcept { return false; }
inline constexpr bool batch_doorbell() noexcept { return false; }
inline constexpr bool sampler_batch_rows() noexcept { return false; }
inline constexpr bool exact_fp64_warp_router() noexcept { return false; }
inline constexpr bool c1_route_plan() noexcept { return false; }
inline constexpr int resident_plan_fast() noexcept { return 0; }
inline constexpr int dec_handoff_mode() noexcept { return 0; }
inline constexpr bool dec_handoff_bf16() noexcept { return false; }
inline constexpr bool dec_handoff_q8() noexcept { return false; }
inline constexpr bool handoff_q8_p2p() noexcept { return false; }
inline constexpr bool pp4_fused_handoff() noexcept { return false; }
inline constexpr bool graph_coalesce() noexcept { return false; }
inline constexpr bool gdn_pingpong() noexcept { return false; }
inline constexpr bool gdn_t2_skip() noexcept { return false; }
inline constexpr bool gdn_inline_commit() noexcept { return false; }
inline constexpr bool gdn_ab_occ16() noexcept { return false; }
inline constexpr bool gdn_ab_split_t() noexcept { return false; }
inline constexpr bool gdn_step_vec128() noexcept { return false; }
inline constexpr bool gdn_groups_qfuse_commit() noexcept { return false; }
inline constexpr bool gdn_norm_qfuse() noexcept { return false; }
inline constexpr bool ingraph_zero_epoch() noexcept { return false; }
inline constexpr bool kv_resolve_batch() noexcept { return false; }
inline constexpr bool kv_stage_sel_gpu() noexcept { return false; }
inline constexpr bool kv_stream_wide() noexcept { return false; }
inline constexpr bool dec_t8_batch_fuse() noexcept { return false; }
inline constexpr bool dec_t16_fuse() noexcept { return false; }
inline constexpr bool verify_hetero_batch() noexcept { return false; }
inline constexpr bool batch_group_graphs() noexcept { return false; }
inline constexpr bool graph_key_collapse_env() noexcept { return false; }
inline constexpr bool graph_key_collapse() noexcept { return false; }
inline constexpr bool graph_s_tiers() noexcept { return false; }
inline constexpr int sh9_vec128() noexcept { return 0; }
inline constexpr bool sh9_iq3s() noexcept { return false; }
inline constexpr bool iq3_sh9() noexcept { return false; }
inline constexpr bool decode_moe_kscalar() noexcept { return false; }
inline constexpr bool moe_w64_tc() noexcept { return false; }
inline constexpr bool moe_nc8() noexcept { return false; }
inline constexpr bool moe_nc8_down_only() noexcept { return false; }
inline constexpr bool q6k_bm64_dec() noexcept { return false; }
inline constexpr bool q8_bm64_dec() noexcept { return false; }
inline constexpr bool qwen4_dec_bm64_ext() noexcept { return false; }
inline constexpr bool gr_down_lowreg() noexcept { return false; }
inline constexpr bool gr_smem_swizzle() noexcept { return false; }
inline constexpr bool gr_up_3cta() noexcept { return false; }
inline constexpr bool gr_fuse_zero_ulp() noexcept { return false; }
inline constexpr bool gr_up_zero_ulp() noexcept { return false; }
inline constexpr bool mmvq_il_v2() noexcept { return false; }
inline constexpr bool mmvq_il_v2_ext() noexcept { return false; }
inline constexpr bool mmvq_il_89_wide() noexcept { return false; }
inline constexpr bool mmvq_small_rows() noexcept { return false; }
inline constexpr bool ilq5k_nospill() noexcept { return false; }
inline constexpr bool qsa_smem_carveout() noexcept { return false; }
inline constexpr bool qsa_q4_coalesce() noexcept { return false; }
inline constexpr bool qsa_attn_fast() noexcept { return false; }
inline constexpr int attn_nosplit_min_chunks() noexcept { return 0; }
inline constexpr bool attn_split_head() noexcept { return false; }
inline constexpr bool mtp_attn_chunk256() noexcept { return false; }
inline constexpr int qsa_merge_split_min() noexcept { return 0; }
inline constexpr bool qsa_wave_align() noexcept { return false; }
inline constexpr bool pa_fp16_tc() noexcept { return false; }
inline constexpr bool pa_f16tc_fast() noexcept { return false; }
inline constexpr int pa_fp16_tc_min_nq() noexcept { return 0; }
inline constexpr bool prompt_attn_q4_imma() noexcept { return false; }
inline constexpr bool prompt_attn_split_kv() noexcept { return false; }
inline constexpr bool qsa_prompt_attn_pow2() noexcept { return false; }
inline constexpr bool qsa_prompt_attn_shared_kv() noexcept { return false; }
inline constexpr bool qsa_pa_imma() noexcept { return false; }
inline constexpr bool frontier_zero() noexcept { return false; }
inline constexpr bool qsa_topk_reg_nospill() noexcept { return false; }
inline constexpr bool qsa_topk_gvr() noexcept { return false; }
inline constexpr bool qsa_tp_score1_i8() noexcept { return false; }
inline constexpr bool qsa_idx_fp8() noexcept { return false; }
inline constexpr bool qsa_idx_fp16() noexcept { return false; }
inline constexpr bool qsa_shared_prefix_dedup() noexcept { return false; }
inline constexpr bool qsa_dedup_proj() noexcept { return false; }
inline constexpr bool qsa_paged_tc() noexcept { return false; }
inline constexpr bool l2_persist() noexcept { return false; }
inline constexpr bool boot_weight_crc() noexcept { return false; }

#endif  // STRATA_AGX_EXT

}  // namespace strata::agx::decode_env
