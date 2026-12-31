// src/agx/env.cpp - Centralized Strata-AGX environment switch registry & arch defaults filter hook.
#include "strata/agx/env.hpp"
#include "strata/agx/env_alias.hpp"
#include "strata/agx/marlin_runtime_agx.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>

namespace strata::agx {

namespace {

bool env_flag(const char* name, bool def = false) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
    size_t len = std::strlen(v);
    while (len > 0 && (v[len - 1] == ' ' || v[len - 1] == '\t' || v[len - 1] == '\r' || v[len - 1] == '\n')) --len;
    if (len == 0) return def;
    auto eq_ci = [&](const char* lit) noexcept -> bool {
        const size_t n = std::strlen(lit);
        if (len != n) return false;
        for (size_t i = 0; i < n; ++i) {
            unsigned char c = static_cast<unsigned char>(v[i]);
            if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
            if (c != static_cast<unsigned char>(lit[i])) return false;
        }
        return true;
    };
    if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no")) return false;
    if (eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes")) return true;
    return def;
}

int env_int(const char* name, int def = 0) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    return std::atoi(v);
}

uint64_t env_u64(const char* name, uint64_t def = 0) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    while (*v == ' ' || *v == '\t') ++v;
    if (*v == '\0') return def;
    if (*v == '-') return 0ull;
    char* end = nullptr;
    errno = 0;
    const unsigned long long x = std::strtoull(v, &end, 10);
    if (end == v || errno == ERANGE) return def;
    return static_cast<uint64_t>(x);
}

float env_float(const char* name, float def, float lo, float hi) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    if (end == v || !std::isfinite(x)) return def;
    return std::clamp(x, lo, hi);
}

bool env_mask_u32(const char* name, uint32_t& out) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 0);
    if (end == v) return false;
    out = static_cast<uint32_t>(parsed & 0xffffffffull);
    return true;
}

int parse_graph_collapse_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    if ((v[0] == '0' && v[1] == '\0') || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return 0;
    }
    if ((v[0] == '1' && v[1] == '\0') || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) {
        return 1;
    }
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return 0;
    if (val >= 2) return 2;
    return (val == 1) ? 1 : 0;
}

uint32_t env_dev_id_list_mask(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return 0u;
    uint32_t mask = 0u;
    const char* p = v;
    while (*p != '\0') {
        while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        const char* start = p;
        while (*p != '\0' && *p != ',' && *p != ';' && *p != ' ' && *p != '\t') ++p;
        const size_t len = static_cast<size_t>(p - start);
        if (len == 0 || len >= 16) continue;
        char buf[16]{};
        std::memcpy(buf, start, len);
        buf[len] = '\0';
        char* end = nullptr;
        const long id = std::strtol(buf, &end, 10);
        if (end != buf && *end == '\0' && id >= 0 && id < 32) {
            mask |= (uint32_t(1u) << static_cast<uint32_t>(id));
        }
    }
    return mask;
}

EnvFlags load_env_flags() noexcept {
    EnvFlags f{};
    f.partial_p2p            = env_flag("STRATA_PARTIAL_P2P", false);
    f.p2p_hop_mask_set       = env_mask_u32("STRATA_P2P_HOP_MASK", f.p2p_hop_mask);
    f.x570_async_hop_overlap = env_flag("STRATA_X570_ASYNC_HOP_OVERLAP", false);
    f.x570_hop_slice_mib     = std::clamp(env_int("STRATA_X570_HOP_SLICE_MIB", 4), 1, 16);
    f.segpool_v2             = env_flag("STRATA_SEGPOOL_V2", false);
    f.dec_handoff_bf16       = env_alias_bool(env_var("STRATA_DEC_HANDOFF_BF16"), env_var("STRATA_QWEN4_DEC_HANDOFF_BF16"), false);
    f.dec_p2p_direct         = env_flag("STRATA_DEC_P2P_DIRECT", false);
    f.dec_p2p_direct_w32     = env_flag("STRATA_DEC_P2P_DIRECT_W32", false);
    f.l2_persist_mib         = env_u64("STRATA_L2_PERSIST_MIB", 0);
    f.l2_evict_last_hot      = env_flag("STRATA_L2_EVICT_LAST_HOT", false);
    {
        const char* gk_primary = std::getenv("STRATA_GRAPH_KEY_COLLAPSE");
        const char* gk_alias   = std::getenv("STRATA_GRAPH_COLLAPSE");
        f.graph_collapse_mode  = (gk_primary != nullptr && gk_primary[0] != '\0')
                                     ? parse_graph_collapse_mode(gk_primary)
                                     : parse_graph_collapse_mode(gk_alias);
        f.graph_collapse       = (f.graph_collapse_mode >= 1);
    }
    f.indirect_knapsack      = env_flag("STRATA_INDIRECT_KNAPSACK", false);
    f.dynamic_pgroup         = env_flag("STRATA_DYNAMIC_PGROUP", false);
    f.graph_lazy_capture_hits = std::clamp(env_int("STRATA_GRAPH_LAZY_CAPTURE_HITS", 0), 0, 1024);
    f.graph_coalesce         = env_alias_bool(env_var("STRATA_GRAPH_COALESCE"), env_var("STRATA_QWEN4_GRAPH_COALESCE"), false);
    f.batch_graph_cap        = std::max(0, env_int("STRATA_BATCH_GRAPH_CAP", 0));
    f.gdn_pingpong           = env_flag("STRATA_GDN_PINGPONG", false);  // deprecated 1-release compatibility no-op
    f.split_head_bm64_topk64 = env_flag("STRATA_SPLIT_HEAD_BM64_TOPK64", false);
    f.split_head_bm64_grammar_mask = env_flag("STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK", false);
    f.split_head_dist_topk   = env_flag("STRATA_SPLIT_HEAD_DIST_TOPK", false);
    f.split_head_tp4         = env_flag("STRATA_SPLIT_HEAD_TP4", false);
    {
        uint32_t m = 0x9u;
        f.split_head_tp4_mask_set = env_mask_u32("STRATA_SPLIT_HEAD_TP4_MASK", m);
        f.split_head_tp4_mask = f.split_head_tp4_mask_set ? m : 0x9u;
    }
    if (const char* tr = std::getenv("STRATA_SPLIT_HEAD_TP4_ROWS"); tr != nullptr && tr[0] != '\0') {
        f.split_head_tp4_rows = tr;
    }
    {
        const char* mf = std::getenv("STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB");
        f.split_head_tp4_min_free_mib = (mf != nullptr && mf[0] != '\0')
                                            ? env_u64("STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB", 900ull)
                                            : 900ull;
    }
    f.split_head_flash_sampling = env_flag("STRATA_SPLIT_HEAD_FLASH_SAMPLING", false);
    f.split_head_planar_q6k     = env_flag("STRATA_SPLIT_HEAD_PLANAR_Q6K", false);
    f.split_head_tp2_wc_bridge  = env_flag("STRATA_SPLIT_HEAD_TP2_WC_BRIDGE", false);
    if (const char* sm = std::getenv("STRATA_SPLIT_HEAD_TP4_SYNC_MODE"); sm != nullptr && sm[0] != '\0') {
        f.split_head_tp4_sync_mode = sm;
    }
    f.split_head_flash_spec_verify = env_flag("STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY", false);
    f.group_dist_mtp         = env_flag("STRATA_GROUP_DIST_MTP", false) || env_flag("STRATA_GROUP_DISTRIBUTED_MTP", false);
    f.group_dist_mtp_exclude_mask = env_dev_id_list_mask("STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS");
    f.piped_mtp_adaptive     = env_flag("STRATA_PIPED_MTP_ADAPTIVE_DEPTH", false);
    {
        const int ema_v = env_int("STRATA_PIPED_MTP_ADAPTIVE_EMA", 0);
        const bool ema_b = env_flag("STRATA_PIPED_MTP_ADAPTIVE_EMA", false);
        f.piped_mtp_adaptive_ema_mode = (ema_v >= 2) ? 2 : ((ema_v == 1 || ema_b) ? 1 : 0);
        f.piped_mtp_adaptive_ema = (f.piped_mtp_adaptive_ema_mode > 0);
    }
    f.piped_suffix           = env_flag("STRATA_PIPED_SUFFIX", false);
    f.gpu_sam_trie           = env_flag("STRATA_GPU_SAM_TRIE", false);
    {
        const char* pss = std::getenv("STRATA_GPU_SAM_PER_SLOT_SKIP");
        const bool explicit_off = (pss != nullptr && pss[0] == '0' && pss[1] == '\0');
        f.gpu_sam_per_slot_skip = !explicit_off &&
                                  (env_flag("STRATA_GPU_SAM_PER_SLOT_SKIP", false) ||
                                   (f.piped_suffix && f.gpu_sam_trie));
    }
    f.gpu_sam_arctic_shared  = env_flag("STRATA_GPU_SAM_ARCTIC_SHARED", false);
    f.mtp_sam_direct_handoff = env_flag("STRATA_MTP_SAM_DIRECT_HANDOFF", false);
    f.mtp_full_chain_graph   = env_flag("STRATA_MTP_FULL_CHAIN_GRAPH", false);
    f.jetspec_budget         = env_flag("STRATA_JETSPEC_BUDGET", false);
    f.verify_moe_trunc_tau   = env_float("STRATA_VERIFY_MOE_TRUNC_TAU", 0.0f, 0.0f, 0.99f);
    f.mtp_reuse_qsa_index    = env_flag("STRATA_MTP_REUSE_QSA_INDEX", false);
    f.deferred_gpu_eos       = env_flag("STRATA_DEFERRED_GPU_EOS", false);
    f.mtp_chain_wide         = env_flag("STRATA_MTP_CHAIN_WIDE", false);
    f.mtp_merged_catchup_draft = env_flag("STRATA_MTP_MERGED_CATCHUP_DRAFT", false);
    f.token_tree             = env_flag("STRATA_TOKEN_TREE", false);
    f.token_tree_fork_thresh = env_float("STRATA_TOKEN_TREE_FORK_THRESH", 0.60f, 0.05f, 0.95f);
    f.token_tree_iso2        = env_flag("STRATA_TOKEN_TREE_ISO2", false);
    f.token_tree_iso2_fork_thresh = env_float("STRATA_TOKEN_TREE_ISO2_FORK_THRESH", 0.60f, 0.05f, 0.95f);
    f.spec_row_budget        = std::max(0, env_int("STRATA_SPEC_ROW_BUDGET", 0));
    {
        const int t32_v = env_int("STRATA_T32_DENSE_EXACT", 0);
        f.t32_dense_exact_on = (t32_v >= 1 && t32_v <= 3) || env_flag("STRATA_T32_DENSE_EXACT", false) ||
                               env_flag("STRATA_T32_DENSE_2CTA", false);
        const char* pw = std::getenv("STRATA_PIPED_MTP_WIDE");
        if (pw == nullptr || pw[0] == '\0' || (pw[0] == '0' && pw[1] == '\0') ||
            std::strcmp(pw, "false") == 0 || std::strcmp(pw, "FALSE") == 0 ||
            std::strcmp(pw, "off") == 0 || std::strcmp(pw, "OFF") == 0) {
            f.piped_mtp_wide = false;
            f.piped_mtp_wide_cap = 0;
        } else if ((pw[0] == '1' && pw[1] == '\0') ||
                   std::strcmp(pw, "true") == 0 || std::strcmp(pw, "TRUE") == 0 ||
                   std::strcmp(pw, "on") == 0 || std::strcmp(pw, "ON") == 0) {
            f.piped_mtp_wide = true;
            f.piped_mtp_wide_cap =
                (f.t32_dense_exact_on || f.jetspec_budget ||
                 env_int("STRATA_PIPED_MTP", 0) >= 2 || f.spec_row_budget > 16)
                    ? 32 : 16;
        } else {
            const int v = std::atoi(pw);
            if (v == 2) {
                f.piped_mtp_wide = true;
                f.piped_mtp_wide_cap = 32;
            } else if (v >= 9) {
                f.piped_mtp_wide = true;
                f.piped_mtp_wide_cap = std::clamp(v, 9, 32);
            } else {
                f.piped_mtp_wide = false;
                f.piped_mtp_wide_cap = 0;
            }
        }
    }
    f.entropy_draft_budget   = env_flag("STRATA_ENTROPY_DRAFT_BUDGET", false);
    {
        const char* mma_raw = std::getenv("STRATA_DEC_SHORT_BATCH_MMA");
        const bool mma_explicit_off = (mma_raw != nullptr && mma_raw[0] == '0' && mma_raw[1] == '\0');
        const bool mma_master = env_flag("STRATA_DEC_SHORT_BATCH_MMA", false);
        const char* ext_raw = std::getenv("STRATA_DEC_SHORT_BATCH_MMA_EXT");
        const bool ext_explicit = (ext_raw != nullptr && ext_raw[0] != '\0');
        const bool ext_val = env_flag("STRATA_DEC_SHORT_BATCH_MMA_EXT", false);
        f.dec_short_batch_mma     = !mma_explicit_off && (mma_master || (ext_explicit && ext_val));
        f.dec_short_batch_mma_ext = f.dec_short_batch_mma && (ext_explicit ? ext_val : true);
    }
    f.dec_short_batch_mma_min = std::clamp(env_int("STRATA_DEC_SHORT_BATCH_MMA_MIN", 2), 1, 8);
    f.dec_short_batch_mma_min_entries = std::max(0, env_int("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", 0));
    f.dec_cold_ef_gemv        = env_flag("STRATA_DEC_COLD_EF_GEMV", false);
    f.dec_fuse_epilogue_q8   = env_flag("STRATA_DEC_FUSE_EPILOGUE_Q8", false);
    f.dec_qsa_gate_epilogue  = env_flag("STRATA_DEC_QSA_GATE_EPILOGUE", false);
    f.commit_qsa_chunk16     = env_flag("STRATA_COMMIT_QSA_CHUNK16", false);
    f.dec_qsa_batch_append   = env_flag("STRATA_DEC_QSA_BATCH_APPEND", false);
    f.dec_async_barrier_opt  = env_flag("STRATA_DEC_ASYNC_BARRIER_OPT", false);
    f.dc_direct_write        = env_flag("STRATA_DC_DIRECT_WRITE", false);
    f.qsa_smem_carveout      = env_flag("STRATA_QSA_SMEM_CARVEOUT", false);
    f.qsa_splitkv_worksteal  = env_flag("STRATA_QSA_SPLITKV_WORKSTEAL", false);
    f.qsa_splitkv_worksteal_streamed_only = env_flag("STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY", false);
    f.qsa_splitkv_worksteal_min_ctx       = std::max(0, env_int("STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX", 0));

    f.batch_admit            = env_flag("STRATA_BATCH_ADMIT", false);
    f.batch_admit_max        = std::clamp(env_int("STRATA_BATCH_ADMIT_MAX", 8), 1, 64);
    {
        const int64_t md = env_alias_i64_3(
            env_var("STRATA_BATCH_ADMIT_MAX_DELTA"),
            env_var("STRATA_BADMIT_COLD_MAX_DELTA"),
            env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA"),
            8704);
        f.batch_admit_max_delta = (md > 0) ? static_cast<int>(md) : 8704;
    }
    f.badmit_conc_prefill    = env_alias_bool(env_var("STRATA_BADMIT_CONC_PREFILL"), env_var("STRATA_QWEN4_BADMIT_CONC_PREFILL"), false);
    {
        const int cc = env_alias_int(env_var("STRATA_BADMIT_COLD_CAP"), env_var("STRATA_QWEN4_BADMIT_COLD_CAP"), 0);
        f.badmit_cold_cap = (cc > 0) ? cc : 0;
    }
    f.badmit_piggyback_warm  = env_flag("STRATA_BADMIT_PIGGYBACK_WARM", false);
    f.badmit_piggyback_max_delta = std::clamp(env_int("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", 1024), 64, 2048);
    f.badmit_piggyback_rows  = std::clamp(env_int("STRATA_BADMIT_PIGGYBACK_ROWS", 16), 2, 32);
    f.admit_decode_fair_steps = std::clamp(env_int("STRATA_ADMIT_DECODE_FAIR_STEPS", 0), 0, 32);
    f.slot_read_cold         = env_flag("STRATA_SLOT_READ_COLD", false);
    f.mrope_decoupled_prefill = env_flag("STRATA_MROPE_DECOUPLED_PREFILL", false);
    f.badmit_async_prep      = env_flag("STRATA_BADMIT_ASYNC_PREP", false);
    f.contig_snapshot_clone  = env_flag("STRATA_CONTIG_SNAPSHOT_CLONE", false);
    {
        const char* p_raw = std::getenv("STRATA_CONTIG_SNAPSHOT_POOL_MIB");
        const uint64_t pmib = (p_raw != nullptr && p_raw[0] != '\0') ? env_u64("STRATA_CONTIG_SNAPSHOT_POOL_MIB", 512ull) : 512ull;
        f.contig_snapshot_pool_mib = std::clamp<uint64_t>(pmib, 0ull, 16384ull);
        const char* mf_raw = std::getenv("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB");
        const uint64_t mfmib = (mf_raw != nullptr && mf_raw[0] != '\0') ? env_u64("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB", 1200ull) : 1200ull;
        f.contig_snapshot_min_free_mib = std::clamp<uint64_t>(mfmib > 0 ? mfmib : 1200ull, 256ull, 16384ull);
        f.contig_snapshot_min_prefix = std::clamp(env_int("STRATA_CONTIG_SNAPSHOT_MIN_PREFIX", 256), 4, 131072);
        f.contig_snapshot_stream_st = env_flag("STRATA_CONTIG_SNAPSHOT_STREAM_ST", true);
    }
    f.pp4_group_balance      = env_alias_bool(env_var("STRATA_PP4_GROUP_BALANCE"), env_var("STRATA_QWEN4_PP4_GROUP_BALANCE"), false);
    f.pp4_micro_chunk        = env_flag("STRATA_PP4_MICRO_CHUNK", false);
    f.disjoint_draft_scratch = env_flag("STRATA_DISJOINT_DRAFT_SCRATCH", false);
    f.pf_i8_2cta             = env_flag("STRATA_PF_MOE_I8_2CTA", false);
    f.marlin_repack          = env_flag("STRATA_MARLIN_REPACK", false);
    f.pf_dm16_e4m3           = env_alias_bool(env_var("STRATA_PF_MOE_FP16_OUT"), env_var("STRATA_PF_E4M3_DM16"), false);
    f.pf_hc_imma             = env_flag("STRATA_PF_HC_IMMA", false);
    f.pf_hc_down_silu_bf16   = env_flag("STRATA_PF_HC_DOWN_SILU_BF16", false);
    f.pf_shexp_imma          = env_flag("STRATA_PF_SHEXP_IMMA", false);
    f.pf_gdn_bf16out         = env_flag("STRATA_PF_GDN_BF16OUT", false) || env_flag("STRATA_GDN_BF16OUT", false);
    f.gdn_tc_tiles4_fuse_norm = env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", false);
    f.gdn_kgrp128            = env_flag("STRATA_GDN_KGRP128", false);
    f.gdn_flashqla           = env_flag("STRATA_GDN_FLASHQLA", false);
    {
        const char* v = std::getenv("STRATA_GDN_FLASHQLA_V2");
        if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
            f.gdn_flashqla_v2 = 0;
        } else {
            const int n = std::atoi(v);
            if (n > 0) {
                f.gdn_flashqla_v2 = n;
            } else {
                const bool b = (std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
                                std::strcmp(v, "on") == 0);
                f.gdn_flashqla_v2 = b ? 1 : 0;
            }
        }
    }
    {
        const char* rssm_v = std::getenv("STRATA_GDN_REPLAY_SSM");
        const bool rssm_explicit_off = (rssm_v != nullptr && rssm_v[0] == '0' && rssm_v[1] == '\0');
        const int rssm_l_raw = env_int("STRATA_GDN_REPLAY_SSM_L", 0);
        f.gdn_replay_ssm_l = (rssm_l_raw == 32) ? 32 : ((rssm_l_raw == 16) ? 16 : ((rssm_l_raw == 8) ? 8 : 0));
        f.gdn_replay_ssm = !rssm_explicit_off &&
                           (env_flag("STRATA_GDN_REPLAY_SSM", false) || f.gdn_replay_ssm_l > 0);
    }
    {
        const char* s16 = std::getenv("STRATA_GDN_STATE_BF16");
        if (s16 == nullptr || s16[0] == '\0' || (s16[0] == '0' && s16[1] == '\0')) {
            f.gdn_state_bf16 = 0;
        } else if ((s16[0] == '2' && s16[1] == '\0') || std::strcmp(s16, "scaled_fp16") == 0 ||
                   std::strcmp(s16, "sfp16") == 0) {
            f.gdn_state_bf16 = 2;
        } else if ((s16[0] == '1' && s16[1] == '\0') || std::strcmp(s16, "bf16") == 0 ||
                   std::strcmp(s16, "true") == 0 || std::strcmp(s16, "on") == 0) {
            f.gdn_state_bf16 = 1;
        } else {
            f.gdn_state_bf16 = 0;
        }
    }
    f.gdn_cow_fork           = env_flag("STRATA_GDN_COW_FORK", false);
    f.gdn_cow_pool_mib       = env_u64("STRATA_GDN_COW_POOL_MIB", 0);
    f.gdn_dec_fuse_prep      = env_flag("STRATA_GDN_DEC_FUSE_PREP", false);
    f.pf_w8i8_kgrp           = env_int("STRATA_PF_W8I8_KGRP", 0);
    {
        const char* r = std::getenv("STRATA_PF_W8A8_RESERVE_MIB");
        int64_t parsed = 3072ll;
        if (r != nullptr && r[0] != '\0') {
            while (*r == ' ' || *r == '\t') ++r;
            if (*r != '\0') {
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(r, &end, 10);
                if (end != r && errno != ERANGE) {
                    while (*end == ' ' || *end == '\t') ++end;
                    if (*end == '\0' && v >= 0) parsed = static_cast<int64_t>(v);
                }
            }
        }
        f.pf_w8a8_reserve_mib = parsed;
    }
    {
        const int p2p_d = env_int("STRATA_PF_P2P_DIRECT", 0);
        f.pf_p2p_direct = (p2p_d == 2) ? 2 : ((p2p_d == 1) ? 1 : 0);
        const int to_ms = env_int("STRATA_BAR1_P2P_SEM_TIMEOUT_MS", 5000);
        f.bar1_p2p_sem_timeout_ms = (to_ms <= 0) ? 5000 : std::clamp<int64_t>(to_ms, 10, 60000);
    }
    f.pf_async_ckpt          = env_flag("STRATA_PF_ASYNC_CKPT", false);

    f.ple_hugepage_ram       = env_flag("STRATA_PLE_HUGEPAGE_RAM", false);
    f.ple_gather_pool        = env_flag("STRATA_PLE_GATHER_POOL", false);
    f.ple_postops_fast       = env_alias_bool3(
        env_var("STRATA_PLE_POSTOPS_COALESCED_24CTA"),
        env_var("STRATA_PLE_POSTOPS_FAST"),
        env_var("STRATA_QWEN4_PLE_POSTOPS_FAST"),
        false);
    f.ple_history_rewind     = env_flag("STRATA_PLE_HISTORY_REWIND", false);
    f.ple_vram_cache_mib     = env_u64("STRATA_PLE_VRAM_CACHE_MIB", 0);
    f.ple_vram_per_gpu_mib   = env_u64("STRATA_PLE_VRAM_PER_GPU_MIB", 0);
    {
        const char* pgl = std::getenv("STRATA_PLE_VRAM_PER_GPU_MIB_LIST");
        f.ple_vram_per_gpu_mib_list = (pgl != nullptr && pgl[0] != '\0') ? std::string(pgl) : std::string();
    }
    f.ple_vram_reserve_mib   = env_u64("STRATA_PLE_VRAM_RESERVE_MIB", 0);
    f.ple_vram_distributed   = env_flag("STRATA_PLE_VRAM_DISTRIBUTED", true);
    f.ple_early_stage        = env_flag("STRATA_PLE_EARLY_STAGE", false);

    f.lora_static_merge_q8   = env_flag("STRATA_LORA_STATIC_MERGE_Q8", true);
    f.lora_fast_bf16         = env_flag("STRATA_LORA_FAST_BF16", true);
    f.lora_promote_q8        = env_flag("STRATA_LORA_PROMOTE_Q8", true);

    f.nvme_persist           = env_flag("STRATA_NVME_PERSIST", false);
    f.nvme_delta_v3          = env_flag("STRATA_NVME_DELTA_V3", false);
    f.nvme_delta_v2          = env_flag("STRATA_NVME_DELTA_V2", false) || f.nvme_delta_v3;
    f.shared_kv_batch_prep   = env_flag("STRATA_SHARED_KV_BATCH_PREP", false);
    f.shared_kv_prefix_epoch = env_flag("STRATA_SHARED_KV_PREFIX_EPOCH", false);
    f.kv_radix_cow           = env_flag("STRATA_KV_RADIX_COW", false);
    f.merkle_cursor          = env_flag("STRATA_MERKLE_CURSOR", false);
    f.async_park_worker      = env_flag("STRATA_PARK_SLOT_ASYNC", false);
    f.kv_gdn_lookahead_prefetch = env_flag("STRATA_KV_GDN_LOOKAHEAD_PREFETCH", false);
    {
        const uint64_t smib = env_u64("STRATA_KV_PREFETCH_STAGING_MIB", 64ull);
        f.kv_prefetch_staging_mib = std::clamp<uint64_t>(smib > 0 ? smib : 64ull, 4ull, 512ull);
        const uint64_t rmib = env_u64("STRATA_KV_PREFETCH_PINNED_RING_MIB", 16ull);
        f.kv_prefetch_pinned_ring_mib = std::clamp<uint64_t>(rmib > 0 ? rmib : 16ull, 4ull, 32ull);
        f.kv_prefetch_recency_blocks = std::clamp(env_int("STRATA_KV_PREFETCH_RECENCY_BLOCKS", 16), 0, 128);
    }
    f.kv_turboquant          = std::clamp(env_int("STRATA_KV_TURBOQUANT", 0), 0, 6);

    f.qsa_idx_fp8            = env_flag("STRATA_QSA_IDX_FP8", false);  // deprecated 1-release compatibility no-op
    f.qsa_indexer_tc         = std::clamp(env_int("STRATA_QSA_INDEXER_TC", 0), 0, 4);
    f.qsa_indexer_tc_zeroshadow = env_alias_mode(env_var("STRATA_QSA_INDEXER_TC_INPLACE"), env_var("STRATA_QSA_INDEXER_TC_ZEROSHADOW"), 0, 2);
    f.qsa_zs_pf_tiled        = env_alias_bool(env_var("STRATA_QSA_INPLACE_PF_TILED"), env_var("STRATA_QSA_ZS_PF_TILED"), false);
    f.qsa_topk_gvr           = env_flag("STRATA_QSA_TOPK_GVR", false);
    f.hc_wide_fused          = env_flag("STRATA_HC_WIDE_FUSED", false);
    f.shm_token_ring         = env_flag("STRATA_SHM_TOKEN_RING", false);
    f.ruling4_filter         = env_alias_bool(env_var("STRATA_AGX_ARCH_DEFAULTS_FILTER"), env_var("STRATA_AGX_RULING4"), false);

    f.vision_shm_ipc         = env_flag("STRATA_VISION_SHM_IPC", false);
    f.vision_cuda_ipc        = env_flag("STRATA_VISION_CUDA_IPC", false);
    f.vision_shm_full_crc    = env_flag("STRATA_VISION_SHM_FULL_CRC", false);

    f.vram_integrity_canary  = env_flag("STRATA_VRAM_INTEGRITY_CANARY", false);
    f.vram_canary_interval_s = std::clamp(env_int("STRATA_VRAM_CANARY_INTERVAL_S", 90), 1, 86400);
    {
        const char* rp = std::getenv("STRATA_VRAM_CORRUPTION_REPORT_PATH");
        f.vram_corruption_report_path = (rp != nullptr && rp[0] != '\0') ? std::string(rp)
                                                                          : std::string("/run/strata-vram-corruption.json");
    }

    f.park_per_device_ring       = env_flag("STRATA_PARK_PER_DEVICE_RING", false);
    if (const char* m = std::getenv("STRATA_PARK_RING_MIB_BY_DEV"); m != nullptr && m[0] != '\0') {
        f.park_ring_mib_by_dev = std::string(m);
    }
    if (const char* fl = std::getenv("STRATA_PARK_RING_FLOOR_MIB_BY_DEV"); fl != nullptr && fl[0] != '\0') {
        f.park_ring_floor_mib_by_dev = std::string(fl);
    }
    f.contig_snapshot_image_keys = env_flag("STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS", false);
    f.ratio_of_sums_governor     = env_flag("STRATA_RATIO_OF_SUMS_GOVERNOR", false);
    f.burst_edit                 = env_flag("STRATA_BURST_EDIT", false);
    f.mtp_24_sparse            = std::clamp(env_int("STRATA_MTP_24_SPARSE", 0), 0, 5);
    {
        const char* cp = std::getenv("STRATA_MTP_24_CALIB_PATH");
        if (cp != nullptr && cp[0] != '\0') {
            f.mtp_24_calib_path = std::string(cp);
        }
    }
    f.qsa_coarse_s4            = std::clamp(env_int("STRATA_QSA_COARSE_S4", 0), 0, 2);
    f.qsa_coarse_s4_oversample = std::clamp(env_int("STRATA_QSA_COARSE_S4_OVERSAMPLE", 4), 2, 8);
    f.vit_fp8_tc               = std::clamp(env_int("STRATA_VIT_FP8_TC", 0), 0, 3);
    f.vit_fp8_protect_ends            = std::clamp(env_int("STRATA_VIT_FP8_PROTECT_ENDS", 0), 0, 3);
    f.base2_ex2_sfu            = env_flag("STRATA_BASE2_EX2_SFU", false);
    f.const_ldc_lut            = env_flag("STRATA_CONST_LDC_LUT", false);
    f.short_mma_ovlp_mode      = env_alias_bool(env_var("STRATA_MOE_SHORT_MMA_OVLP_MODE"), env_var("STRATA_VULCAN_TRIPLE_PIPE"), false);
    f.l2_persist_split         = env_alias_bool(env_var("STRATA_L2_PERSIST_SPLIT"), env_var("STRATA_VULCAN_L2_PERSIST"), false);
    f.l2_persist_split_mib     = std::clamp(env_alias_int(env_var("STRATA_L2_PERSIST_SPLIT_MIB"), env_var("STRATA_VULCAN_L2_PERSIST_MIB"), 0), 0, 54);
    f.vision_tex_hw            = env_flag("STRATA_VISION_TEX_HW", false);
    f.dma_ce                   = env_alias_bool(env_var("STRATA_VISION_DMA_CE"), env_var("STRATA_VULCAN_DMA_CE"), false);
    f.dma_ce_min_kib           = std::clamp(env_alias_int(env_var("STRATA_VISION_DMA_CE_MIN_KIB"), env_var("STRATA_VULCAN_DMA_CE_MIN_KIB"), 64), 16, 4096);

    f.shm_grammar_mask                = env_flag("STRATA_SHM_GRAMMAR_MASK", false);
    f.shm_grammar_mask_max_slots      = std::clamp(env_int("STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS", 64), 1, 64);
    f.shm_grammar_mask_max_rows       = std::clamp(env_int("STRATA_SHM_GRAMMAR_MASK_MAX_ROWS", 8), 1, 32);
    f.shm_grammar_mask_threads        = std::clamp(env_int("STRATA_SHM_GRAMMAR_MASK_THREADS", 0), 0, 32);

    f.pf_mhc_rmsnorm_reorder          = env_flag("STRATA_PF_MHC_RMSNORM_REORDER", false);
    f.gdn_y_f16_norm_i8               = env_flag("STRATA_GDN_Y_F16_NORM_I8", false);
    f.pf_producer_epilogue_i8         = env_flag("STRATA_PF_PRODUCER_EPILOGUE_I8", false);
    f.qsa_dec_q4_vec128               = env_flag("STRATA_QSA_DEC_Q4_VEC128", false);
    f.qsa_worksteal_t32               = env_flag("STRATA_QSA_WORKSTEAL_T32", false);
    f.qsa_fuse_post_qkv               = env_flag("STRATA_QSA_FUSE_POST_QKV", false);
    f.gdn_groups_w64_cs               = env_flag("STRATA_GDN_GROUPS_W64_CS", false);
    f.hc_soa128_wide                  = env_flag("STRATA_HC_SOA128_WIDE", false);
    f.bf16_hmma_wide                  = env_flag("STRATA_BF16_HMMA_WIDE", false);
    f.fuse_commit_mega                = env_flag("STRATA_FUSE_COMMIT_MEGA", false);

    f.badmit_subcohort_stream         = env_flag("STRATA_BADMIT_SUBCOHORT_STREAM", false);
    f.badmit_subcohort_size           = std::clamp(env_int("STRATA_BADMIT_SUBCOHORT_SIZE", 8), 1, 64);
    f.slot_read_cold_nodrain          = env_flag("STRATA_SLOT_READ_COLD_NODRAIN", false);
    f.badmit_mtp_ring_async           = env_flag("STRATA_BADMIT_MTP_RING_ASYNC", false);
    f.contig_snapshot_mtp             = env_flag("STRATA_CONTIG_SNAPSHOT_MTP", false);
    f.bgeni_binary_ipc                = env_alias_bool(env_var("STRATA_VISION_IPC_BINARY"), env_var("STRATA_BGENI_BINARY_IPC"), false);
    f.badmit_vision_pack              = env_flag("STRATA_BADMIT_VISION_PACK", false);
    f.badmit_vision_pack_max          = std::clamp(env_int("STRATA_BADMIT_VISION_PACK_MAX", 4), 1, 16);

    f.gdn_tc_fp16_cross               = env_flag("STRATA_GDN_TC_FP16_CROSS", false);
    f.gdn_tc_base2_ex2                = env_flag("STRATA_GDN_TC_BASE2_EX2", false);
    f.l2_mtp_dense_pin                = env_flag("STRATA_L2_MTP_DENSE_PIN", false);
    f.pf_p2p_pieced_dma_ce            = env_flag("STRATA_PF_P2P_PIECED_DMA_CE", false);
    f.vit_cuda_graph                  = env_flag("STRATA_VIT_CUDA_GRAPH", false);
    f.vision_zero_copy_out            = env_flag("STRATA_VISION_ZERO_COPY_OUT", false);
    f.vision_pipeline_depth           = std::clamp(env_int("STRATA_VISION_PIPELINE_DEPTH", 1), 1, 2);

    f.park_async_pipeline             = env_flag("STRATA_PARK_ASYNC_PIPELINE", false);
    f.park_spill_queue_depth          = std::clamp(env_int("STRATA_PARK_SPILL_QUEUE_DEPTH", 4), 1, 16);
    f.park_host_slab_mib              = std::min<uint64_t>(env_u64("STRATA_PARK_HOST_SLAB_MIB", 0), 65536ULL);
    f.park_host_nt_copy               = env_flag("STRATA_PARK_HOST_NT_COPY", false);
    f.park_cold_spill_defer           = env_flag("STRATA_PARK_COLD_SPILL_DEFER", false);
    return f;
}

std::mutex g_env_mu;
EnvFlags g_env{};
std::atomic<bool> g_env_inited{false};

}  // namespace

const EnvFlags& env() noexcept {
    if (!g_env_inited.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_env_mu);
        if (!g_env_inited.load(std::memory_order_relaxed)) {
            g_env = load_env_flags();
            g_env_inited.store(true, std::memory_order_release);
        }
    }
    return g_env;
}

void reset_env_for_tests() noexcept {
    std::lock_guard<std::mutex> lk(g_env_mu);
    g_env = load_env_flags();
    g_env_inited.store(true, std::memory_order_release);
}

void filter_nv_defaults(std::vector<std::pair<std::string, std::string>>& t, int major, int minor) {
    if (!env().ruling4_filter) return;
    if (major == 8 && minor == 9) {
        // Arch defaults filter (sm_89): keep unset defaults clean so explicit serve recipes govern switches.
        t.clear();
        return;
    }
    if (major == 8 && minor == 6) {
        t.erase(std::remove_if(t.begin(), t.end(), [](const auto& kv) {
                    return kv.first == "STRATA_GU_SWIGLU";
                }),
                t.end());
    }
}

// =================================================================================================
// Marlin Pre-Swizzled MoE Runtime State & Device Slot Registry (single instance in strata_core)
// =================================================================================================

namespace {

struct MarlinDeviceSlots {
    uintptr_t base = 0u;
    uintptr_t end = 0u;
    std::vector<std::pair<uintptr_t, int16_t>> sorted_slots;
};

// Wait-free read-mostly publication for Marlin runtime registry:
// Hot decode/prefill readers perform a single acquire-load on immutable published snapshots with
// ZERO mutexes and ZERO atomic RMW cache-line bouncing. Writers (boot / tests only) allocate a
// new immutable snapshot, publish it via release-store, and retain prior snapshots until process
// exit so concurrent readers never observe UAF and ASan reports 0 leaks.
struct MarlinRuntimeState {
    std::mutex write_mu;
    std::atomic<bool> any_on{false};
    std::atomic<const std::vector<MarlinLayerSpec>*> layers_snap{nullptr};
    std::atomic<const MarlinDeviceSlots*> dev_snaps[64]{};
    std::vector<std::unique_ptr<std::vector<MarlinLayerSpec>>> owned_layers;
    std::vector<std::unique_ptr<MarlinDeviceSlots>> owned_devs;

    ~MarlinRuntimeState() noexcept {
        any_on.store(false, std::memory_order_release);
        layers_snap.store(nullptr, std::memory_order_release);
        for (int d = 0; d < 64; ++d) {
            dev_snaps[d].store(nullptr, std::memory_order_release);
        }
    }
};

MarlinRuntimeState& marlin_state() noexcept {
    static MarlinRuntimeState st;
    return st;
}

}  // namespace

bool marlin_any_on_agx() noexcept {
    return marlin_state().any_on.load(std::memory_order_acquire);
}

bool marlin_layer_on_agx(int64_t layer) noexcept {
    if (!marlin_any_on_agx() || layer < 0) return false;
    const auto* snap = marlin_state().layers_snap.load(std::memory_order_acquire);
    return snap != nullptr && static_cast<size_t>(layer) < snap->size() &&
           (*snap)[static_cast<size_t>(layer)].on;
}

const MarlinLayerSpec& marlin_layer_spec_agx(int64_t layer) noexcept {
    static const MarlinLayerSpec kOff{};
    if (!marlin_any_on_agx() || layer < 0) return kOff;
    const auto* snap = marlin_state().layers_snap.load(std::memory_order_acquire);
    return (snap != nullptr && static_cast<size_t>(layer) < snap->size())
               ? (*snap)[static_cast<size_t>(layer)]
               : kOff;
}

uint64_t marlin_slot_bytes_agx(int64_t layer, uint64_t raw_bytes) noexcept {
    if (!marlin_any_on_agx() || layer < 0) return raw_bytes;
    const auto* snap = marlin_state().layers_snap.load(std::memory_order_acquire);
    if (snap != nullptr && static_cast<size_t>(layer) < snap->size() &&
        (*snap)[static_cast<size_t>(layer)].on) {
        return (*snap)[static_cast<size_t>(layer)].slot_bytes;
    }
    return raw_bytes;
}

void marlin_guard_raw_agx(int64_t layer, const char* where) noexcept {
    if (!marlin_layer_on_agx(layer)) return;
    std::fprintf(stderr,
                 "strata: STRATA_MARLIN_REPACK: sealed Marlin layer %lld reached raw-GGUF path (%s) - aborting\n",
                 static_cast<long long>(layer), (where != nullptr) ? where : "?");
    std::fflush(stderr);
    std::abort();
}

int marlin_lookup_ptr_layer_agx(int dev, const void* ptr) noexcept {
    if (!marlin_any_on_agx() || dev < 0 || dev >= 64 || ptr == nullptr) return -1;
    const auto* d = marlin_state().dev_snaps[dev].load(std::memory_order_acquire);
    if (d == nullptr) return -1;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr < d->base || addr >= d->end || d->sorted_slots.empty()) return -1;
    auto it = std::lower_bound(
        d->sorted_slots.begin(), d->sorted_slots.end(), addr,
        [](const std::pair<uintptr_t, int16_t>& kv, uintptr_t key) { return kv.first < key; });
    if (it != d->sorted_slots.end() && it->first == addr) return static_cast<int>(it->second);
    return -1;
}

void marlin_set_layers_agx(std::vector<MarlinLayerSpec> specs) noexcept {
    try {
        auto& st = marlin_state();
        std::lock_guard<std::mutex> lk(st.write_mu);
        bool any = false;
        for (const auto& s : specs) {
            if (s.on) { any = true; break; }
        }
        auto next = std::make_unique<std::vector<MarlinLayerSpec>>(std::move(specs));
        const auto* raw = next.get();
        st.owned_layers.push_back(std::move(next));
        st.layers_snap.store(raw, std::memory_order_release);
        st.any_on.store(any, std::memory_order_release);
    } catch (...) {
        marlin_state().any_on.store(false, std::memory_order_release);
    }
}

void marlin_register_device_slots_agx(int dev, uintptr_t base, uintptr_t end,
                                      std::vector<std::pair<uintptr_t, int16_t>> sorted_slots) noexcept {
    if (dev < 0 || dev >= 64) return;
    try {
        auto& st = marlin_state();
        std::lock_guard<std::mutex> lk(st.write_mu);
        auto next = std::make_unique<MarlinDeviceSlots>();
        next->base = base;
        next->end = end;
        next->sorted_slots = std::move(sorted_slots);
        const auto* raw = next.get();
        st.owned_devs.push_back(std::move(next));
        st.dev_snaps[dev].store(raw, std::memory_order_release);
    } catch (...) {
    }
}

void marlin_clear_runtime_for_tests_agx() noexcept {
    auto& st = marlin_state();
    std::lock_guard<std::mutex> lk(st.write_mu);
    st.any_on.store(false, std::memory_order_release);
    st.layers_snap.store(nullptr, std::memory_order_release);
    for (int d = 0; d < 64; ++d) {
        st.dev_snaps[d].store(nullptr, std::memory_order_release);
    }
}

}  // namespace strata::agx
