// src/agx/env.cpp - Centralized Strata-AGX environment parsing and Ruling 4 default filter.
#include "strata/agx/env.hpp"

#include "strata/core/emulate.hpp"
#include "strata/core/q4_opt.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace strata::agx {

namespace {

bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

AgxFlags read_flags() {
    AgxFlags f;
    f.allow_upstream_nv_defaults = env_flag_on("STRATA_ALLOW_UPSTREAM_NV_DEFAULTS");
    f.e4m3_async_dm16 = env_flag_on("STRATA_E4M3_ASYNC_DM16");
    f.gdn_kgrp128 = env_flag_on("STRATA_GDN_KGRP128");
    f.gdn_bf16out = env_flag_on("STRATA_GDN_BF16OUT");
    f.shexp_imma = env_flag_on("STRATA_SHEXP_IMMA");
    f.hc_vec128_write = env_flag_on("STRATA_HC_VEC128_WRITE");
    f.lora_static = env_flag_on("STRATA_LORA_STATIC");
    f.ple_vram_cache = env_flag_on("STRATA_PLE_VRAM_CACHE");
    f.ple_postops_fast = env_flag_on("STRATA_QWEN4_PLE_POSTOPS_FAST");
    f.topk64_zero_dram = env_flag_on("STRATA_TOPK64_ZERO_DRAM");
    f.dist_topk = env_flag_on("STRATA_DIST_TOPK");
    f.q4_imma_v4 = env_flag_on("STRATA_Q4_IMMA_V4");
    f.tp_score1_i8 = env_flag_on("STRATA_TP_SCORE1_I8");
    f.boot_weight_crc = env_flag_on("STRATA_BOOT_WEIGHT_CRC");
    f.soa128_hc = env_flag_on("STRATA_SOA128_HC");
    f.shared_kv_batch_prep = env_flag_on("STRATA_SHARED_KV_BATCH_PREP");
    f.nvme_delta_v2 = env_flag_on("STRATA_NVME_DELTA_V2");
    f.merkle_cursor = env_flag_on("STRATA_MERKLE_CURSOR");
    f.mtp_group_dist = env_flag_on("STRATA_MTP_GROUP_DIST");
    f.badmit_single_gpu_guard = env_flag_on("STRATA_BADMIT_SINGLE_GPU_GUARD");
    return f;
}

AgxFlags& mutable_flags() {
    static AgxFlags cached = read_flags();
    return cached;
}

bool is_ruling4_rejected(const std::pair<std::string, std::string>& kv, int cc) {
    if (cc != 89 && cc != 86) return false;
    if (kv.first == "STRATA_NV8211" && kv.second == "1") return true;
    if (kv.first == "STRATA_GU_SWIGLU" && kv.second == "1") return true;
    if (kv.first == "STRATA_EXP_MODE" && kv.second == "8") return true;
    if (kv.first == "STRATA_SIDE_MIXER" && kv.second == "2") return true;
    // BUG-6 (Ruling 4 exactness): block non-exact upstream sm_86/sm_89 defaults unless user opts in.
    // (User-set env vars bypass nv_defaults completely; this only strips auto-injected defaults.)
    if (kv.first == "STRATA_PF_GEMM_W8A8" && kv.second == "1") return true;
    if (kv.first == "STRATA_DQ_FAST" && kv.second == "1") return true;
    if (kv.first == "STRATA_PA_I8_TR" && kv.second == "1") return true;
    if (kv.first == "STRATA_DEQUANT_SIDE" && kv.second == "1") return true;
    if (kv.first == "STRATA_ATTN_DAILY" && kv.second == "1") return true;
    if (kv.first == "STRATA_GR_UP75" && kv.second == "1") return true;
    if (kv.first == "STRATA_HC_BF16TC" && kv.second == "1") return true;
    if (kv.first == "STRATA_K256_CPASYNC" && kv.second == "1") return true;
    if (cc == 86) {
        if (kv.first == "STRATA_Q8_V70" && kv.second == "1") return true;
        if (kv.first == "STRATA_MMVQ_IL_86Q" && kv.second == "1") return true;
        if (kv.first == "STRATA_UC_SWZ" && kv.second == "1") return true;
        if (kv.first == "STRATA_ATTN_PF" && kv.second == "1") return true;
        if (kv.first == "STRATA_PF_FUSE_GATE_ATTN" && kv.second == "1") return true;
        if (kv.first == "STRATA_QWEN4_QSA_PA_IMMA" && kv.second == "1") return true;
    }
    if (cc == 89) {
        if (kv.first == "STRATA_AD102_QSA" && kv.second == "1") return true;
        if (kv.first == "STRATA_AD102_OPT" && kv.second == "1") return true;
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            if (kv.first == "STRATA_VHEAD_BITPLANE" && kv.second == "1") return true;
            if (kv.first == "STRATA_B6_MMVQ_ROWS" && kv.second == "1") return true;
            if (kv.first == "STRATA_Q80_ROWS1" && kv.second == "1") return true;
        }
#endif
    }
    return false;
}

}  // namespace

const AgxFlags& flags() { return mutable_flags(); }

const AgxFlags& reload_flags_for_test() {
    mutable_flags() = read_flags();
    return mutable_flags();
}

void filter_nv_defaults(std::vector<std::pair<std::string, std::string>>& out, int major, int minor) {
    if (flags().allow_upstream_nv_defaults) return;
    const int cc = strata::cc_of(major, minor);
    if (cc != 89 && cc != 86) return;
    out.erase(std::remove_if(out.begin(), out.end(),
                             [cc](const auto& kv) { return is_ruling4_rejected(kv, cc); }),
              out.end());
}

}  // namespace strata::agx
