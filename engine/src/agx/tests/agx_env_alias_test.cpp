// src/agx/tests/agx_env_alias_test.cpp - Offline CPU unit test verifying 1-release backward-compatible
// dual-read env aliases across env.cpp, env_prefill.hpp, and moe_kqp_marlin_env.hpp.
//
// For every canonical <-> legacy pair, verifies:
//   1. Unset -> exact default value, 0 deprecation notices.
//   2. Canonical-only -> expected active value, 0 deprecation notices.
//   3. Legacy-only -> identical active value + 1-shot deprecation notice (deduped on reload).
//   4. Canonical + Legacy both set -> canonical wins strictly (including canonical=0 disabling legacy=1).

#include "strata/agx/env.hpp"
#include "strata/agx/env_alias.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

int g_failures = 0;
int g_cases = 0;

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void reset_all() {
    strata::agx::reset_env_alias_warnings_for_tests();
    strata::agx::reset_env_for_tests();
    strata::agx::reset_prefill_env_for_tests();
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
}

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);          \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

template <typename Getter>
void verify_bool_pair(const char* canonical, const char* legacy, Getter get_fn) {
    ++g_cases;
    unset_env_var(canonical);
    unset_env_var(legacy);
    reset_all();
    CHECK(!get_fn(), (std::string(canonical) + " default OFF").c_str());
    CHECK(strata::agx::env_alias_warning_count_for_tests() == 0u, (std::string(canonical) + " default 0 warns").c_str());

    // Canonical only -> ON, 0 warnings
    set_env_var(canonical, "1");
    reset_all();
    CHECK(get_fn(), (std::string(canonical) + " canonical=1").c_str());
    CHECK(strata::agx::env_alias_warning_count_for_tests() == 0u, (std::string(canonical) + " canonical 0 warns").c_str());

    // Legacy only -> ON, 1 warning (deduped on second reload)
    unset_env_var(canonical);
    set_env_var(legacy, "1");
    reset_all();
    CHECK(get_fn(), (std::string(legacy) + " legacy=1").c_str());
    const uint64_t w1 = strata::agx::env_alias_warning_count_for_tests();
    CHECK(w1 >= 1u, (std::string(legacy) + " emits deprecation warning").c_str());
    strata::agx::reset_env_for_tests();
    strata::agx::reset_prefill_env_for_tests();
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
    CHECK(strata::agx::env_alias_warning_count_for_tests() == w1, (std::string(legacy) + " warning deduped").c_str());

    // Canonical=0 strictly overrides legacy=1 (0 warnings)
    set_env_var(canonical, "0");
    reset_all();
    CHECK(!get_fn(), (std::string(canonical) + "=0 overrides " + legacy + "=1").c_str());
    CHECK(strata::agx::env_alias_warning_count_for_tests() == 0u, (std::string(canonical) + " override 0 warns").c_str());

    unset_env_var(canonical);
    unset_env_var(legacy);
    reset_all();
}

template <typename Getter, typename ValT>
void verify_val_pair(const char* canonical, const char* legacy,
                     const char* val_on, ValT expect_on,
                     const char* val_override, ValT expect_override,
                     ValT expect_default, Getter get_fn) {
    ++g_cases;
    unset_env_var(canonical);
    unset_env_var(legacy);
    reset_all();
    CHECK(get_fn() == expect_default, (std::string(canonical) + " default").c_str());

    // Canonical only
    set_env_var(canonical, val_on);
    reset_all();
    CHECK(get_fn() == expect_on, (std::string(canonical) + " canonical active").c_str());
    CHECK(strata::agx::env_alias_warning_count_for_tests() == 0u, (std::string(canonical) + " canonical 0 warns").c_str());

    // Legacy only -> identical value + 1-shot warning
    unset_env_var(canonical);
    set_env_var(legacy, val_on);
    reset_all();
    CHECK(get_fn() == expect_on, (std::string(legacy) + " legacy parity").c_str());
    CHECK(strata::agx::env_alias_warning_count_for_tests() >= 1u, (std::string(legacy) + " legacy warn").c_str());

    // Canonical overrides legacy
    set_env_var(canonical, val_override);
    reset_all();
    CHECK(get_fn() == expect_override, (std::string(canonical) + " overrides " + legacy).c_str());
    CHECK(strata::agx::env_alias_warning_count_for_tests() == 0u, (std::string(canonical) + " override 0 warns").c_str());

    unset_env_var(canonical);
    unset_env_var(legacy);
    reset_all();
}

}  // namespace

int main() {
    using namespace strata::agx;

    // ---- 1. env.cpp dual-read aliases ----
    verify_bool_pair("STRATA_DEC_HANDOFF_BF16", "STRATA_QWEN4_DEC_HANDOFF_BF16", [] { return env().dec_handoff_bf16; });
    verify_bool_pair("STRATA_GRAPH_COALESCE", "STRATA_QWEN4_GRAPH_COALESCE", [] { return env().graph_coalesce; });
    verify_val_pair("STRATA_BATCH_ADMIT_MAX_DELTA", "STRATA_BADMIT_COLD_MAX_DELTA",
                    "4096", 4096, "2048", 2048, 8704, [] { return env().batch_admit_max_delta; });
    verify_val_pair("STRATA_BATCH_ADMIT_MAX_DELTA", "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA",
                    "4096", 4096, "2048", 2048, 8704, [] { return env().batch_admit_max_delta; });
    verify_bool_pair("STRATA_BADMIT_CONC_PREFILL", "STRATA_QWEN4_BADMIT_CONC_PREFILL", [] { return env().badmit_conc_prefill; });
    verify_val_pair("STRATA_BADMIT_COLD_CAP", "STRATA_QWEN4_BADMIT_COLD_CAP",
                    "6", 6, "2", 2, 0, [] { return env().badmit_cold_cap; });
    verify_bool_pair("STRATA_PP4_GROUP_BALANCE", "STRATA_QWEN4_PP4_GROUP_BALANCE", [] { return env().pp4_group_balance; });
    verify_bool_pair("STRATA_PF_MOE_FP16_OUT", "STRATA_PF_E4M3_DM16", [] { return env().pf_dm16_e4m3; });
    verify_bool_pair("STRATA_PLE_POSTOPS_COALESCED_24CTA", "STRATA_PLE_POSTOPS_FAST", [] { return env().ple_postops_fast; });
    verify_bool_pair("STRATA_PLE_POSTOPS_COALESCED_24CTA", "STRATA_QWEN4_PLE_POSTOPS_FAST", [] { return env().ple_postops_fast; });
    verify_val_pair("STRATA_QSA_INDEXER_TC_INPLACE", "STRATA_QSA_INDEXER_TC_ZEROSHADOW",
                    "2", 2, "0", 0, 0, [] { return env().qsa_indexer_tc_zeroshadow; });
    verify_bool_pair("STRATA_QSA_INPLACE_PF_TILED", "STRATA_QSA_ZS_PF_TILED", [] { return env().qsa_zs_pf_tiled; });
    verify_bool_pair("STRATA_AGX_ARCH_DEFAULTS_FILTER", "STRATA_AGX_RULING4", [] { return env().ruling4_filter; });
    verify_bool_pair("STRATA_MOE_SHORT_MMA_OVLP_MODE", "STRATA_VULCAN_TRIPLE_PIPE", [] { return env().short_mma_ovlp_mode; });
    verify_bool_pair("STRATA_L2_PERSIST_SPLIT", "STRATA_VULCAN_L2_PERSIST", [] { return env().l2_persist_split; });
    verify_val_pair("STRATA_L2_PERSIST_SPLIT_MIB", "STRATA_VULCAN_L2_PERSIST_MIB",
                    "24", 24, "12", 12, 0, [] { return env().l2_persist_split_mib; });
    verify_bool_pair("STRATA_VISION_DMA_CE", "STRATA_VULCAN_DMA_CE", [] { return env().dma_ce; });
    verify_val_pair("STRATA_VISION_DMA_CE_MIN_KIB", "STRATA_VULCAN_DMA_CE_MIN_KIB",
                    "128", 128, "32", 32, 64, [] { return env().dma_ce_min_kib; });
    verify_bool_pair("STRATA_VISION_IPC_BINARY", "STRATA_BGENI_BINARY_IPC", [] { return env().bgeni_binary_ipc; });

    // ---- 2. env_prefill.hpp dual-read aliases ----
    verify_val_pair("STRATA_L2_PERSIST_GUARD_MIB", "STRATA_SM86_L2_PERSIST_MIB",
                    "2.5", int64_t{2560}, "1.5", int64_t{1536}, int64_t{0},
                    [] { return prefill_env().sm86_l2_persist_kib; });
    verify_bool_pair("STRATA_L2_EVICT_FIRST", "STRATA_SM86_L2_EVICT_FIRST", [] { return prefill_env().sm86_l2_evict_first; });
    verify_bool_pair("STRATA_L2_EVICT_FIRST", "STRATA_MOE_RO_EVICT_FIRST", [] { return prefill_env().sm86_l2_evict_first; });
    verify_bool_pair("STRATA_ROUTER_BATCHED_256X8", "STRATA_SM86_ROUTER_BATCHED", [] { return prefill_env().sm86_router_batched; });
    verify_val_pair("STRATA_CUDA_GREEN_CTX", "STRATA_SM86_GREEN_CTX",
                    "70,12", std::string("70,12"), "96,32", std::string("96,32"), std::string(""),
                    [] { return std::string(prefill_env().sm86_green_ctx); });
    verify_val_pair("STRATA_MOE_W64_EXACT_4CTA", "STRATA_SM86_W64_EXACT_4CTA",
                    "2", 2, "0", 0, 0, [] { return prefill_env().sm86_w64_exact_4cta; });
    verify_val_pair("STRATA_PF_HANDOFF_WC", "STRATA_SM86_PF_HANDOFF_WC",
                    "3", 3, "1", 1, 0, [] { return prefill_env().sm86_pf_handoff_wc; });
    verify_bool_pair("STRATA_MOE_W64_PIPE_OVERLAP", "STRATA_MOE_W64_TRIPLE_PIPE", [] { return prefill_env().moe_w64_triple_pipe; });
    verify_bool_pair("STRATA_WDDM_LOCKFREE_DEC_HANDOFF", "STRATA_SM86_WDDM_LOCKFREE_DEC", [] { return prefill_env().sm86_wddm_lockfree_dec; });
    verify_bool_pair("STRATA_AMPERE_TILE_SPEC", "STRATA_SM86_TILE_SPEC", [] { return prefill_env().sm86_tile_spec; });
    verify_val_pair("STRATA_PF_QSA_Q4_TC_MODE", "STRATA_PF_QSA_Q4_V3",
                    "3", 3, "1", 1, 0, [] { return prefill_env().pf_qsa_q4_v3; });
    verify_bool_pair("STRATA_QSA_INPLACE_PF_FUSED_TOPK", "STRATA_QSA_ZS_PF_FUSED_TOPK", [] { return prefill_env().qsa_zs_pf_fused_topk; });
    verify_bool_pair("STRATA_QSA_INPLACE_PF_U16", "STRATA_QSA_ZS_PF_U16", [] { return prefill_env().qsa_zs_pf_u16; });
    verify_val_pair("STRATA_PF_MOE_FP16_OUT_MIN_T", "STRATA_PF_DM16_MIN_T",
                    "128", int64_t{128}, "512", int64_t{512}, int64_t{256},
                    [] { return prefill_env().pf_dm16_min_t; });

    // ---- 3. moe_kqp_marlin_env.hpp dual-read aliases ----
    verify_val_pair("STRATA_SHARED_EXPERT_MAX_N", "STRATA_SH9_MAX_N",
                    "16", 16, "8", 8, 0, [] { return moe_kqp_marlin_env().sh9_max_n; });
    verify_bool_pair("STRATA_SHARED_EXPERT_ADA_ALL", "STRATA_SH9_ADA_ALL", [] { return moe_kqp_marlin_env().sh9_ada_all; });
    verify_val_pair("STRATA_PF_MOE_I8TC_MODE", "STRATA_PF_MOE_KSCALAR_V3",
                    "3", 3, "1", 1, 0, [] { return moe_kqp_marlin_env().pf_moe_kscalar_v3_mode; });
    // Dedicated check for legacy boolean STRATA_PF_MOE_KSCALAR_V4=1 -> mode 3, overridden by canonical STRATA_PF_MOE_I8TC_MODE
    {
        ++g_cases;
        unset_env_var("STRATA_PF_MOE_I8TC_MODE");
        unset_env_var("STRATA_PF_MOE_KSCALAR_V3");
        set_env_var("STRATA_PF_MOE_KSCALAR_V4", "1");
        reset_all();
        CHECK(moe_kqp_marlin_env().pf_moe_kscalar_v3_mode == 3, "STRATA_PF_MOE_KSCALAR_V4=1 maps to mode 3");
        CHECK(env_alias_warning_count_for_tests() >= 1u, "STRATA_PF_MOE_KSCALAR_V4 emits deprecation notice");
        set_env_var("STRATA_PF_MOE_I8TC_MODE", "0");
        reset_all();
        CHECK(moe_kqp_marlin_env().pf_moe_kscalar_v3_mode == 0, "STRATA_PF_MOE_I8TC_MODE=0 overrides KSCALAR_V4=1");
        CHECK(env_alias_warning_count_for_tests() == 0u, "STRATA_PF_MOE_I8TC_MODE override emits 0 warnings");
        unset_env_var("STRATA_PF_MOE_I8TC_MODE");
        unset_env_var("STRATA_PF_MOE_KSCALAR_V4");
        reset_all();
    }
    verify_val_pair("STRATA_SHARED_EXPERT_Q8TC_W32", "STRATA_MOE_SH9_W32",
                    "2", 2, "0", 0, 0, [] { return moe_kqp_marlin_env().moe_sh9_w32; });
    verify_bool_pair("STRATA_PF_MOE_I8TC_BN128", "STRATA_PF_MOE_KSCALAR_V3_BN128", [] { return moe_kqp_marlin_env().pf_moe_kscalar_v3_bn128; });

    // Dedicated checks for single-char bool tokens (t/T/y/Y/f/F/n/N) and STRATA_L2_EVICT_FIRST -> moe_ro_evict_first
    {
        ++g_cases;
        for (const char* tok : {"t", "T", "y", "Y"}) {
            set_env_var("STRATA_L2_EVICT_FIRST", tok);
            unset_env_var("STRATA_MOE_RO_EVICT_FIRST");
            reset_all();
            CHECK(moe_kqp_marlin_env().moe_ro_evict_first, "STRATA_L2_EVICT_FIRST single-char truthy token");
            CHECK(env_alias_mode(env_var("STRATA_MOE_SH9_W32_UNUSED"), env_var("STRATA_L2_EVICT_FIRST"), 0, 2) == 1,
                  "env_alias_mode single-char truthy token");
        }
        for (const char* tok : {"f", "F", "n", "N"}) {
            set_env_var("STRATA_L2_EVICT_FIRST", tok);
            unset_env_var("STRATA_MOE_RO_EVICT_FIRST");
            reset_all();
            CHECK(!moe_kqp_marlin_env().moe_ro_evict_first, "STRATA_L2_EVICT_FIRST single-char falsy token");
            CHECK(env_alias_mode(env_var("STRATA_MOE_SH9_W32_UNUSED"), env_var("STRATA_L2_EVICT_FIRST"), 0, 2) == 0,
                  "env_alias_mode single-char falsy token");
        }
        set_env_var("STRATA_L2_EVICT_FIRST", "0");
        set_env_var("STRATA_MOE_RO_EVICT_FIRST", "1");
        reset_all();
        CHECK(!moe_kqp_marlin_env().moe_ro_evict_first, "STRATA_L2_EVICT_FIRST=0 overrides STRATA_MOE_RO_EVICT_FIRST=1");
        unset_env_var("STRATA_MOE_RO_EVICT_FIRST");
        unset_env_var("STRATA_L2_EVICT_FIRST");
        reset_all();
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "[FAIL] agx_env_alias_test: %d failure(s) across %d alias pairs\n", g_failures, g_cases);
        return 1;
    }
    std::printf("[PASS] agx_env_alias_test: all %d canonical <-> legacy dual-read alias pairs verified (0 failures)\n", g_cases);
    return 0;
}
