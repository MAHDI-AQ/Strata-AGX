// src/agx/tests/agx_trunk_opt_guards_cpu_test.cpp - Standalone CPU unit tests for opt-in trunk
// kernel environment flags, parameter bank sizing, and stage-local descriptor invariants.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_env_defaults_and_toggles() {
    const char* const kFlags[] = {
        "STRATA_PF_MHC_RMSNORM_REORDER",
        "STRATA_GDN_Y_F16_NORM_I8",
        "STRATA_PF_PRODUCER_EPILOGUE_I8",
        "STRATA_QSA_DEC_Q4_VEC128",
        "STRATA_QSA_WORKSTEAL_T32",
        "STRATA_QSA_FUSE_POST_QKV",
        "STRATA_GDN_GROUPS_W64_CS",
        "STRATA_HC_SOA128_WIDE",
        "STRATA_FUSE_COMMIT_MEGA",
    };
    for (const char* f : kFlags) set_env_var(f, nullptr);
    strata::agx::reset_env_for_tests();
    const auto& d = strata::agx::env();
    check_true(!d.pf_mhc_rmsnorm_reorder, "STRATA_PF_MHC_RMSNORM_REORDER defaults OFF");
    check_true(!d.gdn_y_f16_norm_i8, "STRATA_GDN_Y_F16_NORM_I8 defaults OFF");
    check_true(!d.pf_producer_epilogue_i8, "STRATA_PF_PRODUCER_EPILOGUE_I8 defaults OFF");
    check_true(!d.qsa_dec_q4_vec128, "STRATA_QSA_DEC_Q4_VEC128 defaults OFF");
    check_true(!d.qsa_worksteal_t32, "STRATA_QSA_WORKSTEAL_T32 defaults OFF");
    check_true(!d.qsa_fuse_post_qkv, "STRATA_QSA_FUSE_POST_QKV defaults OFF");
    check_true(!d.gdn_groups_w64_cs, "STRATA_GDN_GROUPS_W64_CS defaults OFF");
    check_true(!d.hc_soa128_wide, "STRATA_HC_SOA128_WIDE defaults OFF");
    check_true(!d.fuse_commit_mega, "STRATA_FUSE_COMMIT_MEGA defaults OFF");

    for (const char* f : kFlags) set_env_var(f, "1");
    strata::agx::reset_env_for_tests();
    const auto& on = strata::agx::env();
    check_true(on.pf_mhc_rmsnorm_reorder, "STRATA_PF_MHC_RMSNORM_REORDER enables on =1");
    check_true(on.gdn_y_f16_norm_i8, "STRATA_GDN_Y_F16_NORM_I8 enables on =1");
    check_true(on.pf_producer_epilogue_i8, "STRATA_PF_PRODUCER_EPILOGUE_I8 enables on =1");
    check_true(on.qsa_dec_q4_vec128, "STRATA_QSA_DEC_Q4_VEC128 enables on =1");
    check_true(on.qsa_worksteal_t32, "STRATA_QSA_WORKSTEAL_T32 enables on =1");
    check_true(on.qsa_fuse_post_qkv, "STRATA_QSA_FUSE_POST_QKV enables on =1");
    check_true(on.gdn_groups_w64_cs, "STRATA_GDN_GROUPS_W64_CS enables on =1");
    check_true(on.hc_soa128_wide, "STRATA_HC_SOA128_WIDE enables on =1");
    check_true(on.fuse_commit_mega, "STRATA_FUSE_COMMIT_MEGA enables on =1");

    for (const char* f : kFlags) set_env_var(f, nullptr);
    strata::agx::reset_env_for_tests();
}

void test_commit_mega_param_layout() {
    using strata::agx::cuda::CommitMegaParamAgx;
    using strata::agx::cuda::CommitMegaQsaEntry;
    using strata::agx::cuda::CommitMegaRunDesc;

    check_true(sizeof(CommitMegaParamAgx) <= 3840u, "CommitMegaParamAgx fits CUDA constant param bank");
    check_true(alignof(CommitMegaParamAgx) >= 16u, "CommitMegaParamAgx is 16-byte aligned");
    check_true(sizeof(CommitMegaRunDesc) <= 64u, "CommitMegaRunDesc stays compact");
    check_true(sizeof(CommitMegaQsaEntry) <= 64u, "CommitMegaQsaEntry stays compact");

    CommitMegaParamAgx p{};
    check_true(p.n_runs == 0 && p.n_gdn == 0 && p.n_qsa == 0 && p.n_qsa_entries == 0,
               "CommitMegaParamAgx zero-initializes counts");
    check_true(p.mirror_commit == 1, "CommitMegaParamAgx defaults mirror_commit=1");
    check_true(p.rope_freq_scale == 1.0f && p.rope_attn_factor == 1.0f,
               "CommitMegaParamAgx initializes identity RoPE scaling");
}

}  // namespace

int main() {
    test_env_defaults_and_toggles();
    test_commit_mega_param_layout();
    if (g_failures != 0) {
        std::fprintf(stderr, "agx_trunk_opt_guards_cpu_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("agx_trunk_opt_guards_cpu_test: PASS (sizeof CommitMegaParamAgx = %zu B)\n",
                sizeof(strata::agx::cuda::CommitMegaParamAgx));
    return 0;
}
