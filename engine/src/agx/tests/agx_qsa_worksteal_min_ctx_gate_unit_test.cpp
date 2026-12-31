// src/agx/tests/agx_qsa_worksteal_min_ctx_gate_unit_test.cpp
// Pure C++20 offline unit test for QSA Split-KV worksteal streamed-only & min-context gating,
// VerifierQsaGateEpilogueScope resident fused-epilogue retention, and 1-bit `ws_long`
// graph-key isolation across SingleSlotGraphKey, standard bkey, graph_collapse, and IKNS.

#define STRATA_AGX_EXT 1

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/program/batch_direct_slot.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

// Mirror of Verifier::bkey() + verifier_collapse_bkey_agx() across stock, graph_collapse,
// DCDW, IKNS, and Flash16 to verify 1-bit ws_long ('WSLG') separation across all modes.
std::vector<int> build_bkey_like_verifier(int hbase, const std::vector<int>& rows, bool ar_off,
                                          bool has_handoff, bool deferred, bool ikns_active,
                                          bool ikns_keep_rows, bool dc_direct_write,
                                          bool graph_collapse, bool flash_step, bool ws_long) {
    std::vector<int> key;
    key.push_back(hbase);
    for (int r : rows) key.push_back(r);
    key.push_back(ar_off ? 1 : 0);
    if (ws_long) key.push_back(strata::agx::kQsaWorkstealLongBkeyTag);

    const int S = static_cast<int>(rows.size());
    constexpr int kFlash16Tag = 0x464C3136;  // 'FL16'
    if (deferred && ikns_active) {
        const int hbase_v = key[0];
        std::vector<int> tail;
        const size_t base_len = static_cast<size_t>(S) + 2u;
        if (key.size() > base_len) {
            tail.assign(key.begin() + static_cast<ptrdiff_t>(base_len), key.end());
        }
        key.clear();
        key.push_back(hbase_v);
        key.push_back(S);
        key.push_back(ikns_keep_rows ? 1 : 0);
        key.push_back(ar_off ? 1 : 0);
        key.push_back(0x494B4E53);  // 'IKNS'
        for (int v : tail) key.push_back(v);
        if (dc_direct_write) key.push_back(0x44434457);  // 'DCDW'
        if (flash_step) key.push_back(kFlash16Tag);
        return key;
    }
    if (deferred && dc_direct_write) {
        key.push_back(0x44434457);  // 'DCDW'
    }
    if (flash_step) key.push_back(kFlash16Tag);
    if (!graph_collapse) return key;
    if (!has_handoff && !deferred) key[0] = 0;
    return key;
}

void test_env_defaults_and_parsing() {
    using namespace strata::agx;
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", nullptr);
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY", nullptr);
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX", nullptr);
    reset_env_for_tests();

    check(!env().qsa_splitkv_worksteal, "STRATA_QSA_SPLITKV_WORKSTEAL must default to false");
    check(!env().qsa_splitkv_worksteal_streamed_only,
          "STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY must default to false");
    check(env().qsa_splitkv_worksteal_min_ctx == 0,
          "STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX must default to 0");

    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "1");
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY", "1");
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX", "163840");
    reset_env_for_tests();

    check(env().qsa_splitkv_worksteal, "STRATA_QSA_SPLITKV_WORKSTEAL=1 must parse true");
    check(env().qsa_splitkv_worksteal_streamed_only,
          "STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY=1 must parse true");
    check(env().qsa_splitkv_worksteal_min_ctx == 163840,
          "STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX=163840 must parse 163840");

    // Negative MIN_CTX clamps cleanly to 0 (off).
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX", "-42");
    reset_env_for_tests();
    check(env().qsa_splitkv_worksteal_min_ctx == 0,
          "negative STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX must clamp to 0");

    // Restore clean defaults.
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", nullptr);
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY", nullptr);
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX", nullptr);
    reset_env_for_tests();
}

void test_streamed_only_and_min_ctx_path_gating() {
    using namespace strata::agx;

    // (1) STREAMED_ONLY=1, MIN_CTX=0: arm ONLY stream_opt_ok with rg.ng > 0; skip resident paths.
    check(qsa_worksteal_path_armed_agx(/*batch_rec=*/true, /*indirect=*/false,
                                       /*stream_opt_ok=*/true, /*rg.ng=*/1, /*rows_ok=*/false,
                                       /*ws_enabled=*/true, /*streamed_only=*/true,
                                       /*min_ctx=*/0, /*ws_long=*/false),
          "STREAMED_ONLY=1 must arm stream_opt_ok when rg.ng > 0");
    check(!qsa_worksteal_path_armed_agx(/*batch_rec=*/true, /*indirect=*/false,
                                        /*stream_opt_ok=*/true, /*rg.ng=*/0, /*rows_ok=*/false,
                                        /*ws_enabled=*/true, /*streamed_only=*/true,
                                        /*min_ctx=*/0, /*ws_long=*/false),
          "STREAMED_ONLY=1 must skip stream_opt_ok when rg.ng == 0 (all resident)");
    check(!qsa_worksteal_path_armed_agx(/*batch_rec=*/true, /*indirect=*/false,
                                        /*stream_opt_ok=*/false, /*rg.ng=*/0, /*rows_ok=*/true,
                                        /*ws_enabled=*/true, /*streamed_only=*/true,
                                        /*min_ctx=*/0, /*ws_long=*/false),
          "STREAMED_ONLY=1 must skip rows_ok resident path");

    // (2) STREAMED_ONLY=0, MIN_CTX=0: preserve legacy worksteal on both stream_opt_ok and rows_ok.
    check(qsa_worksteal_path_armed_agx(true, false, true, 0, false, true, false, 0, false),
          "STREAMED_ONLY=0 must allow stream_opt_ok even when rg.ng == 0");
    check(qsa_worksteal_path_armed_agx(true, false, false, 0, true, true, false, 0, false),
          "STREAMED_ONLY=0 must allow rows_ok when min_ctx == 0");

    // (3) MIN_CTX=163840: gate BOTH stream_opt_ok and rows_ok on 1-bit ws_long.
    check(!qsa_worksteal_path_armed_agx(true, false, true, 1, false, true, false, 163840, false),
          "MIN_CTX>0 must disarm stream_opt_ok when ws_long == false");
    check(qsa_worksteal_path_armed_agx(true, false, true, 1, false, true, false, 163840, true),
          "MIN_CTX>0 must arm stream_opt_ok when ws_long == true");
    check(!qsa_worksteal_path_armed_agx(true, false, false, 0, true, true, false, 163840, false),
          "MIN_CTX>0 must disarm rows_ok when ws_long == false");
    check(qsa_worksteal_path_armed_agx(true, false, false, 0, true, true, false, 163840, true),
          "MIN_CTX>0 must arm rows_ok when ws_long == true");

    // (4) Combined STREAMED_ONLY=1 + MIN_CTX=163840: requires BOTH rg.ng > 0 AND ws_long == true.
    check(!qsa_worksteal_path_armed_agx(true, false, true, 1, false, true, true, 163840, false),
          "STREAMED_ONLY=1 + MIN_CTX>0 must disarm short streamed window (ws_long=false)");
    check(!qsa_worksteal_path_armed_agx(true, false, true, 0, false, true, true, 163840, true),
          "STREAMED_ONLY=1 + MIN_CTX>0 must disarm long resident stream_opt_ok (rg.ng=0)");
    check(!qsa_worksteal_path_armed_agx(true, false, false, 0, true, true, true, 163840, true),
          "STREAMED_ONLY=1 + MIN_CTX>0 must disarm long resident rows_ok");
    check(qsa_worksteal_path_armed_agx(true, false, true, 2, false, true, true, 163840, true),
          "STREAMED_ONLY=1 + MIN_CTX>0 must arm long streamed window (rg.ng>0 && ws_long=true)");

    // (5) Solo (!batch_rec) & indirect_active are ALWAYS disarmed regardless of ws_long/min_ctx/streamed_only.
    for (int sl = 0; sl <= 1; ++sl) {
        for (int so = 0; so <= 1; ++so) {
            check(!qsa_worksteal_path_armed_agx(/*batch_rec=*/false, false, true, 1, true,
                                                true, so != 0, 163840, sl != 0),
                  "solo window (!batch_rec) must always be invariant (ws_armed=false)");
            check(!qsa_worksteal_path_armed_agx(/*batch_rec=*/true, /*indirect=*/true, true, 1, true,
                                                true, so != 0, 163840, sl != 0),
                  "indirect attention window must always be disarmed (ws_armed=false)");
        }
    }

    // (6) ws_enabled=false: leftover STREAMED_ONLY/MIN_CTX must not disable T32 path eligibility.
    check(qsa_worksteal_path_armed_agx(true, false, false, 0, true, false, true, 163840, false),
          "ws_enabled=false must keep rows_ok eligible for independent worksteal_t32");
}

void test_epilogue_scope_preserves_resident_fused_gate() {
    using namespace strata::agx;

    // Resident slot skipped by STREAMED_ONLY=1 or short MIN_CTX (ws_armed=false):
    // MUST keep arm_dec=true so stock decode attention retains fused gate/FWHT256/Q8_1 epilogue.
    {
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            /*dec_qsa_gate_epilogue=*/true, /*ws_enabled=*/true, /*ws_t32=*/false,
            /*ws_vec_ep=*/false, /*ws_armed=*/false, /*n_rows=*/8);
        check(arm_dec && !arm_ws,
              "ws_armed=false (resident/short) must keep arm_dec=true and arm_ws=false when ws_vec_ep=0");
    }
    {
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            /*dec_qsa_gate_epilogue=*/true, /*ws_enabled=*/true, /*ws_t32=*/false,
            /*ws_vec_ep=*/true, /*ws_armed=*/false, /*n_rows=*/8);
        check(arm_dec && !arm_ws,
              "ws_armed=false (resident/short) must keep arm_dec=true and NOT arm unused ws hook");
    }

    // Streamed long slot (ws_armed=true):
    {
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            true, true, false, /*ws_vec_ep=*/false, /*ws_armed=*/true, 8);
        check(!arm_dec && !arm_ws,
              "ws_armed=true with ws_vec_ep=0 must disarm dec epilogue for unfused worksteal");
    }
    {
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            true, true, false, /*ws_vec_ep=*/true, /*ws_armed=*/true, 8);
        check(arm_dec && arm_ws,
              "ws_armed=true with ws_vec_ep=1 must arm both ws epilogue and partial-chunk dec fallback");
    }

    // Independent worksteal_t32 (ws_enabled=false, ws_t32=true, n_rows=24):
    {
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            true, false, true, /*ws_vec_ep=*/false, /*ws_armed=*/true, 24);
        check(arm_dec && !arm_ws,
              "ws_t32=1 with dec_gate_ep=1 and ws_vec_ep=0 must preserve arm_dec=true");
    }
    {
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            true, false, true, /*ws_vec_ep=*/true, /*ws_armed=*/true, 24);
        check(arm_dec && arm_ws,
              "ws_t32=1 with ws_vec_ep=1 and n_rows>16 must arm both dec and ws epilogues");
    }
}

void test_window_max_pos_threshold() {
    using namespace strata::agx;
    const int64_t pos_short[4] = {128, 4096, 32768, 163839};
    const int64_t pos_exact[4] = {128, 163840, 512, 1024};
    const int64_t pos_long[2]  = {193451, 193452};

    check(!qsa_worksteal_window_is_long_agx(pos_short, 4, true, 163840),
          "max_pos=163839 < 163840 must be short (ws_long=false)");
    check(qsa_worksteal_window_is_long_agx(pos_exact, 4, true, 163840),
          "mixed batch with one slot at max_pos=163840 >= 163840 must be long (ws_long=true)");
    check(qsa_worksteal_window_is_long_agx(pos_long, 2, true, 163840),
          "max_pos=193452 >= 163840 must be long (ws_long=true)");

    // Zero extra graph keys when worksteal or min_ctx is disabled.
    check(!qsa_worksteal_window_is_long_agx(pos_long, 2, false, 163840),
          "ws_enabled=false must force ws_long=false even for long pos");
    check(!qsa_worksteal_window_is_long_agx(pos_long, 2, true, 0),
          "min_ctx=0 must force ws_long=false even for long pos");
    check(!qsa_worksteal_window_is_long_agx(nullptr, 2, true, 163840),
          "null pos must return false safely");
    check(!qsa_worksteal_window_is_long_agx(pos_long, 0, true, 163840),
          "S=0 must return false safely");
}

void test_graph_key_separation_short_vs_long() {
    using namespace strata::program::batch_direct_slot;

    // (1) SingleSlotGraphKey: short (ws_long=false) and long (ws_long=true) MUST NEVER collide.
    std::map<SingleSlotGraphKey, int> ss_cache;
    int next_id = 1;
    for (int S : {1, 4, 8, 16}) {
        for (int hbase : {0, 8, 16}) {
            for (int ar_off = 0; ar_off <= 1; ++ar_off) {
                for (int fl = 0; fl <= 1; ++fl) {
                    const auto k_short = make_single_slot_graph_key(S, hbase, ar_off != 0, fl != 0, false);
                    const auto k_long  = make_single_slot_graph_key(S, hbase, ar_off != 0, fl != 0, true);
                    check(k_short != k_long, "SingleSlotGraphKey short vs long must not compare equal");
                    check(k_short < k_long && !(k_long < k_short),
                          "SingleSlotGraphKey must satisfy strict weak ordering for ws_long");
                    const auto k_default = make_single_slot_graph_key(S, hbase, ar_off != 0, fl != 0);
                    check(k_default == k_short, "default 4-arg SingleSlotGraphKey must match ws_long=false");
                    check(ss_cache.emplace(k_short, next_id++).second, "short key must be unique in map");
                    check(ss_cache.emplace(k_long, next_id++).second, "long key must be unique in map");
                }
            }
        }
    }
    check(ss_cache.size() == 4u * 3u * 2u * 2u * 2u, "all 96 SingleSlotGraphKey variants must be distinct");

    // (2) bkey + verifier_collapse_bkey_agx across stock, graph_collapse, DCDW, IKNS, Flash16:
    //     short capture MUST NEVER poison long run or vice versa.
    const std::vector<int> rows = {0, 0, 3, 3, 7, 7};
    for (int hbase : {0, 12}) {
        for (int ar_off = 0; ar_off <= 1; ++ar_off) {
            for (int has_handoff = 0; has_handoff <= 1; ++has_handoff) {
                for (int deferred = 0; deferred <= 1; ++deferred) {
                    for (int ikns = 0; ikns <= 1; ++ikns) {
                        for (int dcdw = 0; dcdw <= 1; ++dcdw) {
                            for (int gkc = 0; gkc <= 1; ++gkc) {
                                for (int fl = 0; fl <= 1; ++fl) {
                                    const auto k0 = build_bkey_like_verifier(
                                        hbase, rows, ar_off != 0, has_handoff != 0, deferred != 0,
                                        ikns != 0, /*keep_rows=*/false, dcdw != 0, gkc != 0, fl != 0,
                                        /*ws_long=*/false);
                                    const auto k1 = build_bkey_like_verifier(
                                        hbase, rows, ar_off != 0, has_handoff != 0, deferred != 0,
                                        ikns != 0, /*keep_rows=*/false, dcdw != 0, gkc != 0, fl != 0,
                                        /*ws_long=*/true);
                                    check(k0 != k1, "bkey short vs long must NEVER collide in any collapse mode");
                                    // Verify k0 (ws_long=false) carries NO 'WSLG' tag (upstream-identical).
                                    bool k0_has_wslg = false;
                                    for (int v : k0) if (v == strata::agx::kQsaWorkstealLongBkeyTag) k0_has_wslg = true;
                                    check(!k0_has_wslg, "ws_long=false bkey must remain upstream-identical (no WSLG tag)");
                                    bool k1_has_wslg = false;
                                    for (int v : k1) if (v == strata::agx::kQsaWorkstealLongBkeyTag) k1_has_wslg = true;
                                    check(k1_has_wslg, "ws_long=true bkey must preserve WSLG tag across collapse/IKNS");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // (3) Simulated short -> long -> short lifecycle on identical slot layout:
    //     both variants occupy distinct entries in exec_bm_ and single_slot_bm_.
    std::set<std::vector<int>> exec_bm_keys;
    const std::vector<int> c1_rows = {0};
    const int64_t pos_c1_short[1] = {512};
    const int64_t pos_c1_long[1]  = {193451};
    const bool wl_short = strata::agx::qsa_worksteal_window_is_long_agx(pos_c1_short, 1, true, 163840);
    const bool wl_long  = strata::agx::qsa_worksteal_window_is_long_agx(pos_c1_long, 1, true, 163840);
    check(!wl_short && wl_long, "c1 short=512 -> false, c1 long=193451 -> true");
    exec_bm_keys.insert(build_bkey_like_verifier(0, c1_rows, false, true, true, false, false, true, true, true, wl_short));
    exec_bm_keys.insert(build_bkey_like_verifier(0, c1_rows, false, true, true, false, false, true, true, true, wl_long));
    exec_bm_keys.insert(build_bkey_like_verifier(0, c1_rows, false, true, true, false, false, true, true, true, wl_short));
    check(exec_bm_keys.size() == 2u, "short -> long -> short on same slot must produce exactly 2 non-aliasing keys");
}

void test_worksteal_bypass_guard_and_deltalog_single_slot_gate() {
    using namespace strata::agx;

    // (1) ScopedDisableQsaWorkstealIfAgx conditional RAII bypass (prevents inner qsa_decode_attn.cu
    //     hooks from bypassing verify.cpp MIN_CTX / STREAMED_ONLY / ws_pt_ok gates).
    check(!qsa_flashdec_worksteal_bypassed_agx(), "worksteal bypass must default to false");
    {
        ScopedDisableQsaWorkstealIfAgx no_op(false);
        check(!qsa_flashdec_worksteal_bypassed_agx(), "ScopedDisableQsaWorkstealIfAgx(false) must not bypass");
    }
    {
        ScopedDisableQsaWorkstealIfAgx outer(true);
        check(qsa_flashdec_worksteal_bypassed_agx(), "ScopedDisableQsaWorkstealIfAgx(true) must enable bypass");
        {
            ScopedDisableQsaWorkstealIfAgx inner_false(false);
            check(qsa_flashdec_worksteal_bypassed_agx(), "nested false must keep outer bypass active");
            ScopedDisableQsaWorkstealIfAgx inner_true(true);
            check(qsa_flashdec_worksteal_bypassed_agx(), "nested true must keep bypass active");
        }
        check(qsa_flashdec_worksteal_bypassed_agx(), "exiting inner scope must preserve outer bypass");
    }
    check(!qsa_flashdec_worksteal_bypassed_agx(), "exiting outer scope must restore bypass to false");

    // (2) Verify caller-level !agx_ws_armed -> ScopedDisableQsaWorkstealIfAgx(!agx_ws_armed) mapping
    //     for short-context streamed windows (MIN_CTX=163840) vs long-context streamed windows.
    {
        const bool armed_short = qsa_worksteal_path_armed_agx(
            /*batch_rec=*/true, /*indirect=*/false, /*stream_opt_ok=*/true, /*rg.ng=*/1,
            /*rows_ok=*/false, /*ws_enabled=*/true, /*streamed_only=*/true,
            /*min_ctx=*/163840, /*ws_long=*/false);
        ScopedDisableQsaWorkstealIfAgx guard_short(!armed_short);
        check(!armed_short && qsa_flashdec_worksteal_bypassed_agx(),
              "short streamed window (ws_long=false) must disarm AND set worksteal bypass");
    }
    check(!qsa_flashdec_worksteal_bypassed_agx(),
          "exiting short streamed window guard must restore worksteal bypass to false");
    {
        const bool armed_long = qsa_worksteal_path_armed_agx(
            /*batch_rec=*/true, /*indirect=*/false, /*stream_opt_ok=*/true, /*rg.ng=*/1,
            /*rows_ok=*/false, /*ws_enabled=*/true, /*streamed_only=*/true,
            /*min_ctx=*/163840, /*ws_long=*/true);
        ScopedDisableQsaWorkstealIfAgx guard_long(!armed_long);
        check(armed_long && !qsa_flashdec_worksteal_bypassed_agx(),
              "long streamed window (ws_long=true) must keep worksteal enabled");
    }

    // (3) DeltaLog Split-4 single-slot (n_runs==1) batch window consistency with solo max_t<=M gate.
    check(!gdn_deltalog_group_runs_allowed_agx(0, 8), "n_runs==0 must be rejected");
    check(!gdn_deltalog_group_runs_allowed_agx(1, 30),
          "n_runs==1 with max_t=30 > 8 must defer to upstream gdn_step_norm_groups for solo 0-ULP parity");
    check(!gdn_deltalog_group_runs_allowed_agx(1, 32),
          "n_runs==1 with max_t=32 > 8 must defer to upstream gdn_step_norm_groups");
    check(gdn_deltalog_group_runs_allowed_agx(1, 8),
          "n_runs==1 with max_t==8 <= M must allow DeltaLog");
    check(gdn_deltalog_group_runs_allowed_agx(1, 0),
          "n_runs==1 with unspecified max_t==0 (legacy/unit tests) must allow DeltaLog");
    check(gdn_deltalog_group_runs_allowed_agx(2, 30),
          "n_runs==2 with max_t=30 must keep batched multi-slot DeltaLog active");
    check(gdn_deltalog_group_runs_allowed_agx(6, 32),
          "n_runs==6 with max_t=32 must keep batched multi-slot DeltaLog active");
}

}  // namespace

int main() {
    test_env_defaults_and_parsing();
    test_streamed_only_and_min_ctx_path_gating();
    test_epilogue_scope_preserves_resident_fused_gate();
    test_window_max_pos_threshold();
    test_graph_key_separation_short_vs_long();
    test_worksteal_bypass_guard_and_deltalog_single_slot_gate();

    if (g_failures != 0) {
        std::fprintf(stderr, "agx_qsa_worksteal_min_ctx_gate_unit_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("agx_qsa_worksteal_min_ctx_gate_unit_test: ALL PASS (0 failures)\n");
    return 0;
}
