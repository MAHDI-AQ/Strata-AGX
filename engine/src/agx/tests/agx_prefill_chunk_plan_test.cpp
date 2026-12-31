// src/agx/tests/agx_prefill_chunk_plan_test.cpp - Standalone pure-CPU C++17 unit tests for:
//   1. STRATA_PREFILL_TAIL_BALANCE=1 (equalized runt-tail split, knee clause, bit-exact non-runt)
//   2. STRATA_PP4_RAMP_CHUNKS=1|2 (PP4 symmetric & tail-only ramp, zero-runt, O(1) step parity)
//   3. STRATA_PF_SKIP_UNREAD_L39=1 (0.0-ULP multi-stage unread layer-39 skip & fail-closed guards)

#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_chunk_plan_agx.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0] != '\0') {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void clear_test_env() {
    set_env_var("STRATA_PREFILL_TAIL_BALANCE", nullptr);
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", nullptr);
    set_env_var("STRATA_PP4_RAMP_CHUNKS", nullptr);
    set_env_var("STRATA_PF_SKIP_UNREAD_L39", nullptr);
    set_env_var("STRATA_PF_CUDA_GRAPH", nullptr);
    set_env_var("STRATA_PF_HC_STRIP", nullptr);
    set_env_var("STRATA_PP4_MICRO_CHUNK", nullptr);
    set_env_var("STRATA_PP4_DYNAMIC_SHRINK", nullptr);
    set_env_var("STRATA_PF_ASYNC_CKPT", nullptr);
    set_env_var("STRATA_PF_SPLIT_MTP_BATCH", nullptr);
    set_env_var("STRATA_PF_LM_LATER_VRAM", nullptr);
    set_env_var("STRATA_PREFILL_DUMP_R", nullptr);
    set_env_var("STRATA_PREFILL_DUMP_R_ALL", nullptr);
    set_env_var("STRATA_QSA_DUMP", nullptr);
    set_env_var("STRATA_DBG_NAN", nullptr);
    set_env_var("STRATA_DBG_FEAT", nullptr);
    set_env_var("STRATA_DBG_ROUTE_OVERRIDE", nullptr);
    set_env_var("STRATA_I8_COUNT", nullptr);
    strata::agx::reset_prefill_env_for_tests();
}

void verify_plan_invariants(int64_t n, int64_t cap, int stages, int64_t min_floor,
                            bool tail_balance, int ramp_mode, int64_t pf_cuda_graph) {
    const auto plan = strata::agx::plan_prefill_chunks_agx(
        n, cap, stages, min_floor, tail_balance, ramp_mode, pf_cuda_graph);
    CHECK(!plan.empty(), "plan non-empty for n > 0");
    int64_t sum = 0;
    for (size_t i = 0; i < plan.size(); ++i) {
        const int64_t t = plan[i];
        CHECK(t >= 1 && t <= cap, "chunk length strictly in [1, cap]");
        const int64_t step_t = strata::agx::prefill_chunk_step_t_pure_agx(
            sum, n, cap, stages, false, min_floor, tail_balance, ramp_mode, pf_cuda_graph);
        if (ramp_mode > 0 && stages >= 4 && cap >= 4096 && min_floor <= 1024 &&
            n >= (ramp_mode == 1 ? 10240 : 7168)) {
            CHECK(step_t == t, "O(1) step lookup matches full ramp plan at every c0");
            CHECK(t >= 1024, "ramp plan never emits a <1024 runt chunk");
        }
        // Downstream stage always returns min(cap, n - c0).
        const int64_t ds_t = strata::agx::prefill_chunk_step_t_pure_agx(
            sum, n, cap, stages, true, min_floor, tail_balance, ramp_mode, pf_cuda_graph);
        CHECK(ds_t == std::min<int64_t>(cap, n - sum), "downstream stage returns min(cap, rem)");
        sum += t;
    }
    CHECK(sum == n, "chunk sizes sum exactly to n");

    // Verify ramp head/tail monotonicity when active.
    if (ramp_mode == 1 && stages >= 4 && cap >= 4096 && min_floor <= 1024 && n >= 10240) {
        CHECK(plan.size() >= 5, "symmetric ramp has head + body + tail");
        CHECK(plan[0] == 1024 && plan[1] == 2048, "symmetric ramp starts with 1024, 2048");
        CHECK(plan.back() == 1024, "symmetric ramp ends with 1024");
        CHECK(plan[plan.size() - 2] >= 1024 && plan[plan.size() - 2] <= cap, "penultimate ramp chunk valid");
        // Tail segment from index >= 2 must be monotonically non-increasing.
        for (size_t i = 3; i < plan.size(); ++i) {
            CHECK(plan[i] <= plan[i - 1], "symmetric ramp body+tail is monotonically non-increasing");
        }
    } else if (ramp_mode == 2 && stages >= 4 && cap >= 4096 && min_floor <= 1024 && n >= 7168) {
        CHECK(plan.size() >= 3, "tail-only ramp has body + tail");
        CHECK(plan.back() == 1024, "tail-only ramp ends with 1024");
        for (size_t i = 1; i < plan.size(); ++i) {
            CHECK(plan[i] <= plan[i - 1], "tail-only ramp is monotonically non-increasing");
        }
    }
}

void test_tail_balance_exact_vectors() {
    using namespace strata::agx;
    clear_test_env();

    // Exact reference vectors:
    // 1. Short prompt (single chunk): untouched.
    CHECK(resolve_tail_balanced_chunk_agx(2341, 4096, 1024) == 4096, "2341 single-chunk untouched");
    // 2. Knee clause: 4584 -> k=2, C'=2304 < 3072 -> refused, keeps 4096 (0.0 KL).
    CHECK(resolve_tail_balanced_chunk_agx(4584, 4096, 1024) == 4096, "4584 knee clause refuses 2304");
    // 3. Chat-class runt tail: 8981 (4096+4096+789) -> 3072+3072+2837.
    CHECK(resolve_tail_balanced_chunk_agx(8981, 4096, 1024) == 3072, "8981 resolves to 3072");
    {
        const auto p = plan_prefill_chunks_agx(8981, 4096, 4, 1024, true, 0);
        CHECK(p.size() == 3 && p[0] == 3072 && p[1] == 3072 && p[2] == 2837,
              "8981 plan is exact 3072+3072+2837");
    }
    // 4. 8995 (4096+4096+803) -> 3072+3072+2851.
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 1024) == 3072, "8995 resolves to 3072");
    {
        const auto p = plan_prefill_chunks_agx(8995, 4096, 4, 1024, true, 0);
        CHECK(p.size() == 3 && p[0] == 3072 && p[1] == 3072 && p[2] == 2851,
              "8995 plan is exact 3072+3072+2851");
    }
    // 5. Non-runt 32k prompt: 32531 (4096x7 + 3859) -> untouched (bit-identical).
    CHECK(resolve_tail_balanced_chunk_agx(32531, 4096, 1024) == 4096, "32531 non-runt untouched");
    // 6. Mid-context runt tail: 45500 (4096x11 + 444) -> 3840x11 + 3260.
    CHECK(resolve_tail_balanced_chunk_agx(45500, 4096, 1024) == 3840, "45500 resolves to 3840");
    {
        const auto p = plan_prefill_chunks_agx(45500, 4096, 4, 1024, true, 0);
        CHECK(p.size() == 12 && p[0] == 3840 && p[11] == 3260,
              "45500 plan is exact 3840x11 + 3260");
    }
    // 7. Exact multiples (131072 = 32 x 4096): untouched.
    CHECK(resolve_tail_balanced_chunk_agx(131072, 4096, 1024) == 4096, "131072 exact multiple untouched");
    // 8. High min_floor (CPU share 3072): new_tail >= eff_floor rejects 8995 (2851 < 3072),
    //    while permitting 45500 -> 3840x11 + 3260 (3260 >= 3072); floor=3584 refuses 3072.
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 3072) == 4096, "min_floor=3072 refuses 8995 (new_tail 2851 < 3072)");
    CHECK(resolve_tail_balanced_chunk_agx(45500, 4096, 3072) == 3840, "min_floor=3072 permits 45500 (new_tail 3260 >= 3072)");
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 3584) == 4096, "min_floor=3584 refuses 3072");
    // 9. pf_cuda_graph guard: 3072 is not a power-of-2 graph bucket, so fails closed to cap.
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 1024, 1) == 4096, "pf_cuda_graph=1 refuses 3072");

    std::printf("[PASS] test_tail_balance_exact_vectors\n");
}

void test_pp4_ramp_chunks_and_exhaustive_sweep() {
    using namespace strata::agx;
    clear_test_env();

    // Concrete production prompt lengths: 32K, 47K, 131K.
    {
        const auto p32 = plan_prefill_chunks_agx(32768, 4096, 4, 1024, false, 1);
        // 1024, 2048, 4096x6, 2048, 2048, 1024 => 11 chunks, sum=32768.
        CHECK(p32.size() == 11 && p32[0] == 1024 && p32[1] == 2048 && p32[2] == 4096 &&
                  p32[7] == 4096 && p32[8] == 2048 && p32[9] == 2048 && p32[10] == 1024,
              "32768 symmetric ramp plan exact");
    }
    {
        const auto p47 = plan_prefill_chunks_agx(47000, 4096, 4, 1024, false, 1);
        // body_n = 40856 = 9*4096 + 3992 => [1024, 2048, 4096x9, 3992, 2048, 1024].
        CHECK(p47.size() == 14 && p47[0] == 1024 && p47[1] == 2048 && p47[11] == 3992 &&
                  p47[12] == 2048 && p47[13] == 1024,
              "47000 symmetric ramp plan exact");
    }
    {
        const auto p131 = plan_prefill_chunks_agx(131072, 4096, 4, 1024, false, 1);
        // body_n = 124928 = 30*4096 + 2048 => [1024, 2048, 4096x30, 2048, 2048, 1024].
        CHECK(p131.size() == 35 && p131[0] == 1024 && p131[1] == 2048 && p131[31] == 4096 &&
                  p131[32] == 2048 && p131[33] == 2048 && p131[34] == 1024,
              "131072 symmetric ramp plan exact");
    }
    {
        const auto p131_tail = plan_prefill_chunks_agx(131072, 4096, 4, 1024, false, 2);
        // body_n = 128000 = 31*4096 + 1024 => [4096x31, 2048, 1024, 1024].
        CHECK(p131_tail.size() == 34 && p131_tail[0] == 4096 && p131_tail[30] == 4096 &&
                  p131_tail[31] == 2048 && p131_tail[32] == 1024 && p131_tail[33] == 1024,
              "131072 tail-only ramp plan exact");
    }
    {
        // Runt merge in body (15000 -> body_n=8856 = 2*4096 + 664):
        const auto p15_no_tb = plan_prefill_chunks_agx(15000, 4096, 4, 1024, false, 1);
        CHECK(p15_no_tb.size() == 6 && p15_no_tb[4] == 2712 && p15_no_tb[5] == 1024,
              "15000 ramp merges 664-tok runt cleanly into 2712 transition");
        const auto p15_tb = plan_prefill_chunks_agx(15000, 4096, 4, 1024, true, 1);
        CHECK(p15_tb.size() == 7 && p15_tb[2] == 3072 && p15_tb[3] == 3072 && p15_tb[4] == 2712 &&
                  p15_tb[5] == 2048 && p15_tb[6] == 1024,
              "15000 ramp + tail_balance equalizes body cleanly");
    }

    // Fail-closed preconditions: 2 stages, cap < 4096, min_floor > 1024; plus PP4 dead-zone (2049..10239 -> 2048).
    CHECK(plan_prefill_chunks_agx(32768, 4096, 2, 1024, false, 1).size() == 8,
          "ramp disabled on 2 stages");
    CHECK(plan_prefill_chunks_agx(32768, 2048, 4, 1024, false, 1).size() == 16,
          "ramp disabled when cap < 4096");
    CHECK(plan_prefill_chunks_agx(32768, 4096, 4, 3072, false, 1).size() == 8,
          "ramp disabled when min_floor > 1024");
    {
        const auto p8k = plan_prefill_chunks_agx(8192, 4096, 4, 1024, false, 1);
        CHECK(p8k.size() == 4 && p8k[0] == 2048 && p8k[1] == 2048 && p8k[2] == 2048 && p8k[3] == 2048,
              "PP4 dead-zone fallback splits n=8192 into 4 x 2048 chunks");
        const auto p3650 = plan_prefill_chunks_agx(3650, 4096, 4, 1024, false, 1);
        CHECK(p3650.size() == 2 && p3650[0] == 2048 && p3650[1] == 1602,
              "PP4 dead-zone fallback splits 1440p vision n=3650 into {2048, 1602}");
        const auto p2048 = plan_prefill_chunks_agx(2048, 4096, 4, 1024, false, 1);
        CHECK(p2048.size() == 1 && p2048[0] == 2048,
              "n=2048 untouched single chunk");
        const auto p10239 = plan_prefill_chunks_agx(10239, 4096, 4, 1024, false, 1);
        CHECK(p10239.size() == 5 && p10239[0] == 2048 && p10239[3] == 2048 && p10239[4] == 2047,
              "PP4 dead-zone upper boundary n=10239 uses 2048 cap");
        const auto p10240 = plan_prefill_chunks_agx(10240, 4096, 4, 1024, false, 1);
        CHECK(p10240.size() == 5 && p10240[0] == 1024 && p10240[1] == 2048 && p10240[2] == 4096 &&
                  p10240[3] == 2048 && p10240[4] == 1024,
              "n=10240 enters full symmetric 4096 ramp");
    }

    // Exhaustive boundary & stride sweep across n in [1..262144].
    std::vector<int64_t> test_ns = {
        1, 16, 255, 256, 512, 1023, 1024, 1025, 2047, 2048, 2049, 3072, 4095, 4096, 4097,
        4584, 5119, 5120, 6144, 7167, 7168, 7169, 8192, 8981, 8995, 9216,
        10239, 10240, 10241, 10240 + 1, 10240 + 511, 10240 + 1023, 10240 + 1024,
        10240 + 1536, 10240 + 2047, 10240 + 2048, 10240 + 3072, 10240 + 4095,
        15000, 16384, 24576, 32531, 32768, 34263, 45500, 47000, 65536, 98304, 131072, 131500, 262144
    };
    for (int64_t base = 10240; base <= 40960; base += 1777) test_ns.push_back(base);

    for (int64_t n : test_ns) {
        for (int stages : {1, 2, 4}) {
            for (int64_t cap : {int64_t(2048), int64_t(4096)}) {
                for (int tb = 0; tb <= 1; ++tb) {
                    for (int rm = 0; rm <= 2; ++rm) {
                        verify_plan_invariants(n, cap, stages, 1024, tb != 0, rm, 0);
                    }
                }
            }
        }
    }

    // Env wiring checks: default OFF returns base_plan/C untouched; ON activates hooks & persistent hand_worker.
    clear_test_env();
    CHECK(!prefill_ramp_chunks_active_agx(), "default ramp inactive");
    CHECK(!prefill_use_persistent_hand_worker_agx(), "default hand_worker false");
    CHECK(prefill_plan_chunk_cap_agx(8995, 4096, 4096, 4096, 4, 1024) == 4096, "default plan_chunk untouched");
    CHECK(prefill_resolve_run_chunk_agx(4096, 8995, 4, 1024) == 4096, "default run_chunk untouched");

    set_env_var("STRATA_PREFILL_TAIL_BALANCE", "1");
    reset_prefill_env_for_tests();
    CHECK(prefill_use_persistent_hand_worker_agx(), "tail_balance enables persistent hand_worker");
    CHECK(prefill_plan_chunk_cap_agx(8995, 4096, 4096, 4096, 4, 1024) == 3072, "env tail_balance reshapes 8995");
    CHECK(prefill_plan_chunk_cap_agx(32531, 4096, 4096, 4096, 4, 1024) == 4096, "env tail_balance keeps 32531");
    CHECK(prefill_resolve_run_chunk_agx(4096, 8995, 1, 1024) == 3072, "env tail_balance works single-GPU");

    set_env_var("STRATA_PP4_RAMP_CHUNKS", "1");
    reset_prefill_env_for_tests();
    CHECK(prefill_ramp_chunks_active_agx(), "env ramp active");
    CHECK(prefill_plan_chunk_cap_agx(34263, 4096, 4096, 0, 4, 1024) == 0,
          "env ramp keeps full 4096 cap when --prefill-pipe is off (base_plan=0)");
    CHECK(prefill_plan_chunk_cap_agx(34263, 4096, 4096, 3840, 4, 1024) == 3840,
          "env ramp respects --prefill-pipe base_plan=3840 (never clobbers)");
    CHECK(prefill_plan_chunk_cap_agx(131072, 4096, 4096, 2048, 4, 1024) == 2048,
          "env ramp respects --prefill-pipe 350 base_plan=2048 (never clobbers)");
    CHECK(prefill_plan_step_t_agx(0, 32768, 4096, 4, false, 1024) == 1024, "env ramp step 0 == 1024");
    CHECK(prefill_plan_step_t_agx(1024, 32768, 4096, 4, false, 1024) == 2048, "env ramp step 1 == 2048");
    CHECK(prefill_plan_step_t_agx(3072, 32768, 4096, 4, false, 1024) == 4096, "env ramp step 2 == 4096");
    CHECK(prefill_plan_step_t_agx(31744, 32768, 4096, 4, false, 1024) == 1024, "env ramp last step == 1024");
    CHECK(prefill_plan_chunk_cap_agx(3650, 4096, 4096, 0, 4, 1024) == 2048,
          "env ramp dead-zone caps n=3650 chunk to 2048");
    CHECK(prefill_resolve_run_chunk_agx(4096, 3650, 4, 1024) == 2048,
          "env ramp dead-zone run_chunk caps n=3650 to 2048");
    CHECK(prefill_resolve_run_chunk_agx(4096, 2048, 4, 1024) == 4096,
          "env ramp dead-zone leaves n<=2048 untouched");
    CHECK(prefill_plan_step_t_agx(0, 3650, 4096, 4, false, 1024) == 2048,
          "env ramp dead-zone step 0 on n=3650 == 2048");
    CHECK(prefill_plan_step_t_agx(2048, 3650, 4096, 4, false, 1024) == 1602,
          "env ramp dead-zone step 1 on n=3650 == 1602");

    // Prefill env flags: default OFF + mode parsing (ASYNC_CKPT=0/1/true/2, SPLIT_MTP_BATCH, LM_LATER_VRAM).
    clear_test_env();
    CHECK(prefill_env().pf_async_ckpt_mode == 0 && !prefill_env().pf_async_ckpt,
          "STRATA_PF_ASYNC_CKPT default OFF (mode=0, bool=false)");
    CHECK(!prefill_env().pf_split_mtp_batch, "STRATA_PF_SPLIT_MTP_BATCH default OFF");
    CHECK(!prefill_env().pf_lm_later_vram, "STRATA_PF_LM_LATER_VRAM default OFF");

    set_env_var("STRATA_PF_ASYNC_CKPT", "true");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_async_ckpt_mode == 1 && prefill_env().pf_async_ckpt,
          "STRATA_PF_ASYNC_CKPT=true -> mode=1, bool=true");
    set_env_var("STRATA_PF_ASYNC_CKPT", "2");
    set_env_var("STRATA_PF_SPLIT_MTP_BATCH", "1");
    set_env_var("STRATA_PF_LM_LATER_VRAM", "1");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_async_ckpt_mode == 2 && prefill_env().pf_async_ckpt,
          "STRATA_PF_ASYNC_CKPT=2 -> mode=2, bool=true");
    CHECK(prefill_env().pf_split_mtp_batch, "STRATA_PF_SPLIT_MTP_BATCH=1 -> true");
    CHECK(prefill_env().pf_lm_later_vram, "STRATA_PF_LM_LATER_VRAM=1 -> true");

    clear_test_env();
    std::printf("[PASS] test_pp4_ramp_chunks_and_exhaustive_sweep (%zu prompt lengths x full matrix)\n",
                test_ns.size());
}

void test_skip_unread_l39_safety_and_cross_thread() {
    using namespace strata::agx;
    clear_test_env();

    int dummy_stage3 = 0;
    const void* pf_s3 = &dummy_stage3;

    // 1. Default OFF: always returns false even with valid scope and no on_chunk.
    {
        ScopedPrefillUnreadL39 scope(pf_s3, INT64_MAX, true);
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, false, false, false, false, false, false),
              "STRATA_PF_SKIP_UNREAD_L39 default OFF always returns false");
    }

    // 2. Enable STRATA_PF_SKIP_UNREAD_L39=1.
    set_env_var("STRATA_PF_SKIP_UNREAD_L39", "1");
    reset_prefill_env_for_tests();

    // 2a. Without on_chunk (CLI without MTP): skips any valid final-stage chunk unconditionally.
    CHECK(prefill_skip_unread_l39_agx(pf_s3, 0, 4096, 40, 40, false, true, false, false, false, false, false, false),
          "unregistered !has_on_chunk safely skips unread layer 39");

    // 2b. With on_chunk (serve mode), unregistered MUST fail closed.
    CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
          "has_on_chunk without ScopedPrefillUnreadL39 fails closed");

    // 2c. Cross-thread multi-stage simulation (Stage 0 caller thread -> Stage 3 worker thread)
    //     for 131K prompt with 32K MTP window: first_needed = 131072 - 32768 - 64 = 98240.
    {
        constexpr int64_t kFirstNeeded = 131072 - 32768 - 64;  // 98240
        ScopedPrefillUnreadL39 scope(pf_s3, kFirstNeeded, true);

        int skipped_chunks = 0;
        int kept_chunks = 0;
        bool straddle_kept = false;
        std::thread stage3_worker([&] {
            for (int64_t p0 = 0; p0 < 131072; p0 += 2048) {
                const bool sk = prefill_skip_unread_l39_agx(
                    pf_s3, p0, 2048, 40, 40, false, true, true, false, false, false, false, false);
                if (p0 + 2048 <= kFirstNeeded) {
                    if (sk) ++skipped_chunks;
                } else {
                    if (!sk) ++kept_chunks;
                    if (p0 == 96256 && !sk) straddle_kept = true;  // [96256, 98304) straddles 98240.
                }
            }
        });
        stage3_worker.join();
        CHECK(skipped_chunks == 47, "131K/32K MTP skips all 47 fully-unread 2K chunks on Stage 3 thread");
        CHECK(kept_chunks == 17, "131K/32K MTP preserves straddling + all 16 MTP window chunks");
        CHECK(straddle_kept, "straddling chunk [96256, 98304) is preserved bit-exact for MTP boundary");

        // Nested scope overrides & restores cleanly on destruction.
        {
            ScopedPrefillUnreadL39 inner(pf_s3, 0, true);
            CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
                  "nested first_needed=0 disables skip");
        }
        int64_t restored_fn = -1;
        CHECK(prefill_lookup_unread_l39_agx(pf_s3, restored_fn) && restored_fn == kFirstNeeded,
              "nested scope destruction restores outer first_needed");
    }
    // After outer scope ends, lookup returns false.
    {
        int64_t fn_after = -1;
        CHECK(!prefill_lookup_unread_l39_agx(pf_s3, fn_after), "scope exit removes registration");
    }

    // 3. Exhaustive fail-closed negative tests.
    {
        ScopedPrefillUnreadL39 scope(pf_s3, INT64_MAX, true);
        // Baseline PASS:
        CHECK(prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
              "baseline !use_mtp INT64_MAX skips");
        // Intermediate stage (has_next_stage = true):
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 32, true, true, true, false, false, false, false, false),
              "intermediate stage fails closed");
        // Wrong stage_le:
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 39, false, true, true, false, false, false, false, false),
              "stage_le != n_layers fails closed");
        // Non-40L geometry:
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 48, 48, false, true, true, false, false, false, false, false),
              "non-40L geometry fails closed");
        // Non-QSA final layer:
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, false, true, false, false, false, false, false),
              "non-QSA final layer fails closed");
        // Taps / KVA / routes / cvec / loop:
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, true, false, false, false, false),
              "has_taps fails closed");
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, true, false, false, false),
              "has_kva fails closed");
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, true, false, false),
              "has_routes fails closed");
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, true, false),
              "has_cvec fails closed");
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, true),
              "has_loop fails closed");

        // Debug/distillation env vars MUST fail closed:
        const char* dump_vars[] = {
            "STRATA_PREFILL_DUMP_R", "STRATA_PREFILL_DUMP_R_ALL", "STRATA_QSA_DUMP",
            "STRATA_DBG_NAN", "STRATA_DBG_FEAT", "STRATA_DBG_ROUTE_OVERRIDE", "STRATA_I8_COUNT"
        };
        for (const char* v : dump_vars) {
            set_env_var(v, "1");
            CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
                  "debug/dump env var fails closed");
            set_env_var(v, nullptr);
        }
    }

    // 4. Explicit eligible=false scope fails closed.
    {
        ScopedPrefillUnreadL39 scope(pf_s3, INT64_MAX, false);
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
              "eligible=false fails closed");
    }

    clear_test_env();
    std::printf("[PASS] test_skip_unread_l39_safety_and_cross_thread\n");
}

void test_s28_prefill_env_flags() {
    clear_test_env();
    set_env_var("STRATA_PF_GDN_QKVZ_BF16", nullptr);
    set_env_var("STRATA_PF_HC_K256_PREQUANT", nullptr);
    set_env_var("STRATA_PF_KGRP128_OUT_SM89", nullptr);
    strata::agx::reset_prefill_env_for_tests();
    CHECK(!strata::agx::prefill_env().pf_gdn_qkvz_bf16, "S28 qkvz_bf16 defaults false");
    CHECK(!strata::agx::prefill_env().pf_hc_k256_prequant, "S28 hc_k256_prequant defaults false");
    CHECK(!strata::agx::prefill_env().pf_kgrp128_out_sm89, "S28 kgrp128_out_sm89 defaults false");

    set_env_var("STRATA_PF_GDN_QKVZ_BF16", "1");
    set_env_var("STRATA_PF_HC_K256_PREQUANT", "1");
    set_env_var("STRATA_PF_KGRP128_OUT_SM89", "1");
    strata::agx::reset_prefill_env_for_tests();
    CHECK(strata::agx::prefill_env().pf_gdn_qkvz_bf16, "S28 qkvz_bf16=1 parsed");
    CHECK(strata::agx::prefill_env().pf_hc_k256_prequant, "S28 hc_k256_prequant=1 parsed");
    CHECK(strata::agx::prefill_env().pf_kgrp128_out_sm89, "S28 kgrp128_out_sm89=1 parsed");

    set_env_var("STRATA_PF_GDN_QKVZ_BF16", nullptr);
    set_env_var("STRATA_PF_HC_K256_PREQUANT", nullptr);
    set_env_var("STRATA_PF_KGRP128_OUT_SM89", nullptr);
    clear_test_env();
    std::printf("[PASS] test_s28_prefill_env_flags\n");
}

}  // namespace

int main() {
    test_tail_balance_exact_vectors();
    test_pp4_ramp_chunks_and_exhaustive_sweep();
    test_skip_unread_l39_safety_and_cross_thread();
    test_s28_prefill_env_flags();
    if (g_failures > 0) {
        std::fprintf(stderr, "[SUMMARY] FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("[SUMMARY] ALL PREFILL CHUNK PLAN & UNREAD L39 CPU UNIT TESTS PASSED\n");
    return 0;
}
