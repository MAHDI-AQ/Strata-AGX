// src/agx/tests/agx_warm_piggyback_barrier_test.cpp - Offline CPU unit test suite for:
//   1. Zero-drain piggybacked warm-delta admission (`STRATA_BADMIT_PIGGYBACK_WARM=1`, INV-1..INV-6).
//   2. Decode-priority ragged group packing with piggybacking `rd_on` slots (turn-checkpoint & #4590
//      penalty isolation & compact graph-cache bucket snapping).
//   3. Decode step async barrier env gating & SHM-ring fflush skip contract (`STRATA_DEC_ASYNC_BARRIER_OPT=1`).
//   4. Default=0 upstream-identical passthrough verification.

#include "strata/agx/badmit_piggyback_warm.hpp"
#include "strata/agx/dec_async_barrier.hpp"
#include "strata/agx/env.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
static void set_env_var(const char* k, const char* v) { _putenv_s(k, v ? v : ""); }
#else
static void set_env_var(const char* k, const char* v) {
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
}
#endif

namespace {

using namespace strata::agx;

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

struct FakeBSlot {
    bool active = false;
    bool partial = false;
    bool commit_pending = false;
    bool shared_kv_release_pending = false;
};

struct FakePGroup {
    bool inflight = false;
    int S = 0;
    int rows[32] = {};
};

bool test_suite_1_default_zero_invariance() {
    set_env_var("STRATA_BADMIT_PIGGYBACK_WARM", nullptr);
    set_env_var("STRATA_BADMIT_PIGGYBACK_MAX_DELTA", nullptr);
    set_env_var("STRATA_BADMIT_PIGGYBACK_ROWS", nullptr);
    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", nullptr);
    set_env_var("STRATA_SHM_TOKEN_RING", nullptr);
    reset_env_for_tests();

    CHECK(!env().badmit_piggyback_warm, "STRATA_BADMIT_PIGGYBACK_WARM defaults to false");
    CHECK(env().badmit_piggyback_max_delta == 1024, "STRATA_BADMIT_PIGGYBACK_MAX_DELTA defaults to 1024");
    CHECK(env().badmit_piggyback_rows == 16, "STRATA_BADMIT_PIGGYBACK_ROWS defaults to 16");
    CHECK(!env().dec_async_barrier_opt, "STRATA_DEC_ASYNC_BARRIER_OPT defaults to false");
    CHECK(!dec_skip_stdout_flush_agx(false, true), "fflush skip disabled when default=0");

    std::vector<FakeBSlot> bs(24);
    std::vector<FakePGroup> pg(4);
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(
              "BGEND 3 256 temperature=0.7 slot_read=1 piggyback=1 pfx=4096 pfx_hash=deadbeef",
              true, true, false, false, false, false, 4, bs, pg),
          "pipe_drain bypass strictly OFF when STRATA_BADMIT_PIGGYBACK_WARM=0");

    std::printf("[Suite 1: Default=0 Invariance] -> PASS\n");
    return true;
}

bool test_suite_2_cmd_parser_and_inv1_inv6_safety() {
    // 1. Valid BGEN / BGENB / BGEND warm commands
    {
        auto p = parse_warm_piggyback_cmd_agx(
            "BGEND 7 512 temperature=0.7 top_p=0.8 slot_read=1 piggyback=1 pfx=8192 pfx_hash=a1b2c3d4", 24);
        CHECK(p.is_bgen_cmd && p.slot == 7 && p.has_slot_read && p.has_piggyback && !p.has_blocker_opt,
              "valid BGEND warm piggyback command parsed");
    }
    // 2. Non-BGEN commands (BADMIT, GEN, BSTOP, BYIELD) rejected
    {
        CHECK(!parse_warm_piggyback_cmd_agx("BADMIT 2 0 1", 24).is_bgen_cmd, "BADMIT rejected");
        CHECK(!parse_warm_piggyback_cmd_agx("GEN 256 slot_read=1", 24).is_bgen_cmd, "GEN rejected");
        CHECK(!parse_warm_piggyback_cmd_agx("BSTOP 3", 24).is_bgen_cmd, "BSTOP rejected");
    }
    // 3. INV-6 blocker options fail closed (img=, logprobs=, pin=, lora_scale=, logit_bias=, prefill=, cvec=, loop_passes=)
    for (const char* blocker : {"img=foo", "embd=bar", "logprobs=5", "pin=1024", "lora_scale=0.0",
                                "logit_bias=1:0.5", "prefill=1", "cvec=1", "loop_passes=2"}) {
        std::string cmd = std::string("BGENB 4 128 slot_read=1 piggyback=1 ") + blocker;
        auto p = parse_warm_piggyback_cmd_agx(cmd, 24);
        CHECK(p.has_blocker_opt, "INV-6 blocker option detected");
    }
    // 3b. Option scan stops at first non key=value token (ASCII prompt tokens)
    {
        auto p = parse_warm_piggyback_cmd_agx("BGEN 4 128 slot_read=1 100,200,300 pin=999", 24);
        CHECK(p.has_slot_read && !p.has_blocker_opt, "option scan stops before prompt body");
    }
    // 4. Out-of-range slot rejected
    {
        auto p = parse_warm_piggyback_cmd_agx("BGEN 24 128 slot_read=1 piggyback=1", 24);
        CHECK(p.slot == -1, "slot >= n_slots rejected");
    }

    // 5. Full INV-1..INV-6 bypass gate tests
    set_env_var("STRATA_BADMIT_PIGGYBACK_WARM", "1");
    reset_env_for_tests();
    std::vector<FakeBSlot> bs(24);
    std::vector<FakePGroup> pg(4);
    // Active decoding peers in groups 0..3 (slots 0..2, 6..8), target slot 5 is idle!
    bs[0].active = true;
    bs[1].active = true;
    pg[0].inflight = true;
    pg[0].S = 2;
    pg[0].rows[0] = 0;
    pg[0].rows[1] = 1;

    const std::string warm_cmd = "BGEND 5 256 slot_read=1 piggyback=1 pfx=4096 pfx_hash=01020304";
    CHECK(serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, false, 4, bs, pg),
          "idle disjoint slot 5 bypasses pipe_drain while slots 0,1 decode in flight");

    // INV-1: active or in-flight target slot MUST NOT bypass
    bs[5].active = true;
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, false, 4, bs, pg),
          "INV-1 rejects active target slot");
    bs[5].active = false;
    pg[1].inflight = true; pg[1].S = 1; pg[1].rows[0] = 5;
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, false, 4, bs, pg),
          "INV-1 rejects slot present in in-flight pipeline group");
    pg[1].inflight = false; pg[1].S = 0;

    // INV-2: commit_pending MUST fail closed unless per-slot GPU commit events prove done!
    bs[5].commit_pending = true;
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, false, 4, bs, pg),
          "INV-2 rejects slot with unconfirmed pending deferred commit");
    auto mock_commit_ready = [](int slot, int n_pipe) noexcept -> bool { return slot == 5 && n_pipe == 4; };
    CHECK(serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, false, 4, bs, pg, +mock_commit_ready),
          "INV-2 allows steady-state warm reuse once per-slot GPU commit events prove done");
    bs[5].commit_pending = false;
    bs[5].shared_kv_release_pending = true;
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, false, 4, bs, pg),
          "INV-2 rejects slot with pending shared_kv release");
    bs[5].shared_kv_release_pending = false;

    // INV-6: pipe_skv_drain / pipe_skv_uploads / in_prompt_read / nan_flush / blocker opt fail closed
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, true, false, false, false, 4, bs, pg),
          "INV-6 fails closed on pipe_skv_drain");
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, true, false, false, 4, bs, pg),
          "INV-6 fails closed on pipe_skv_uploads");
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, true, false, 4, bs, pg),
          "INV-6 fails closed on in_prompt_read");
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(warm_cmd, true, true, false, false, false, true, 4, bs, pg),
          "INV-6 fails closed on nan_flush");
    CHECK(!serve_try_bypass_pipe_drain_warm_agx(
              "BGEND 5 256 slot_read=1 piggyback=1 lora_scale=0.0", true, true, false, false, false, false, 4, bs, pg),
          "INV-6 fails closed on non-default lora_scale");

    set_env_var("STRATA_BADMIT_PIGGYBACK_WARM", nullptr);
    reset_env_for_tests();
    std::printf("[Suite 2: Warm-Delta Parser & INV-1..INV-6 Safety Gate] -> PASS\n");
    return true;
}

bool test_suite_3_piggyback_rd_row_packing_and_boundaries() {
    // 1. 512 remaining tokens, 11 spare rows in group (e.g. 5 decode slots took 5 rows out of 16), cap 16:
    //    Should snap down to compact bucket 8 (not arbitrary 11) to keep graph cardinality tiny!
    CHECK(compute_piggyback_rd_rows_agx(512, 65536, 0, false, 11, 16, 16) == 8,
          "snaps spare=11 to compact bucket 8 for graph cache health");

    // 2. 512 remaining tokens, 16 spare rows, cap 16 -> takes full 16 (512 tok in 32 rounds vs 256!)
    CHECK(compute_piggyback_rd_rows_agx(512, 65536, 0, false, 16, 16, 16) == 16,
          "allocates full 16 rows when spare=16");

    // 3. Exact remaining tail (e.g. 7 tokens left, spare=12) -> takes exact 7 to finish in 1 round!
    CHECK(compute_piggyback_rd_rows_agx(7, 65536, 0, false, 12, 16, 16) == 7,
          "drains exact remaining 7-token tail without extra round");

    // 4. Turn-checkpoint boundary (`rd_ck - p1 = 5`, remaining = 100, spare = 16) -> MUST stop at exact 5!
    CHECK(compute_piggyback_rd_rows_agx(100, 65536, 5, false, 16, 16, 16) == 5,
          "clamps strictly to turn checkpoint boundary rd_ck");

    // 5. #4590 penalty isolation: 6 tokens remaining with penalty active -> takes at most 5 so final token runs solo!
    CHECK(compute_piggyback_rd_rows_agx(6, 65536, 0, true, 16, 16, 16) == 5,
          "#4590 penalty isolation leaves final prompt token solo");
    // Final 1 token remaining with penalty active -> runs 1!
    CHECK(compute_piggyback_rd_rows_agx(1, 65536, 0, true, 16, 16, 16) == 1,
          "final 1 token with penalty runs cleanly");

    // 6. Drafter buffer cap (`pm_drafter_rows() = 8`) strictly respected so slot_mtp_rows never overflows!
    CHECK(compute_piggyback_rd_rows_agx(512, 65536, 0, false, 16, 16, 8) == 8,
          "respects pm_drafter_rows cap strictly");

    std::printf("[Suite 3: Piggyback Row Packing, Turn-Ckpt & #4590 Penalty Boundaries] -> PASS\n");
    return true;
}

bool test_suite_4_dec_async_barrier_env_and_shm_flush() {
    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", "1");
    set_env_var("STRATA_SHM_TOKEN_RING", "1");
    reset_env_for_tests();

    CHECK(env().dec_async_barrier_opt, "STRATA_DEC_ASYNC_BARRIER_OPT=1 parsed");
    CHECK(dec_skip_stdout_flush_agx(/*stdout_written=*/false, /*shm_ring_active=*/true),
          "skips stdout fflush when SHM ring is genuinely active and emitted all tokens");
    CHECK(!dec_skip_stdout_flush_agx(/*stdout_written=*/true, /*shm_ring_active=*/true),
          "MUST flush stdout whenever BDONE/nonfinite/stdout BT was written");
    CHECK(!dec_skip_stdout_flush_agx(/*stdout_written=*/false, /*shm_ring_active=*/false),
          "never skips stdout fflush when SHM ring is inactive or fell back to stdout");

    set_env_var("STRATA_DEC_ASYNC_BARRIER_OPT", nullptr);
    set_env_var("STRATA_SHM_TOKEN_RING", nullptr);
    reset_env_for_tests();
    std::printf("[Suite 4: Decode Async Barrier Env & SHM Flush Gate] -> PASS\n");
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_suite_1_default_zero_invariance() && ok;
    ok = test_suite_2_cmd_parser_and_inv1_inv6_safety() && ok;
    ok = test_suite_3_piggyback_rd_row_packing_and_boundaries() && ok;
    ok = test_suite_4_dec_async_barrier_env_and_shm_flush() && ok;

    std::printf("\n=== agx_warm_piggyback_barrier_test: %s (failures=%d) ===\n",
                ok ? "ALL 4 SUITES PASS" : "FAILED", g_failures);
    return ok ? 0 : 1;
}
