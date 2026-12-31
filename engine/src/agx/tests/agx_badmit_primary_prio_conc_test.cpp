// src/agx/tests/agx_badmit_primary_prio_conc_test.cpp
// Standalone C++20 CPU unit tests for Primary-Context Prioritized Concurrent BADMIT:
//   1. Opt-in env gates (STRATA_BADMIT_CONC_PRIO, STRATA_CONC_PRIO_SLICE, STRATA_BADMIT_CONC_ALLOW_WARM_CKPT)
//   2. Pre-drain primary-prio gate + all_resident & own-buffer (no_borrow) fail-closed refusal
//   3. Conveyor-only run_sc_prefill gate (forbidding sp.run_multi()->lm_run() cudaMalloc deadlock)
//   4. 8-site pf_s_k stream abstraction + pre-fence & post-fence with green_pool == nullptr
//   5. slot_poll_draft_fn strictly BEFORE slot_has_wide_job ordering
//   6. Multi-turn warm-prefix / async checkpoint unlock (park_per_device_ring + non-null dec_s_k)

#define STRATA_BADMIT_CPU_STANDALONE 1

#include "strata/agx/badmit_driver.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #cond, (msg));     \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

strata::agx::BadmitConcGreenGateInput make_valid_primary_prio_gate() {
    strata::agx::BadmitConcGreenGateInput in{};
    in.env_enabled            = true;
    in.batch_admit_enabled    = true;
    in.piped                  = true;
    in.n_pipe                 = 4;
    in.green_pool_active      = false;
    in.primary_prio           = true;
    in.green_streams_distinct = true;
    in.piped_concurrent_ok    = true;
    in.no_borrow              = true;
    in.all_resident           = true;
    in.conveyor_pp4_ok        = true;
    in.shared_kv_pool_on      = false;
    in.lora_d2d_slabs_on      = false;
    in.pf_cuda_graph_on       = false;
    in.gdn_cow_fork_on        = false;
    in.slot_elastic_on        = false;
    in.slot_read_ahead_on     = false;
    in.pipeline_busy_blocker  = false;
    in.any_stream_capturing   = false;
    in.header_valid           = true;
    in.cohort_k               = 3;
    in.all_slots_disjoint     = true;
    return in;
}

void test_env_and_slice_resolver() {
    using namespace strata::agx;

    set_env_var("STRATA_BADMIT_CONC_PRIO", nullptr);
    set_env_var("STRATA_BADMIT_CONC_ALLOW_WARM_CKPT", nullptr);
    set_env_var("STRATA_CONC_PRIO_SLICE", nullptr);

    CHECK(!badmit_conc_prio_env_agx(), "STRATA_BADMIT_CONC_PRIO defaults OFF");
    CHECK(!badmit_conc_allow_warm_ckpt_env_agx(), "STRATA_BADMIT_CONC_ALLOW_WARM_CKPT defaults OFF");
    CHECK(badmit_conc_prio_slice_env_agx() == 0, "STRATA_CONC_PRIO_SLICE defaults 0");

    set_env_var("STRATA_BADMIT_CONC_PRIO", "1");
    set_env_var("STRATA_BADMIT_CONC_ALLOW_WARM_CKPT", "1");
    set_env_var("STRATA_CONC_PRIO_SLICE", "1024");
    CHECK(badmit_conc_prio_env_agx(), "STRATA_BADMIT_CONC_PRIO=1 enables");
    CHECK(badmit_conc_allow_warm_ckpt_env_agx(), "STRATA_BADMIT_CONC_ALLOW_WARM_CKPT=1 enables");
    CHECK(badmit_conc_prio_slice_env_agx() == 1024, "STRATA_CONC_PRIO_SLICE=1024 parses");

    set_env_var("STRATA_CONC_PRIO_SLICE", "2048");
    CHECK(badmit_conc_prio_slice_env_agx() == 2048, "STRATA_CONC_PRIO_SLICE=2048 parses");

    set_env_var("STRATA_CONC_PRIO_SLICE", "-128");
    CHECK(badmit_conc_prio_slice_env_agx() == 0, "negative slice disables");

    // Solo prefill (share_blocked=false) MUST stay at full base_cap=4096.
    CHECK(badmit_conc_resolve_slice_cap_agx(4096, false, false, 1024, 1024) == 4096,
          "solo prefill ignores STRATA_CONC_PRIO_SLICE");
    CHECK(badmit_conc_resolve_slice_cap_agx(4096, true, false, 1024, 2048) == 2048,
          "concurrent prefill honors STRATA_CONC_PRIO_SLICE=2048 without crushing to 1024");
    CHECK(badmit_conc_resolve_slice_cap_agx(4096, true, false, 1024, 1024) == 1024,
          "concurrent prefill honors STRATA_CONC_PRIO_SLICE=1024");
    CHECK(badmit_conc_resolve_slice_cap_agx(4096, true, true, 512, 1024) == 512,
          "takes minimum when both micro-green and prio slice are active");

    set_env_var("STRATA_BADMIT_CONC_PRIO", nullptr);
    set_env_var("STRATA_BADMIT_CONC_ALLOW_WARM_CKPT", nullptr);
    set_env_var("STRATA_CONC_PRIO_SLICE", nullptr);
}

void test_primary_prio_gate_and_refusals() {
    using namespace strata::agx;

    // Happy path: zero static Green Contexts, primary-context prioritized concurrent BADMIT.
    {
        const auto d = evaluate_badmit_conc_green_gate_agx(make_valid_primary_prio_gate());
        CHECK(d.allow_concurrent, "primary-prio happy path must allow concurrent BADMIT");
        CHECK(std::string(d.reason) == "ok", "happy path reason is ok");
    }

    // Both green_pool_active=false and primary_prio=false must fail closed.
    {
        auto in = make_valid_primary_prio_gate();
        in.primary_prio = false;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "neither green nor primary-prio must refuse");
        CHECK(std::string(d.reason) == "green_ctx_inactive", "refusal reason");
    }

    // Own-buffer refusal: lend_first >= 0 or any pf_parts.first >= 0 (no_borrow=false).
    {
        auto in = make_valid_primary_prio_gate();
        in.no_borrow = false;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "borrowed prefill slots must refuse");
        CHECK(std::string(d.reason) == "prefill_borrow_active", "borrow refusal reason");
    }

    // all_resident refusal: non-resident expert on any stage [0..n_pipe-1].
    {
        auto in = make_valid_primary_prio_gate();
        in.all_resident = false;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "non-resident experts must refuse");
        CHECK(std::string(d.reason) == "experts_not_all_resident", "residency refusal reason");
    }

    // Conveyor-off refusal under primary-prio (would risk lm_run cudaMalloc deadlock).
    {
        auto in = make_valid_primary_prio_gate();
        in.conveyor_pp4_ok = false;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "primary-prio requires conveyor PP4");
        CHECK(std::string(d.reason) == "conveyor_pp4_off", "conveyor refusal reason");
    }

    // Stream alias refusal (pf_s == dec_s).
    {
        auto in = make_valid_primary_prio_gate();
        in.green_streams_distinct = false;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "aliased pf_s == dec_s must refuse");
        CHECK(std::string(d.reason) == "green_streams_not_distinct", "stream alias reason");
    }

    // Shared KV pool refusal (kv_mode==1 / shared KV pool).
    {
        auto in = make_valid_primary_prio_gate();
        in.shared_kv_pool_on = true;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "shared KV pool must refuse");
        CHECK(std::string(d.reason) == "shared_kv_pool_on", "shared KV refusal reason");
    }

    // Prefill CUDA Graph refusal.
    {
        auto in = make_valid_primary_prio_gate();
        in.pf_cuda_graph_on = true;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "pf_cuda_graph must refuse");
        CHECK(std::string(d.reason) == "pf_cuda_graph_on", "pf_cuda_graph refusal reason");
    }

    // Active CUDA Graph capture refusal.
    {
        auto in = make_valid_primary_prio_gate();
        in.any_stream_capturing = true;
        const auto d = evaluate_badmit_conc_green_gate_agx(in);
        CHECK(!d.allow_concurrent, "active CUDA Graph capture must refuse");
        CHECK(std::string(d.reason) == "cross_gc_graph_capture_active", "capture refusal reason");
    }
}

void test_lm_run_conveyor_refusal() {
    using namespace strata::agx;

    // Single-seg and multi-seg cohorts both eligible when conveyor is on & valid.
    CHECK(badmit_conc_sc_conveyor_eligible_agx(true, true, false, true, 1u, true),
          "1-seg concurrent conveyor eligible");
    CHECK(badmit_conc_sc_conveyor_eligible_agx(true, true, false, true, 4u, true),
          "4-seg concurrent conveyor eligible");

    // Any disqualifier MUST fail closed (triggering pipe_drain() rather than lm_run()).
    CHECK(!badmit_conc_sc_conveyor_eligible_agx(false, true, false, true, 2u, true),
          "single-stage refuses concurrent conveyor");
    CHECK(!badmit_conc_sc_conveyor_eligible_agx(true, false, false, true, 2u, true),
          "disabled conveyor_pp4 refuses (prevents lm_run cudaMalloc deadlock)");
    CHECK(!badmit_conc_sc_conveyor_eligible_agx(true, true, true, true, 2u, true),
          "vision cohort refuses concurrent conveyor");
    CHECK(!badmit_conc_sc_conveyor_eligible_agx(true, true, false, false, 2u, true),
          "pre_cow_ok=false refuses concurrent conveyor");
    CHECK(!badmit_conc_sc_conveyor_eligible_agx(true, true, false, true, 0u, true),
          "empty sc_segs refuses concurrent conveyor");
    CHECK(!badmit_conc_sc_conveyor_eligible_agx(true, true, false, true, 2u, false),
          "invalid seg refuses concurrent conveyor");
}

void test_pf_stream_abstraction_and_post_fence_without_green_pool() {
    using namespace strata::agx;

    int pf_tok[4] = {10, 11, 12, 13};
    int dec_tok[4] = {20, 21, 22, 23};
    int gc_tok[4] = {30, 31, 32, 33};

    // Primary-Context mode: green_pf_streams is EMPTY (green_pool == nullptr).
    BadmitConcStreamsAgx ps{};
    ps.primary_prio = true;
    ps.primary_pf_streams = {&pf_tok[0], &pf_tok[1], &pf_tok[2], &pf_tok[3]};

    CHECK(!ps.has_green_streams(4u), "no green pool streams in primary-prio mode");
    CHECK(ps.has_primary_streams(4u), "primary streams ready across 4 stages");
    CHECK(ps.has_conc_streams(), "has_conc_streams() true even with green_pool == nullptr");
    CHECK(ps.has_conc_streams(4u), "has_conc_streams(4) true");
    for (size_t k = 0; k < 4u; ++k) {
        CHECK(ps.stage_prefill_stream(k, /*green_bound=*/false) == &pf_tok[k],
              "stage_prefill_stream resolves primary pf_s_k");
    }

    // Verify pre-fence (dec_s_k -> pf_s_k, slots 0..3) AND post-fence (pf_s_k -> dec_s_k, slots 8..11)
    // NEVER skip when green_pool == nullptr.
    struct FenceRec {
        int slot;
        int dev;
        void* src;
        void* dst;
    };
    std::vector<FenceRec> pre_log, post_log;
    const bool pre_ok = badmit_conc_fence_all_stages_agx(
        ps, 4u, /*green_bound=*/false, /*post_fence=*/false,
        [](size_t k) -> int { return static_cast<int>(k); },
        [&](size_t k) -> void* { return &dec_tok[k]; },
        [&](int slot, int dev, void* src, void* dst, void*) -> bool {
            pre_log.push_back({slot, dev, src, dst});
            return true;
        });
    CHECK(pre_ok && pre_log.size() == 4u, "pre-fence covers all 4 stages");
    for (size_t k = 0; k < 4u; ++k) {
        CHECK(pre_log[k].slot == static_cast<int>(k), "pre-fence slot index");
        CHECK(pre_log[k].src == &dec_tok[k] && pre_log[k].dst == &pf_tok[k],
              "pre-fence orders dec_s_k -> pf_s_k");
    }

    const bool post_ok = badmit_conc_fence_all_stages_agx(
        ps, 4u, /*green_bound=*/false, /*post_fence=*/true,
        [](size_t k) -> int { return static_cast<int>(k); },
        [&](size_t k) -> void* { return &dec_tok[k]; },
        [&](int slot, int dev, void* src, void* dst, void*) -> bool {
            post_log.push_back({slot, dev, src, dst});
            return true;
        });
    CHECK(post_ok && post_log.size() == 4u, "post-fence MUST fire on all 4 stages with green_pool == nullptr");
    for (size_t k = 0; k < 4u; ++k) {
        CHECK(post_log[k].slot == 8 + static_cast<int>(k), "post-fence slot index 8+k");
        CHECK(post_log[k].src == &pf_tok[k] && post_log[k].dst == &dec_tok[k],
              "post-fence orders pf_s_k -> dec_s_k");
    }

    // Aliased stream on any stage MUST fail closed.
    const bool alias_ok = badmit_conc_fence_all_stages_agx(
        ps, 4u, false, false,
        [](size_t k) -> int { return static_cast<int>(k); },
        [&](size_t k) -> void* { return (k == 2u) ? &pf_tok[2] : &dec_tok[k]; },
        [](int, int, void*, void*, void*) -> bool { return true; });
    CHECK(!alias_ok, "aliased pf_s_2 == dec_s_2 must fail closed");

    // Missing stream or primary_prio=false with empty green_pf_streams MUST fail closed.
    ps.primary_pf_streams[3] = nullptr;
    CHECK(!ps.has_conc_streams(4u), "null stage stream fails has_conc_streams");
    ps.primary_pf_streams[3] = &pf_tok[3];
    ps.primary_prio = false;
    CHECK(!ps.has_conc_streams(4u), "primary_prio=false without green streams fails has_conc_streams");

    // Green-Context mode: green_bound=true selects green stream; idle-aware green_bound=false selects primary stream.
    ps.green_pf_streams = {&gc_tok[0], &gc_tok[1], &gc_tok[2], &gc_tok[3]};
    CHECK(ps.has_green_streams(4u) && ps.has_conc_streams(4u), "green pool mode active");
    CHECK(ps.stage_prefill_stream(1u, true) == &gc_tok[1], "green_bound=true picks green stream");
    CHECK(ps.stage_prefill_stream(1u, false) == &pf_tok[1], "green_bound=false picks primary stream");
}

void test_slot_poll_before_wide_job_order() {
    using namespace strata::agx;

    const std::vector<int> slots = {2, -1, 5, 7};
    bool wide_pending[16] = {};
    wide_pending[2] = true;
    wide_pending[7] = true;

    std::vector<std::string> trace;
    BadmitConcGreenCohortInput cin{};
    cin.n_valid_tickets = 3;
    bool settle_err = false;

    const auto dec = badmit_conc_settle_and_eval_cohort_agx(
        slots.size(), /*pmtp=*/true, /*check_wide_mtp=*/true, cin,
        [&](size_t i) -> int { return slots[i]; },
        [&](int b) -> bool {
            trace.push_back("poll:" + std::to_string(b));
            wide_pending[b] = false;  // settling idle slot draft clears its finished wide job
            return true;
        },
        [&](int b) -> bool {
            trace.push_back("wide:" + std::to_string(b));
            return wide_pending[b];
        },
        settle_err);

    CHECK(!settle_err, "draft settle succeeded");
    CHECK(!cin.any_mtp_busy, "settled idle drafts must not flag any_mtp_busy");
    CHECK(dec.allow_concurrent, "cohort proceeds concurrently after settling idle target drafts");
    CHECK(trace.size() == 6u, "3 polls + 3 wide checks");
    CHECK(trace[0] == "poll:2" && trace[1] == "poll:5" && trace[2] == "poll:7",
          "all slot_poll_draft_fn calls happen first");
    CHECK(trace[3] == "wide:2" && trace[4] == "wide:5" && trace[5] == "wide:7",
          "all slot_has_wide_job checks happen strictly after poll");

    // Genuinely still-busy wide MTP job after poll MUST still fail closed.
    BadmitConcGreenCohortInput cin2{};
    cin2.n_valid_tickets = 1;
    const auto dec2 = badmit_conc_settle_and_eval_cohort_agx(
        1u, true, true, cin2,
        [](size_t) -> int { return 4; },
        [](int) -> bool { return true; },
        [](int) -> bool { return true; },
        settle_err);
    CHECK(!settle_err && cin2.any_mtp_busy && !dec2.allow_concurrent,
          "genuinely busy wide MTP still fails closed");
    CHECK(std::string(dec2.reason) == "mtp_wide_busy", "mtp_wide_busy reason");

    // Poll error short-circuits before wide check and sets draft_settle_err_out.
    bool wide_called = false;
    BadmitConcGreenCohortInput cin3{};
    cin3.n_valid_tickets = 1;
    const auto dec3 = badmit_conc_settle_and_eval_cohort_agx(
        1u, true, true, cin3,
        [](size_t) -> int { return 4; },
        [](int) -> bool { return false; },
        [&](int) -> bool { wide_called = true; return false; },
        settle_err);
    CHECK(settle_err && !dec3.allow_concurrent && !wide_called,
          "draft settle error aborts cleanly before wide check");
}

void test_warm_ckpt_unlock_and_dec_stream_nonnull() {
    using namespace strata::agx;

    // Multi-turn warm-prefix + async checkpoint cohort unlock.
    {
        BadmitConcGreenCohortInput cin{};
        cin.n_valid_tickets = 4;
        cin.any_warm_pfx = true;
        cin.any_from_ckpt = true;
        cin.allow_warm_pfx = false;
        cin.allow_async_ckpt = false;
        CHECK(!evaluate_badmit_conc_green_cohort_agx(cin).allow_concurrent,
              "default off blocks warm/ckpt concurrent cohort");

        cin.allow_warm_pfx = true;
        cin.allow_async_ckpt = true;
        const auto d = evaluate_badmit_conc_green_cohort_agx(cin);
        CHECK(d.allow_concurrent && std::string(d.reason) == "ok",
              "STRATA_BADMIT_CONC_ALLOW_WARM_CKPT=1 unlocks warm/ckpt concurrent cohort");
    }

    // generate_badmit_agx.cpp:179,193 park_per_device_ring + gdn_l2_compressed policy.
    int dummy_stream = 1;
    CHECK(badmit_conc_warm_ckpt_async_allowed_agx(
              /*badmit_piggyback_warm=*/false, /*pp_micro_green=*/false, /*allow_warm_ckpt_env=*/true,
              &dummy_stream, /*ckpt_dev_tag=*/42u, /*park_per_device_ring=*/true,
              /*has_gdn_defer=*/false, /*gdn_cow_fork=*/false, /*replay_ssm_no_dl=*/false,
              /*gdn_l2_compressed=*/false),
          "park_per_device_ring + dev_tag!=0 allowed asynchronously (joined by conversation_checkpoint_join)");

    CHECK(!badmit_conc_warm_ckpt_async_allowed_agx(
              false, false, true, &dummy_stream, /*ckpt_dev_tag=*/42u, /*park_per_device_ring=*/false,
              false, false, false, false),
          "non-ring dev_tag!=0 MUST still fail closed");

    CHECK(!badmit_conc_warm_ckpt_async_allowed_agx(
              false, false, true, &dummy_stream, 0u, true, false, false, false, /*gdn_l2_compressed=*/true),
          "gdn_l2_compressed checkpoint MUST fail closed to sync decompressing restore");

    CHECK(!badmit_conc_warm_ckpt_async_allowed_agx(
              false, false, true, nullptr, 0u, true, false, false, false, false),
          "null vk_stream MUST fail closed");

    CHECK(!badmit_conc_warm_ckpt_async_allowed_agx(
              false, false, false, &dummy_stream, 0u, true, false, false, false, false),
          "all enable flags off MUST refuse");

    // shared_kv_truncate stream check: NEVER nullptr.
    CHECK(!badmit_conc_shared_kv_truncate_stream_ok_agx(true, true, nullptr),
          "shared_kv_truncate MUST reject nullptr stream");
    CHECK(badmit_conc_shared_kv_truncate_stream_ok_agx(true, true, &dummy_stream),
          "shared_kv_truncate accepts explicit non-null dec_s_k");
    CHECK(badmit_conc_shared_kv_truncate_stream_ok_agx(false, false, nullptr),
          "non-shared-kv slot does not require truncate");
}

}  // namespace

int main() {
    test_env_and_slice_resolver();
    test_primary_prio_gate_and_refusals();
    test_lm_run_conveyor_refusal();
    test_pf_stream_abstraction_and_post_fence_without_green_pool();
    test_slot_poll_before_wide_job_order();
    test_warm_ckpt_unlock_and_dec_stream_nonnull();

    if (g_fails != 0) {
        std::fprintf(stderr, "agx_badmit_primary_prio_conc_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("agx_badmit_primary_prio_conc_test: ALL PASSED\n");
    return 0;
}
