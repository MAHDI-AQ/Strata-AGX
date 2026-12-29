// src/agx/tests/agx_packed_conveyor_64gc_test.cpp
// Standalone CPU unit tests for packed multi-agent prefill conveyor (`STRATA_PF_PACKED_CONVEYOR=1`),
// idle-aware 64/64 & 40/40 GreenCtx (`STRATA_PP_MICRO_GREEN=1`), permanent `STRATA_SLOT_READ_AHEAD=0`
// ban, `3F` 600 MiB park floor, and WDDM `kv_mode==1` DXGI guard + host-mirror isolation.

#define STRATA_BADMIT_CPU_STANDALONE 1
#define STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE 1
#define STRATA_PF_CONVEYOR_CPU_STANDALONE 1
#define STRATA_GREEN_CTX_FORCE_STUB 1

#include "strata/agx/badmit_driver.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/prefill_conveyor_pp4_agx.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

// Reference synthetic multi-agent state-machine verifying 0 cross-tenant bleed across
// packed super-batch dense transforms (M = T_tot) + isolated per-agent stateful updates.
struct FakeAgentState {
    int32_t ple_prev[2] = {-1, -1};
    double  gdn_state = 0.0;
    std::vector<double> kv_cells;
    std::vector<double> out_rows;
};

void run_serial_agent(const std::vector<int64_t>& toks, int64_t pos0, FakeAgentState& st) {
    for (size_t i = 0; i < toks.size(); ++i) {
        const int64_t pos = pos0 + static_cast<int64_t>(i);
        const int32_t tok = static_cast<int32_t>(toks[i]);
        // Row-independent dense transform
        const double x = static_cast<double>(tok) * 0.125 + 1.0;
        // Stateful PLE + GDN + KV
        const double ple = 0.01 * static_cast<double>(st.ple_prev[0] + st.ple_prev[1] + tok);
        st.ple_prev[0] = st.ple_prev[1];
        st.ple_prev[1] = tok;
        st.gdn_state = st.gdn_state * 0.875 + (x + ple);
        if (static_cast<int64_t>(st.kv_cells.size()) <= pos) {
            st.kv_cells.resize(static_cast<size_t>(pos + 1), 0.0);
        }
        st.kv_cells[static_cast<size_t>(pos)] = x * 0.5 + static_cast<double>(pos) * 0.001;
        double kv_sum = 0.0;
        for (int64_t p = 0; p <= pos; ++p) kv_sum += st.kv_cells[static_cast<size_t>(p)];
        // Row-independent output + MoE
        st.out_rows.push_back(st.gdn_state + kv_sum * 0.0001);
    }
}

void test_packed_conveyor_isolation_and_packing() {
    using namespace strata::agx;

    // 1. Default OFF invariant & cap calculation (0 MiB extra VRAM: strictly <= stage_min_T).
    set_env_var("STRATA_PF_PACKED_CONVEYOR", nullptr);
    set_env_var("STRATA_PF_PACKED_CONVEYOR_MAX_T", nullptr);
    prefill_packed_conveyor_reset_for_tests_agx();
    CHECK(!prefill_packed_conveyor_enabled_agx(), "STRATA_PF_PACKED_CONVEYOR defaults to OFF");
    CHECK(prefill_packed_conveyor_cap_agx(4096, false, 1024) == 2048, "default super-batch cap is 2048");
    CHECK(prefill_packed_conveyor_cap_agx(1024, false, 1024) == 1024, "cap never exceeds stage_min_T (0 MiB extra VRAM)");
    CHECK(prefill_packed_conveyor_cap_agx(4096, true, 1024) == 1024, "active decode micro-green shrinks cap to 1024");
    CHECK(prefill_packed_conveyor_cap_agx(4096, true, 512) == 512, "active decode micro-green 512 slice honored");

    set_env_var("STRATA_PF_PACKED_CONVEYOR", "1");
    prefill_packed_conveyor_reset_for_tests_agx();
    CHECK(prefill_packed_conveyor_enabled_agx(), "STRATA_PF_PACKED_CONVEYOR=1 enables packed conveyor");

    // 2. Pack 24 multi-agent segments with odd tails (1, 13, 31, 63, 127, 513, 1025, 2048...)
    //    into <= 1024-tok super-batches across 4 simulated stages and verify EXACT 0-ULP isolation!
    constexpr size_t kAgents = 24;
    const int64_t odd_lens[8] = {1, 13, 31, 63, 127, 513, 1025, 1537};
    std::vector<std::vector<int64_t>> prompts(kAgents);
    std::vector<int64_t> seg_lens(kAgents), seg_pos0(kAgents);
    std::vector<FakeAgentState> serial_st(kAgents), packed_st(kAgents);
    for (size_t a = 0; a < kAgents; ++a) {
        const int64_t len = odd_lens[a % 8];
        const int64_t p0 = static_cast<int64_t>((a % 5) * 17);
        seg_lens[a] = len;
        seg_pos0[a] = p0;
        prompts[a].resize(static_cast<size_t>(len));
        for (int64_t t = 0; t < len; ++t) {
            prompts[a][static_cast<size_t>(t)] = static_cast<int64_t>((a + 1) * 10000 + t * 7 + 3);
        }
        // Pre-seed distinct warm histories per agent to catch any cross-tenant state bleed!
        serial_st[a].gdn_state = static_cast<double>(a + 1) * 13.5;
        packed_st[a].gdn_state = serial_st[a].gdn_state;
        serial_st[a].ple_prev[0] = static_cast<int32_t>(a * 3 + 1);
        serial_st[a].ple_prev[1] = static_cast<int32_t>(a * 3 + 2);
        packed_st[a].ple_prev[0] = serial_st[a].ple_prev[0];
        packed_st[a].ple_prev[1] = serial_st[a].ple_prev[1];
        serial_st[a].kv_cells.assign(static_cast<size_t>(p0), static_cast<double>(a + 1) * 0.25);
        packed_st[a].kv_cells = serial_st[a].kv_cells;

        run_serial_agent(prompts[a], p0, serial_st[a]);
    }

    const int64_t pack_cap = 1024;
    const auto batches = plan_packed_conveyor_batches_agx(seg_lens, seg_pos0, pack_cap);
    CHECK(!batches.empty(), "packed batches non-empty");

    std::vector<int64_t> seen_cursor(kAgents, 0);
    for (const auto& sb : batches) {
        CHECK(sb.total_tokens > 0 && sb.total_tokens <= pack_cap, "super-batch strictly within pack_cap");
        // Batched row-independent dense step at M = T_tot
        std::vector<double> batched_x(static_cast<size_t>(sb.total_tokens), 0.0);
        int64_t check_off = 0;
        for (const auto& sl : sb.slices) {
            CHECK(sl.off == check_off, "slice offsets tightly packed");
            CHECK(sl.seg_c0 == seen_cursor[sl.seg_idx], "strictly monotonic per-agent temporal order");
            CHECK(sl.pos0 == seg_pos0[sl.seg_idx] + sl.seg_c0, "pos0 matches segment offset");
            for (int64_t t = 0; t < sl.n; ++t) {
                const int64_t tok = prompts[sl.seg_idx][static_cast<size_t>(sl.seg_c0 + t)];
                batched_x[static_cast<size_t>(sl.off + t)] = static_cast<double>(tok) * 0.125 + 1.0;
            }
            check_off += sl.n;
            seen_cursor[sl.seg_idx] += sl.n;
        }
        CHECK(check_off == sb.total_tokens, "sum of slice lengths equals total_tokens");
        // Isolated stateful loop per slice against per-agent state
        for (const auto& sl : sb.slices) {
            FakeAgentState& st = packed_st[sl.seg_idx];
            for (int64_t t = 0; t < sl.n; ++t) {
                const int64_t pos = sl.pos0 + t;
                const int32_t tok = static_cast<int32_t>(prompts[sl.seg_idx][static_cast<size_t>(sl.seg_c0 + t)]);
                const double x = batched_x[static_cast<size_t>(sl.off + t)];
                const double ple = 0.01 * static_cast<double>(st.ple_prev[0] + st.ple_prev[1] + tok);
                st.ple_prev[0] = st.ple_prev[1];
                st.ple_prev[1] = tok;
                st.gdn_state = st.gdn_state * 0.875 + (x + ple);
                if (static_cast<int64_t>(st.kv_cells.size()) <= pos) {
                    st.kv_cells.resize(static_cast<size_t>(pos + 1), 0.0);
                }
                st.kv_cells[static_cast<size_t>(pos)] = x * 0.5 + static_cast<double>(pos) * 0.001;
                double kv_sum = 0.0;
                for (int64_t p = 0; p <= pos; ++p) kv_sum += st.kv_cells[static_cast<size_t>(p)];
                st.out_rows.push_back(st.gdn_state + kv_sum * 0.0001);
            }
        }
    }

    for (size_t a = 0; a < kAgents; ++a) {
        CHECK(seen_cursor[a] == seg_lens[a], "every token of every agent processed");
        CHECK(packed_st[a].gdn_state == serial_st[a].gdn_state, "exact 0-ULP GDN state isolation");
        CHECK(packed_st[a].ple_prev[0] == serial_st[a].ple_prev[0] &&
                  packed_st[a].ple_prev[1] == serial_st[a].ple_prev[1],
              "exact PLE prev isolation");
        CHECK(packed_st[a].kv_cells == serial_st[a].kv_cells, "exact KV cache isolation (0 cross-tenant bleed)");
        CHECK(packed_st[a].out_rows == serial_st[a].out_rows, "exact 0-ULP output row isolation");
    }

    // 3. Eligibility contract guards (PP4, PP2, single-stage, pf_dm16, vision, DF2 taps, aliasing).
    PackedConveyorEligibility ok{};
    ok.enabled = true;
    ok.stage_count = 4;
    ok.seg_count = 24;
    ok.fused_experts_ok = true;
    ok.buffers_ready = true;
    ok.sessions_disjoint = true;
    CHECK(prefill_packed_conveyor_eligible_agx(ok), "PP4 24-agent cohort eligible");

    auto test_guard = [&](auto mutate, const char* label) {
        PackedConveyorEligibility bad = ok;
        mutate(bad);
        CHECK(!prefill_packed_conveyor_eligible_agx(bad), label);
    };
    test_guard([](auto& e) { e.enabled = false; }, "disabled rejected");
    test_guard([](auto& e) { e.pf_dm16 = true; }, "pf_dm16 rejected");
    test_guard([](auto& e) { e.has_vision = true; }, "vision rejected");
    test_guard([](auto& e) { e.has_taps = true; }, "DFlash2 taps rejected");
    test_guard([](auto& e) { e.pf_alias_gdn_qsa = true; }, "STRATA_PF_ALIAS rejected");
    test_guard([](auto& e) { e.pf_r16 = true; }, "pf_r16 rejected");
    test_guard([](auto& e) { e.has_cvec = true; }, "cvec rejected");
    test_guard([](auto& e) { e.has_loop = true; }, "loop adapter rejected");
    test_guard([](auto& e) { e.kva_on = true; }, "STRATA_KVA rejected");
    test_guard([](auto& e) { e.has_peer = true; }, "peer GPU rejected");
    test_guard([](auto& e) { e.sessions_disjoint = false; }, "colliding sessions rejected");
    test_guard([](auto& e) { e.seg_count = 1; }, "single segment rejected");
    test_guard([](auto& e) { e.stage_count = 0; }, "0 stages rejected");

    PackedConveyorEligibility pp2 = ok;
    pp2.stage_count = 2;
    CHECK(prefill_packed_conveyor_eligible_agx(pp2), "PP2 eligible");

    set_env_var("STRATA_PF_PACKED_CONVEYOR", nullptr);
    prefill_packed_conveyor_reset_for_tests_agx();
}

void test_idle_aware_64_64_green_ctx_and_gates() {
    using namespace strata::agx;

    // 1. Symmetric SM partition plans: 4090 (sm_89, 128 SMs) -> 64/64; 3090 (sm_86, 82 SMs) -> 40/40.
    const auto p4090 = pp_micro_green_plan_sms_agx(128, 8, 9);
    CHECK(p4090.valid && p4090.prefill_sms == 64 && p4090.decode_sms == 64, "4090 sm_89 -> 64 PF / 64 DEC");
    const auto p3090 = pp_micro_green_plan_sms_agx(82, 8, 6);
    CHECK(p3090.valid && p3090.prefill_sms == 40 && p3090.decode_sms == 40, "3090 sm_86 -> 40 PF / 40 DEC");
    const auto p_old = pp_micro_green_plan_sms_agx(68, 7, 5);
    CHECK(!p_old.valid, "sm_75 declined");

    // 2. Resolver precedence: explicit base_req > STRATA_SM86_GREEN_CTX > STRATA_PP_MICRO_GREEN.
    CHECK(green_resolve_prefill_sms_from_spec_agx(0, nullptr, 128, 8, 9, false) == 0, "default OFF -> 0 SMs");
    CHECK(green_resolve_prefill_sms_from_spec_agx(0, nullptr, 128, 8, 9, true) == 64, "pp_micro_green 4090 -> 64 SMs");
    CHECK(green_resolve_prefill_sms_from_spec_agx(0, nullptr, 82, 8, 6, true) == 40, "pp_micro_green 3090 -> 40 SMs");
    CHECK(green_resolve_prefill_sms_from_spec_agx(32, nullptr, 128, 8, 9, true) == 32, "explicit base_req wins");

    // 3. Idle-aware GreenCtx binding: 0 active slots -> full 128/82 SMs (false); >=1 slot -> 64/64 (true)!
    CHECK(!green_idle_aware_bind_prefill_agx(true, true, false, false), "idle (0 slots) stays on full SMs");
    CHECK(green_idle_aware_bind_prefill_agx(true, true, true, false), "batch_on -> binds 64/64 prefill_cs");
    CHECK(green_idle_aware_bind_prefill_agx(true, true, false, true), "pipe_inflight -> binds 64/64 prefill_cs");
    CHECK(green_idle_aware_bind_prefill_agx(true, true, true, true), "both active -> binds 64/64 prefill_cs");
    CHECK(!green_idle_aware_bind_prefill_agx(true, false, true, true), "inactive green pool never binds");

    // 4. Preemptible 512/1024 slice config + env toggle.
    set_env_var("STRATA_PP_MICRO_GREEN", nullptr);
    set_env_var("STRATA_PP_MICRO_GREEN_SLICE", nullptr);
    set_env_var("STRATA_BADMIT_CONC_GREEN", nullptr);
    pp_micro_green_reset_for_tests_agx();
    CHECK(!pp_micro_green_enabled_agx(), "STRATA_PP_MICRO_GREEN defaults to OFF");
    CHECK(!badmit_conc_green_env_agx(), "badmit_conc_green defaults to OFF");

    set_env_var("STRATA_PP_MICRO_GREEN", "1");
    pp_micro_green_reset_for_tests_agx();
    CHECK(pp_micro_green_enabled_agx(), "STRATA_PP_MICRO_GREEN=1 enabled");
    CHECK(pp_micro_green_slice_tokens_agx() == 1024, "default preemptible slice is 1024");
    CHECK(badmit_conc_green_env_agx(), "STRATA_PP_MICRO_GREEN=1 enables badmit_conc_green_env_agx");
    CHECK(badmit_effective_max_inline_agx(8) == 24, "STRATA_PP_MICRO_GREEN=1 widens C++ BADMIT max inline to 24");

    set_env_var("STRATA_PP_MICRO_GREEN", "512");
    pp_micro_green_reset_for_tests_agx();
    CHECK(pp_micro_green_slice_tokens_agx() == 512, "STRATA_PP_MICRO_GREEN=512 selects 512 slice");

    // 5. Permanent STRATA_SLOT_READ_AHEAD=0 ban + pfx>0 / from_ckpt unblock under pp_micro_green.
    BadmitConcGreenGateInput gi{};
    gi.env_enabled = true;
    gi.batch_admit_enabled = true;
    gi.piped = true;
    gi.n_pipe = 4;
    gi.green_pool_active = true;
    gi.green_streams_distinct = true;
    gi.piped_concurrent_ok = true;
    gi.header_valid = true;
    gi.cohort_k = 24;
    gi.all_slots_disjoint = true;
    CHECK(evaluate_badmit_conc_green_gate_agx(gi).allow_concurrent, "clean gate allows concurrent GreenCtx");

    gi.slot_read_ahead_on = true;
    const auto banned = evaluate_badmit_conc_green_gate_agx(gi);
    CHECK(!banned.allow_concurrent && std::strcmp(banned.reason, "slot_read_ahead_banned") == 0,
          "STRATA_SLOT_READ_AHEAD=1 permanently rejected");
    gi.slot_read_ahead_on = false;

    gi.any_stream_capturing = true;
    CHECK(!evaluate_badmit_conc_green_gate_agx(gi).allow_concurrent, "CUDA Graph capture rejected");

    // Cohort gate: legacy blocks warm pfx & from_ckpt; pp_micro_green unblocks both!
    BadmitConcGreenCohortInput ci{};
    ci.n_valid_tickets = 12;
    ci.any_warm_pfx = true;
    ci.any_from_ckpt = true;
    CHECK(!evaluate_badmit_conc_green_cohort_agx(ci).allow_concurrent, "legacy blocks from_ckpt/warm_pfx");
    ci.allow_warm_pfx = true;
    ci.allow_async_ckpt = true;
    CHECK(evaluate_badmit_conc_green_cohort_agx(ci).allow_concurrent, "pp_micro_green unblocks warm pfx & async from_ckpt");
    ci.vision_cohort = true;
    CHECK(!evaluate_badmit_conc_green_cohort_agx(ci).allow_concurrent, "vision still fails closed");

    // #385732 cross-GC capture fence check
    int s1 = 1, s2 = 2;
    CHECK(green_cross_ctx_fence_check_agx(&s1, &s2, false, false) == GreenCrossCtxFenceStatus::kOk, "disjoint non-capturing streams OK");
    CHECK(green_cross_ctx_fence_check_agx(&s1, &s2, true, false) == GreenCrossCtxFenceStatus::kCaptureActive, "src capturing rejected");
    CHECK(green_cross_ctx_fence_check_agx(&s1, &s2, false, true) == GreenCrossCtxFenceStatus::kCaptureActive, "dst capturing rejected");
    CHECK(green_cross_ctx_fence_check_agx(&s1, &s1, false, false) == GreenCrossCtxFenceStatus::kSameStreamAlias, "aliased stream rejected");

    set_env_var("STRATA_PP_MICRO_GREEN", nullptr);
    set_env_var("STRATA_PP_MICRO_GREEN_SLICE", nullptr);
    pp_micro_green_reset_for_tests_agx();
}

void test_ks70a_3f_floor_and_kv_mode1_guard() {
    using namespace strata::agx;

    // 1. Device 1 (3F) default park floor lowered 1200 -> 600 MiB (equal across all 4 GPUs).
    CHECK(contig_parse_park_floor_mib_agx("", 0) == 600, "dev 0 default park floor == 600 MiB");
    CHECK(contig_parse_park_floor_mib_agx("", 1) == 600, "dev 1 (3F) default park floor lowered to 600 MiB");
    CHECK(contig_parse_park_floor_mib_agx("", 2) == 600, "dev 2 default park floor == 600 MiB");
    CHECK(contig_parse_park_floor_mib_agx("", 3) == 600, "dev 3 default park floor == 600 MiB");
    CHECK(contig_parse_park_floor_mib_agx("600,900,600,600", 1) == 900, "explicit per-dev override still honored");

    // 2. WDDM kv_mode==1 DXGI wall guard: min_free_mib >= 1350 && pool_mib <= 512 && host_present && map_valid.
    CHECK(contig_kv_mode1_policy_ok_agx(1350, 512, true, true), "exact boundary 1350 MiB free & 512 MiB pool allowed");
    CHECK(contig_kv_mode1_policy_ok_agx(1600, 256, true, true), "generous free & smaller pool allowed");
    CHECK(!contig_kv_mode1_policy_ok_agx(1349, 512, true, true), "below 1350 MiB free rejected (DXGI wall)");
    CHECK(!contig_kv_mode1_policy_ok_agx(1200, 512, true, true), "1200 MiB free rejected");
    CHECK(!contig_kv_mode1_policy_ok_agx(1350, 513, true, true), "above 512 MiB pool rejected");
    CHECK(!contig_kv_mode1_policy_ok_agx(1350, 512, false, true), "missing st.host mirror rejected");
    CHECK(!contig_kv_mode1_policy_ok_agx(1350, 512, true, false), "invalid KvStreamMap rejected");

    // 3. ContigSnapshotKey::kv_mode isolation + host_kv_blob mirror isolation (0 B VRAM, 0 bleed).
    ContigSnapshotKey k0{};
    k0.prefix_hash_lo = 0x11223344ULL;
    k0.prefix_hash_hi = 0x55667788ULL;
    k0.prefix_len = 4096;
    k0.kv_mode = 0;
    k0.stage_idx = 1;
    ContigSnapshotKey k1 = k0;
    k1.kv_mode = 1;
    CHECK(!(k0 == k1), "kv_mode=0 and kv_mode=1 keys never alias");
    CHECK(ContigSnapshotKeyHash{}(k0) != ContigSnapshotKeyHash{}(k1), "kv_mode participates in key hash");

    ContigSnapshotEntry entry{};
    entry.key = k1;
    const uint64_t rbytes[2] = {128, 64};
    CHECK(contig_compute_slab_layout(rbytes, 2, entry.host_layout), "host slab layout computed");
    entry.host_kv_blob.assign(static_cast<size_t>(entry.host_layout.total_bytes), 0);
    std::memset(entry.host_kv_blob.data() + entry.host_layout.offsets[0], 0xA5, 128);
    std::memset(entry.host_kv_blob.data() + entry.host_layout.offsets[1], 0x5A, 64);
    CHECK(entry.host_region_ptr(0) != nullptr && entry.host_region_ptr(1) != nullptr, "host mirror regions accessible");
    CHECK(static_cast<const uint8_t*>(entry.host_region_ptr(0))[0] == 0xA5, "region 0 isolated");
    CHECK(static_cast<const uint8_t*>(entry.host_region_ptr(1))[0] == 0x5A, "region 1 isolated");
    CHECK(entry.host_kv_blob[128] == 0x00, "padding gap untouched (0 bleed)");
    CHECK(entry.host_region_ptr(2) == nullptr, "out-of-range region returns nullptr");
}

}  // namespace

int main() {
    test_packed_conveyor_isolation_and_packing();
    test_idle_aware_64_64_green_ctx_and_gates();
    test_ks70a_3f_floor_and_kv_mode1_guard();
    if (g_fail > 0) {
        std::fprintf(stderr, "agx_packed_conveyor_64gc_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("agx_packed_conveyor_64gc_test: ALL PASS\n");
    return 0;
}
