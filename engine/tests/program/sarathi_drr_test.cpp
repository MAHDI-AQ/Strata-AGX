// tests/program/sarathi_drr_test.cpp - Host unit tests for DRR/Sarathi:
//   - Whole-chunk Sarathi quantum snapping (4096-grid, PP4=8192 / PP2=4096)
//   - `prefill_run_conveyor_pp4_agx` whole-chunk slicing, Stage0/pos0/ple_prev invariants & solo 0% bypass
//   - `badmit_plan_subcohort_waves_agx` token-budgeted wave partitioning & SUS24/FAN24 atomic gate
//   - Live `packed_conveyor` hit/decline/sarathi_yields telemetry counters
#define STRATA_PF_CONVEYOR_CPU_STANDALONE 1
#define STRATA_BADMIT_CPU_STANDALONE 1

#include "strata/agx/prefill_conveyor_pp4_agx.hpp"
#include "strata/agx/badmit_driver.hpp"
#include "../../src/program/prefill_yield.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

static int g_fails = 0;
#define CHECK(expr)                                                           \
    do {                                                                      \
        if (!(expr)) {                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);       \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

namespace {

struct MockSeg {
    const int64_t* tokens = nullptr;
    int64_t n = 0;
    int64_t pos0 = 0;
    std::vector<const void*> stage_ss;
};

struct CallRec {
    size_t seg_idx = 0;
    int64_t pos0 = 0;
    int64_t n = 0;
    int64_t first_tok = 0;
    int64_t forced_chunk = 0;
};

struct MockPrefill {
    int64_t chunk_sz = 4096;
    int64_t next_forced = 0;
    int drains = 0;
    int force_calls = 0;
    std::vector<CallRec> calls;
    std::vector<int64_t> ple_prev_trace;
    int64_t ple_prev[2] = {-1, -1};

    int64_t chunk() const noexcept { return chunk_sz; }
    int64_t plan_chunk(int64_t) const noexcept { return 0; }
    void force_chunk(int64_t c, bool, bool) noexcept {
        next_forced = c;
        ++force_calls;
    }

    bool run_nodrain_agx(const int64_t* tokens, int64_t n, int64_t pos0, std::string&,
                         const std::vector<const void*>* /*stage_ss*/, size_t seg_idx) {
        CallRec rec{};
        rec.seg_idx = seg_idx;
        rec.pos0 = pos0;
        rec.n = n;
        rec.first_tok = (n > 0 && tokens != nullptr) ? tokens[0] : -1;
        rec.forced_chunk = next_forced;
        next_forced = 0;
        calls.push_back(rec);
        // Simulate monotonic Stage-0 ple_prev progression across chunks.
        for (int64_t i = 0; i < n; ++i) {
            ple_prev[0] = ple_prev[1];
            ple_prev[1] = tokens[i];
        }
        ple_prev_trace.push_back(ple_prev[1]);
        return true;
    }

    bool drain_conveyor_agx(std::string&, bool) {
        ++drains;
        return true;
    }
};

}  // namespace

int main() {
    using namespace strata::agx;

    // 1. Whole-chunk quantum snapping invariants (NEVER splits below grid_chunk=4096!).
    CHECK(sarathi_snap_quantum_agx(0, 4096) == 0);
    CHECK(sarathi_snap_quantum_agx(-10, 4096) == 0);
    CHECK(sarathi_snap_quantum_agx(1024, 4096) == 4096);
    CHECK(sarathi_snap_quantum_agx(4096, 4096) == 4096);
    CHECK(sarathi_snap_quantum_agx(8192, 4096) == 8192);
    CHECK(sarathi_snap_quantum_agx(10000, 4096) == 8192);
    CHECK(sarathi_snap_quantum_agx(4096, 2048) == 4096);

    // 2. Solo PF_131K / PF_32K bypass when batch_on() == false -> 1 unbroken call, 0 yields, 0 force_chunk!
    sarathi_reset_for_tests_agx();
    {
        std::vector<int64_t> toks(32768);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int64_t>(i + 100);
        int ss_dummy = 1;
        MockSeg sg{toks.data(), 32768, 0, {&ss_dummy}};
        MockPrefill pf;
        int yields = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 8192;
        ctx.has_active_decoders = []() { return false; };  // solo!
        ctx.yield_round_fn = [&](std::string&) { ++yields; return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, std::vector<MockSeg>{sg}, err, false));
        CHECK(pf.calls.size() == 1u);
        CHECK(pf.calls[0].n == 32768);
        CHECK(pf.calls[0].pos0 == 0);
        CHECK(pf.force_calls == 0);
        CHECK(pf.drains == 1);  // Only the single final drain!
        CHECK(yields == 0);
    }

    // 3. Active decoders (batch_on() == true) + Q_pf=8192 on 32,768 tokens -> 4x8192 whole chunks, 3 yields!
    sarathi_reset_for_tests_agx();
    {
        std::vector<int64_t> toks(32768);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int64_t>(i + 100);
        int ss_dummy = 2;
        MockSeg sg{toks.data(), 32768, 512, {&ss_dummy}};
        MockPrefill pf;
        int yields = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 8192;
        ctx.has_active_decoders = []() { return true; };
        ctx.yield_round_fn = [&](std::string&) { ++yields; return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, std::vector<MockSeg>{sg}, err, false));
        CHECK(pf.calls.size() == 4u);
        CHECK(yields == 3);
        CHECK(pf.force_calls == 4);
        CHECK(packed_conveyor_telemetry_agx().sarathi_yields.load() == 3u);
        for (size_t i = 0; i < 4u; ++i) {
            CHECK(pf.calls[i].n == 8192);
            CHECK(pf.calls[i].pos0 == 512 + static_cast<int64_t>(i) * 8192);
            CHECK(pf.calls[i].first_tok == 100 + static_cast<int64_t>(i) * 8192);
            CHECK(pf.calls[i].forced_chunk == 4096);
        }
        // Final ple_prev matches continuous unsliced pass!
        CHECK(pf.ple_prev[0] == 100 + 32766);
        CHECK(pf.ple_prev[1] == 100 + 32767);
    }

    // 4. Dynamic decoder drain mid-prefill: after yield #1 decoders finish -> rest runs unbroken!
    sarathi_reset_for_tests_agx();
    {
        std::vector<int64_t> toks(32768, 7);
        int ss_dummy = 3;
        MockSeg sg{toks.data(), 32768, 0, {&ss_dummy}};
        MockPrefill pf;
        bool decoders_live = true;
        int yields = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 8192;
        ctx.has_active_decoders = [&]() { return decoders_live; };
        ctx.yield_round_fn = [&](std::string&) {
            ++yields;
            decoders_live = false;  // decoders finished during yield #1
            return true;
        };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, std::vector<MockSeg>{sg}, err, false));
        CHECK(yields == 1);
        CHECK(pf.calls.size() == 2u);
        CHECK(pf.calls[0].n == 8192);
        CHECK(pf.calls[1].n == 24576);
        CHECK(pf.calls[1].pos0 == 8192);
    }

    // 5. Multi-segment cohort (12 x 1024 = 12288 tokens, Q_pf=8192): accumulates cleanly without mid-seg split!
    sarathi_reset_for_tests_agx();
    {
        std::vector<int64_t> toks(1024, 42);
        int ss_arr[12] = {};
        std::vector<MockSeg> segs;
        for (int i = 0; i < 12; ++i) {
            segs.push_back(MockSeg{toks.data(), 1024, 0, {&ss_arr[i]}});
        }
        MockPrefill pf;
        int yields = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 8192;
        ctx.has_active_decoders = []() { return true; };
        ctx.yield_round_fn = [&](std::string&) { ++yields; return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false));
        CHECK(pf.calls.size() == 12u);
        CHECK(yields == 1);  // Yields once right after segment 7 (8192 tokens), then 8..11 finish!
    }

    // 6. Token-budgeted `badmit_plan_subcohort_waves_agx` (`badmit_driver.hpp:451`).
    {
        std::vector<int64_t> big4 = {8192, 8192, 8192, 8192};
        // Legacy (max_wave_toks == 0): 4 segs <= step=4 -> single wave [0, 4).
        auto w_legacy = badmit_plan_subcohort_waves_agx(4, true, 4, false, 32768, 8192, &big4, 0);
        CHECK(w_legacy.size() == 1u && w_legacy[0].first == 0u && w_legacy[0].second == 4u);

        // Token-budgeted (max_wave_toks == 8192): splits 4x8192 into 4 waves!
        auto w_tok = badmit_plan_subcohort_waves_agx(4, true, 4, false, 32768, 8192, &big4, 8192);
        CHECK(w_tok.size() == 4u);
        CHECK(w_tok[0].first == 0u && w_tok[0].second == 1u);
        CHECK(w_tok[3].first == 3u && w_tok[3].second == 4u);

        // Mixed sizes [3000, 3000, 3000, 3000] with max_wave_toks == 8192 -> [0,2) (6000) and [2,4) (6000)!
        std::vector<int64_t> mid4 = {3000, 3000, 3000, 3000};
        auto w_mid = badmit_plan_subcohort_waves_agx(4, true, 4, false, 12000, 8192, &mid4, 8192);
        CHECK(w_mid.size() == 2u);
        CHECK(w_mid[0].first == 0u && w_mid[0].second == 2u);
        CHECK(w_mid[1].first == 2u && w_mid[1].second == 4u);

        // SUS24/FAN24 short cohort (24 x 58 = 1392 <= 8192): stays atomic [0, 24)!
        std::vector<int64_t> sus24(24, 58);
        auto w_sus = badmit_plan_subcohort_waves_agx(24, true, 4, false, 1392, 8192, &sus24, 8192);
        CHECK(w_sus.size() == 1u && w_sus[0].first == 0u && w_sus[0].second == 24u);

        // Shared KV fails closed to single wave [0, 4).
        auto w_skv = badmit_plan_subcohort_waves_agx(4, true, 4, true, 32768, 8192, &big4, 8192);
        CHECK(w_skv.size() == 1u);
    }

    // 7. Live packed_conveyor telemetry classification.
    sarathi_reset_for_tests_agx();
    packed_conveyor_record_attempt_agx(true);
    packed_conveyor_record_attempt_agx(false, "r16/dm16/cvec active");
    packed_conveyor_record_attempt_agx(false, "STRATA_PF_ALIAS active");
    packed_conveyor_record_attempt_agx(false, "DFlash2 taps active");
    packed_conveyor_record_attempt_agx(false, "fewer than 2 segments");
    {
        const auto& tel = packed_conveyor_telemetry_agx();
        CHECK(tel.attempts.load() == 5u);
        CHECK(tel.hits.load() == 1u);
        CHECK(tel.decline_dm16.load() == 1u);
        CHECK(tel.decline_alias.load() == 1u);
        CHECK(tel.decline_taps.load() == 1u);
        CHECK(tel.decline_other.load() == 1u);
    }

    // 8. DRR/Sarathi routing Fix 1: Phase-1 swarm leader prefill routing & whole-chunk Sarathi yields.
    {
        CHECK(badmit_leader_should_use_sarathi_conveyor_agx(false, 8192, true, 32768));
        CHECK(badmit_leader_should_use_sarathi_conveyor_agx(false, 4096, true, 65536));
        CHECK(!badmit_leader_should_use_sarathi_conveyor_agx(false, 8192, false, 32768));  // solo -> 0% overhead
        CHECK(!badmit_leader_should_use_sarathi_conveyor_agx(true, 8192, true, 32768));    // conc_green -> skip
        CHECK(!badmit_leader_should_use_sarathi_conveyor_agx(false, 8192, true, 8192));    // <= quantum
        CHECK(!badmit_leader_should_use_sarathi_conveyor_agx(false, 0, true, 32768));      // quantum off
    }
    sarathi_reset_for_tests_agx();
    {
        std::vector<int64_t> toks(32768);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int64_t>(i + 700);
        int ss_leader = 42;
        MockSeg pfx_seg{toks.data(), 32768, 0, {&ss_leader}};
        MockPrefill pf;
        int yields = 0;
        std::vector<int> drains_at_yield;

        // 9. DRR/Sarathi routing Fix 4 (V184 Hard Safety Invariant):
        // Hook MUST be unarmed during park_slot and checkpoint_restore, armed ONLY around
        // whole-chunk prefill, and EVERY yield MUST occur strictly AFTER drain_conveyor_agx!
        CHECK(sarathi_active_yield_ctx_agx() == nullptr);  // park_slot / checkpoint_restore phase
        {
            SarathiYieldContextAgx leader_ctx{};
            leader_ctx.quantum_tokens = 8192;
            leader_ctx.has_active_decoders = []() { return true; };
            leader_ctx.yield_round_fn = [&](std::string&) {
                drains_at_yield.push_back(pf.drains);
                ++yields;
                return true;
            };
            ScopedSarathiYieldHookAgx leader_guard(&leader_ctx);
            CHECK(sarathi_active_yield_ctx_agx() == &leader_ctx);
            std::string err;
            CHECK(prefill_run_conveyor_pp4_agx(pf, 4, std::vector<MockSeg>{pfx_seg}, err, /*check_packed=*/false));
        }
        CHECK(sarathi_active_yield_ctx_agx() == nullptr);  // unarmed before multicast / next ckpt_restore
        CHECK(pf.calls.size() == 4u);
        CHECK(yields == 3);
        CHECK(drains_at_yield.size() == 3u);
        CHECK(drains_at_yield[0] == 1 && drains_at_yield[1] == 2 && drains_at_yield[2] == 3);
        CHECK(pf.drains == 4);  // 3 pre-yield drains + 1 final drain
        CHECK(packed_conveyor_telemetry_agx().attempts.load() == 0u);  // check_packed=false avoids spurious decline
        CHECK(pf.ple_prev[0] == 700 + 32766);
        CHECK(pf.ple_prev[1] == 700 + 32767);
    }

    // 10. DRR/Sarathi routing Fix 2: generate.cpp `lends_experts = !no_prefill_borrow && any_pf_part_active`
    // and gating `agx_bgen_py_override` on `pyr::sub_piece(rs) > 0`.
    {
        namespace pyr = strata::program::prefill_yield;
        // Resident 4x4090: no_prefill_borrow=false, pf_parts empty -> any_pf_part_active=false -> sub_piece > 0!
        pyr::ReadState resident_rs{};
        resident_rs.tokens = 8192;
        resident_rs.exact = true;
        resident_rs.writers = true;
        resident_rs.text_only = true;
        resident_rs.other_concurrent = false;
        const bool no_prefill_borrow = false;
        const bool any_pf_part_active_empty = false;
        resident_rs.lends_experts = !no_prefill_borrow && any_pf_part_active_empty;
        resident_rs.grid = 4096;
        CHECK(!resident_rs.lends_experts);
        CHECK(pyr::sub_piece(resident_rs) == 8192);

        // Actual expert borrowing: any_pf_part_active=true with exact=true -> sub_piece == 0,
        // so agx_bgen_py_override MUST stay false (never disables pr_conc when prefill_yield is off!).
        pyr::ReadState borrowing_rs = resident_rs;
        const bool any_pf_part_active_borrowing = true;
        borrowing_rs.lends_experts = !no_prefill_borrow && any_pf_part_active_borrowing;
        CHECK(borrowing_rs.lends_experts);
        CHECK(pyr::sub_piece(borrowing_rs) == 0);
    }

    // 11. Packed conveyor Fix #3: Stale downstream hand_in_ unlock (only k==0 checks hand_in_; next_run_.valid() on all stages).
    {
        CHECK(!prefill_packed_conveyor_stage_busy_agx(0u, false, false));
        CHECK(prefill_packed_conveyor_stage_busy_agx(0u, true, false));   // Stage 0 hand_in_ is genuinely busy!
        CHECK(prefill_packed_conveyor_stage_busy_agx(0u, false, true));   // Stage 0 in-flight future is busy!
        CHECK(!prefill_packed_conveyor_stage_busy_agx(1u, true, false));  // Stale Stage 1 hand_in_ after run_impl is NOT busy!
        CHECK(!prefill_packed_conveyor_stage_busy_agx(2u, true, false));  // Stale Stage 2 hand_in_ is NOT busy!
        CHECK(!prefill_packed_conveyor_stage_busy_agx(3u, true, false));  // Stale Stage 3 hand_in_ is NOT busy!
        CHECK(prefill_packed_conveyor_stage_busy_agx(1u, false, true));   // Stage 1 in-flight future MUST remain busy!
        CHECK(prefill_packed_conveyor_stage_busy_agx(2u, true, true));    // Stage 2 in-flight future MUST remain busy!
    }

    // 12. Packed conveyor Fix #4: ROI Regime Gate (`!batches.empty() && batches.size() < segs.size()`).
    {
        size_t nb = 0;
        // Long cohort (PP4 SCHED13 8x3024 @ pack_cap=2048 -> 12 batches >= 8 segs): MUST decline!
        std::vector<int64_t> long8(8, 3024), pos8(8, 0);
        CHECK(!prefill_packed_conveyor_roi_ok_agx(long8, pos8, 2048, &nb));
        CHECK(nb == 12u);

        // Equal batch count (2x2048 @ pack_cap=2048 -> 2 batches >= 2 segs): MUST decline!
        std::vector<int64_t> eq2 = {2048, 2048}, peq2 = {0, 0};
        CHECK(!prefill_packed_conveyor_roi_ok_agx(eq2, peq2, 2048, &nb));
        CHECK(nb == 2u);

        // Short burst b12 (12x256 @ pack_cap=2048 -> 2 batches < 12 segs): MUST allow!
        std::vector<int64_t> b12(12, 256), pb12(12, 0);
        CHECK(prefill_packed_conveyor_roi_ok_agx(b12, pb12, 2048, &nb));
        CHECK(nb == 2u);

        // SUS24/FAN24 short cohort (24x58 @ pack_cap=2048 -> 1 batch < 24 segs): MUST allow!
        std::vector<int64_t> sus24(24, 58), psus24(24, 0);
        CHECK(prefill_packed_conveyor_roi_ok_agx(sus24, psus24, 2048, &nb));
        CHECK(nb == 1u);

        // Micro-green cap sensitivity: 4x1024 allowed at pack_cap=2048 (2<4), declined at pack_cap=1024 (4>=4)!
        std::vector<int64_t> q4(4, 1024), pq4(4, 0);
        CHECK(prefill_packed_conveyor_roi_ok_agx(q4, pq4, 2048, &nb) && nb == 2u);
        CHECK(!prefill_packed_conveyor_roi_ok_agx(q4, pq4, 1024, &nb) && nb == 4u);

        // Empty / invalid / single segment -> decline!
        CHECK(!prefill_packed_conveyor_roi_ok_agx({}, {}, 2048, &nb) && nb == 0u);
        CHECK(!prefill_packed_conveyor_roi_ok_agx({512}, {0}, 2048, &nb) && nb == 1u);
    }

    // 13. PP4-aligned adaptive Sarathi quantum gated by opt-in `adaptive_q` (`STRATA_SARATHI_PP4_ADAPTIVE_Q`),
    //     defaulting to Q=4096 even on PP4 >16384, and promoting to Q=8192 max (NEVER 16384!) only when
    //     `adaptive_q=true && !has_vision && stage_count>=4 && total_seg_tokens>16384`.
    {
        // Default / adaptive_q=false: NEVER promotes above 4096 even on PP4 >16384!
        CHECK(sarathi_pp4_adaptive_quantum_agx(0, 4096, 4, 32768, false) == 0);
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 4, 32768, false) == 4096);          // default arg=false stays 4096
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 4, 16385, false, false) == 4096);   // adaptive_q=false stays 4096
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 4, 65536, false, false) == 4096);   // adaptive_q=false stays 4096
        CHECK(sarathi_pp4_adaptive_quantum_agx(16384, 4096, 4, 65536, false, false) == 8192);  // NEVER 16384!
        CHECK(sarathi_pp4_adaptive_quantum_agx(8192, 4096, 4, 12288, false, false) == 8192);   // preserves explicit 8192

        // Opt-in adaptive_q=true: promotes PP4 >16384 text to 8192, keeps 4096 for PP2/<=16384/vision!
        CHECK(sarathi_pp4_adaptive_quantum_agx(0, 4096, 4, 32768, false, true) == 0);
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 2, 32768, false, true) == 4096);    // PP2 stays 4096
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 4, 16384, false, true) == 4096);    // <=16384 stays 4096
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 4, 16385, false, true) == 8192);    // PP4 >16384 promotes to 8192
        CHECK(sarathi_pp4_adaptive_quantum_agx(4096, 4096, 4, 32768, true, true) == 4096);     // vision NEVER promotes
        CHECK(sarathi_pp4_adaptive_quantum_agx(16384, 4096, 4, 65536, false, true) == 8192);   // NEVER 16384!
        CHECK(sarathi_pp4_adaptive_quantum_agx(16384, 4096, 2, 32768, false, true) == 8192);   // cap <=8192 always
        CHECK(sarathi_pp4_adaptive_quantum_agx(8192, 4096, 4, 12288, false, true) == 8192);    // preserves explicit 8192
    }

    // 14. End-to-end conveyor test: default (`STRATA_SARATHI_PP4_ADAPTIVE_Q=0`/unset) keeps Q=4096 even on
    //     PP4 4x6144=24576 (>16384); opt-in (`=1`) promotes PP4 >16384 to Q=8192 while PP2 and <=16384 keep
    //     Q=4096, and Q=16384 caps at Q=8192!
    sarathi_reset_for_tests_agx();
    if (std::getenv("STRATA_SARATHI_PP4_ADAPTIVE_Q") == nullptr) {
        CHECK(!sarathi_pp4_adaptive_q_enabled_agx());
    }
    {
        std::vector<int64_t> toks(6144, 11);
        int ss_arr[4] = {};
        std::vector<MockSeg> segs;
        for (int i = 0; i < 4; ++i) segs.push_back(MockSeg{toks.data(), 6144, 0, {&ss_arr[i]}});

        // Default adaptive_q=false: PP4 with Q=4096 on 24576 tokens stays Q=4096 -> 4 yields (NOT 2!).
        sarathi_pp4_adaptive_q_env_cache_agx().store(0, std::memory_order_release);
        MockPrefill pf_pp4_def;
        int yields_pp4_def = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 4096;
        ctx.has_active_decoders = []() { return true; };
        ctx.yield_round_fn = [&](std::string&) { ++yields_pp4_def; return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf_pp4_def, 4, segs, err, false));
        CHECK(yields_pp4_def == 4);

        // Opt-in adaptive_q=true: PP4 with Q=4096 on 24576 tokens promotes to Q=8192 -> 2 yields!
        sarathi_pp4_adaptive_q_env_cache_agx().store(1, std::memory_order_release);
        MockPrefill pf_pp4;
        int yields_pp4 = 0;
        ctx.yield_round_fn = [&](std::string&) { ++yields_pp4; return true; };
        CHECK(prefill_run_conveyor_pp4_agx(pf_pp4, 4, segs, err, false));
        CHECK(yields_pp4 == 2);

        // PP2 (stage_count=2) with Q=4096 on same 4x6144=24576 -> keeps Q=4096 -> 4 yields (NOT 2)!
        MockPrefill pf_pp2;
        int yields_pp2 = 0;
        ctx.yield_round_fn = [&](std::string&) { ++yields_pp2; return true; };
        CHECK(prefill_run_conveyor_pp4_agx(pf_pp2, 2, segs, err, false));
        CHECK(yields_pp2 == 4);

        // PP4 with Q=4096 on 4x4096=16384 (<=16384) -> keeps Q=4096 -> 3 yields!
        std::vector<int64_t> toks4k(4096, 13);
        std::vector<MockSeg> segs16k;
        for (int i = 0; i < 4; ++i) segs16k.push_back(MockSeg{toks4k.data(), 4096, 0, {&ss_arr[i]}});
        MockPrefill pf_16k;
        int yields_16k = 0;
        ctx.yield_round_fn = [&](std::string&) { ++yields_16k; return true; };
        CHECK(prefill_run_conveyor_pp4_agx(pf_16k, 4, segs16k, err, false));
        CHECK(yields_16k == 3);

        // PP4 with Q=16384 on 32768 tokens -> hard-capped at Q=8192 -> 4x8192 (3 yields, NEVER 1 yield!).
        std::vector<int64_t> toks32k(32768, 17);
        MockSeg sg32k{toks32k.data(), 32768, 0, {&ss_arr[0]}};
        MockPrefill pf_cap;
        int yields_cap = 0;
        ctx.quantum_tokens = 16384;
        ctx.yield_round_fn = [&](std::string&) { ++yields_cap; return true; };
        CHECK(prefill_run_conveyor_pp4_agx(pf_cap, 4, std::vector<MockSeg>{sg32k}, err, false));
        CHECK(yields_cap == 3);
        CHECK(pf_cap.calls.size() == 4u);
        for (const auto& c : pf_cap.calls) CHECK(c.n == 8192);
    }

    // 15. Vision segment guard: even on PP4 >16384 tokens with adaptive_q=true, vision segments NEVER promote!
    sarathi_reset_for_tests_agx();
    sarathi_pp4_adaptive_q_env_cache_agx().store(1, std::memory_order_release);
    {
        struct MockVisionSeg {
            const int64_t* tokens = nullptr;
            int64_t n = 0;
            int64_t pos0 = 0;
            std::vector<const void*> stage_ss;
            const float* const* embd_rows = nullptr;
            const int* mrope_table = nullptr;
        };
        std::vector<int64_t> toks(4096, 19);
        int ss_arr[5] = {};
        const float dummy_val = 1.0f;
        const float* dummy_row = &dummy_val;
        std::vector<MockVisionSeg> vsegs;
        for (int i = 0; i < 5; ++i) {
            vsegs.push_back(MockVisionSeg{toks.data(), 4096, 0, {&ss_arr[i]}, &dummy_row, nullptr});
        }
        MockPrefill pf_vis;
        int yields_vis = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 4096;
        ctx.has_active_decoders = []() { return true; };
        ctx.yield_round_fn = [&](std::string&) { ++yields_vis; return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf_vis, 4, vsegs, err, false));
        CHECK(pf_vis.calls.size() == 5u);
        CHECK(yields_vis == 4);  // Q=4096 between each vision segment (NOT promoted to 8192 -> would be 2)!
    }
    sarathi_reset_for_tests_agx();

    if (g_fails != 0) {
        std::printf("sarathi_drr_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("sarathi_drr_test: ALL PASSED\n");
    return 0;
}
