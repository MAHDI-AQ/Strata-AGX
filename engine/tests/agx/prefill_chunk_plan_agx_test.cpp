// engine/tests/agx/prefill_chunk_plan_agx_test.cpp - Standalone pure-CPU C++20 unit tests for:
//   1. STRATA_PREFILL_STAGE_MICRO_CHUNK=1 (1-release alias STRATA_PP4_MICRO_CHUNK=2, precedence w/ =1/=0)
//   2. PP4 (<=12K->1024, >12K->2048) & PP2 (<=8K->1024, <=49K->2048, >49K->4096) strictly clamped to
//      live eff_floor = align_up(max(1024, stream_all_min())) (1024 / 1536 / 3072 / override)
//   3. Scaled 0.75x TAIL_BALANCE knee (cap=2048 -> 1536, cap=4096 -> 3072), new_tail >= eff_floor,
//      pf_hc_strip==512 align_up_512, and pf_cuda_graph>0 graph_bucket_snap {512, 1024, 2048}
//   4. prefill_conveyor_pp4_agx main_ss[st] resolution for empty/nullptr entries, partial-nullptr
//      collision detection, and conservative return true when main_ss is unavailable
//   5. Tagged inflight seg_idx self-collision skip with intact max_depth drain & FIFO stage order
//   6. Cohort-total micro-chunk sizing when packed conveyor declines packing

#define STRATA_PF_CONVEYOR_CPU_STANDALONE 1

#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_chunk_plan_agx.hpp"
#include "strata/agx/prefill_conveyor_pp4_agx.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {
struct FakePleState {
    float* hist = nullptr;
    int32_t* prev = nullptr;
    bool ready() const noexcept { return false; }
};
struct SessionState {
    FakePleState ple{};
    float* ple_hist = nullptr;
    int32_t* ple_prev = nullptr;
};
}  // namespace strata::core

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

void clear_all_env() {
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", nullptr);
    set_env_var("STRATA_PP4_MICRO_CHUNK", nullptr);
    set_env_var("STRATA_PP4_DYNAMIC_SHRINK", nullptr);
    set_env_var("STRATA_PREFILL_TAIL_BALANCE", nullptr);
    set_env_var("STRATA_PP4_RAMP_CHUNKS", nullptr);
    set_env_var("STRATA_PF_CUDA_GRAPH", nullptr);
    set_env_var("STRATA_PF_HC_STRIP", nullptr);
    set_env_var("STRATA_PF_HC_STRIP_512", nullptr);
    set_env_var("STRATA_PF_CONVEYOR_PP4", nullptr);
    set_env_var("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH", nullptr);
    set_env_var("STRATA_PF_PACKED_CONVEYOR", nullptr);
    strata::agx::reset_prefill_env_for_tests();
    strata::agx::prefill_conveyor_pp4_reset_for_tests_agx();
    strata::agx::prefill_packed_conveyor_reset_for_tests_agx();
    strata::agx::sarathi_reset_for_tests_agx();
    strata::agx::global_prefill_conveyor_registry_agx().reset_all();
}

void test_env_parsing_and_alias_precedence() {
    using namespace strata::agx;
    clear_all_env();

    // Default OFF (upstream-identical).
    CHECK(!prefill_env().prefill_stage_micro_chunk, "default stage micro-chunk OFF");
    CHECK(prefill_env().pp4_micro_chunk_val == 0, "default pp4_micro_chunk_val == 0");
    CHECK(!prefill_use_persistent_hand_worker_agx(), "default hand_worker OFF");

    // Primary flag STRATA_PREFILL_STAGE_MICRO_CHUNK=1.
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", "1");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().prefill_stage_micro_chunk, "STRATA_PREFILL_STAGE_MICRO_CHUNK=1 enables flag");
    CHECK(prefill_env().pp4_micro_chunk_val == 0, "primary flag leaves pp4_micro_chunk_val=0");
    CHECK(prefill_use_persistent_hand_worker_agx(), "stage micro-chunk enables persistent hand_worker");

    // 1-release backward-compatible alias STRATA_PP4_MICRO_CHUNK=2.
    clear_all_env();
    set_env_var("STRATA_PP4_MICRO_CHUNK", "2");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().prefill_stage_micro_chunk, "STRATA_PP4_MICRO_CHUNK=2 alias enables stage micro-chunk");
    CHECK(prefill_env().pp4_micro_chunk_val == 2, "alias stores val=2 so legacy =1 path skips it");

    // Explicit STRATA_PREFILL_STAGE_MICRO_CHUNK=0 overrides STRATA_PP4_MICRO_CHUNK=2 alias.
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", "0");
    reset_prefill_env_for_tests();
    CHECK(!prefill_env().prefill_stage_micro_chunk, "explicit =0 overrides STRATA_PP4_MICRO_CHUNK=2 alias");

    // Legacy STRATA_PP4_MICRO_CHUNK=1 stays distinct and does NOT enable stage micro-chunk.
    clear_all_env();
    set_env_var("STRATA_PP4_MICRO_CHUNK", "1");
    reset_prefill_env_for_tests();
    CHECK(!prefill_env().prefill_stage_micro_chunk, "STRATA_PP4_MICRO_CHUNK=1 keeps legacy mode");
    CHECK(prefill_env().pp4_micro_chunk_val == 1, "STRATA_PP4_MICRO_CHUNK=1 preserved");

    // Both STRATA_PP4_MICRO_CHUNK=1 and STRATA_PREFILL_STAGE_MICRO_CHUNK=1: stage micro-chunk runs within cap.
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", "1");
    reset_prefill_env_for_tests();
    CHECK(prefill_env().prefill_stage_micro_chunk && prefill_env().pp4_micro_chunk_val == 1,
          "both =1 flags co-exist cleanly");
    CHECK(prefill_plan_chunk_cap_agx(4096, 4096, 2048, 2048, 4, 1024) == 1024,
          "stage micro-chunk refines legacy 2048 cap down to 1024 at 4K on PP4");

    clear_all_env();
    std::printf("[PASS] test_env_parsing_and_alias_precedence\n");
}

void test_stage_micro_chunk_pp2_pp4_and_floor_clamping() {
    using namespace strata::agx;
    clear_all_env();

    // PP4 (4 stages, cap=4096, stream_all_min=1024): <=12K -> 1024, >12K -> 2048.
    CHECK(resolve_stage_micro_chunk_agx(512, 4096, 4, 1024) == 4096, "PP4 512 <= 1024 stays single chunk");
    CHECK(resolve_stage_micro_chunk_agx(1024, 4096, 4, 1024) == 4096, "PP4 1024 <= 1024 stays single chunk");
    CHECK(resolve_stage_micro_chunk_agx(2048, 4096, 4, 1024) == 1024, "PP4 2K -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 4, 1024) == 1024, "PP4 4K -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(8192, 4096, 4, 1024) == 1024, "PP4 8K -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(12288, 4096, 4, 1024) == 1024, "PP4 12K boundary -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(12289, 4096, 4, 1024) == 2048, "PP4 >12K -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(16500, 4096, 4, 1024) == 2048, "PP4 16.5K -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(32768, 4096, 4, 1024) == 2048, "PP4 32K -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(131072, 4096, 4, 1024) == 2048, "PP4 131K -> 2048");

    // PP2 (2 stages, cap=4096, stream_all_min=1024): <=8K -> 1024, <=49K -> 2048, >49K -> 4096.
    CHECK(resolve_stage_micro_chunk_agx(1024, 4096, 2, 1024) == 4096, "PP2 1024 stays single chunk");
    CHECK(resolve_stage_micro_chunk_agx(2048, 4096, 2, 1024) == 1024, "PP2 2K -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 2, 1024) == 1024, "PP2 4K -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(8192, 4096, 2, 1024) == 1024, "PP2 8K boundary -> 1024");
    CHECK(resolve_stage_micro_chunk_agx(8193, 4096, 2, 1024) == 2048, "PP2 >8K -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(32768, 4096, 2, 1024) == 2048, "PP2 32K -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(49152, 4096, 2, 1024) == 2048, "PP2 48K -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(50176, 4096, 2, 1024) == 2048, "PP2 49K boundary -> 2048");
    CHECK(resolve_stage_micro_chunk_agx(50177, 4096, 2, 1024) == 4096, "PP2 >49K -> 4096");
    CHECK(resolve_stage_micro_chunk_agx(131072, 4096, 2, 1024) == 4096, "PP2 128K -> 4096");

    // Single-stage untouched.
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 1, 1024) == 4096, "single-stage untouched");

    // Live stream_all_min clamping (NEVER hardcode 1024 -> preserves fused_bufs on 1536/3072/override!).
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 4, 1536) == 1536, "PP4 4K clamped to live floor=1536");
    CHECK(resolve_stage_micro_chunk_agx(8192, 4096, 2, 1536) == 1536, "PP2 8K clamped to live floor=1536");
    CHECK(resolve_stage_micro_chunk_agx(16384, 4096, 4, 1536) == 2048, "PP4 16K uses 2048 >= 1536");
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 4, 3072) == 3072, "PP4 4K clamped to live floor=3072");
    CHECK(resolve_stage_micro_chunk_agx(32768, 4096, 4, 3072) == 3072, "PP4 32K clamped to live floor=3072");
    CHECK(resolve_stage_micro_chunk_agx(3072, 4096, 4, 3072) == 4096, "n <= eff_floor stays single chunk");
    CHECK(resolve_stage_micro_chunk_agx(8192, 4096, 4, 1600) == 1792, "unaligned floor 1600 -> align_up_256(1792)");
    CHECK(resolve_stage_micro_chunk_agx(8192, 4096, 4, 1600, 0, 512) == 2048,
          "unaligned floor 1600 w/ pf_hc_strip=512 -> align_up_512(2048)");

    // pf_cuda_graph > 0 graph_bucket_snap {512, 1024, 2048} never drops below eff_floor.
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 4, 1024, 1) == 1024, "graph=1 keeps 1024 bucket");
    CHECK(resolve_stage_micro_chunk_agx(32768, 4096, 4, 1024, 1) == 2048, "graph=1 keeps 2048 bucket");
    CHECK(resolve_stage_micro_chunk_agx(4096, 4096, 4, 1536, 1) == 2048,
          "graph=1 snaps floor=1536 UP to 2048 (never down to 1024)");
    CHECK(resolve_stage_micro_chunk_agx(32768, 4096, 4, 3072, 1) == 4096,
          "graph=1 fails closed to cap when eff_floor=3072 > 2048");

    // Env hook wiring + idempotency across plan_chunk -> run_impl.
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", "1");
    reset_prefill_env_for_tests();
    for (int stages : {2, 4}) {
        for (int64_t floor : {int64_t(1024), int64_t(1536), int64_t(3072)}) {
            for (int64_t n : {int64_t(2048), int64_t(4096), int64_t(8192), int64_t(16500),
                              int64_t(32768), int64_t(65536), int64_t(131072)}) {
                const int64_t planned = prefill_plan_chunk_cap_agx(n, 4096, 4096, 0, stages, floor);
                const int64_t c0 = (planned > 0) ? planned : int64_t{4096};
                const int64_t c1 = prefill_resolve_run_chunk_agx(c0, n, stages, floor);
                CHECK(c1 == c0, "plan_chunk -> resolve_run_chunk is strictly idempotent");
                CHECK(c1 >= prefill_stage_eff_floor_agx(floor), "resolved chunk never drops below eff_floor");
            }
        }
    }

    clear_all_env();
    std::printf("[PASS] test_stage_micro_chunk_pp2_pp4_and_floor_clamping\n");
}

void test_scaled_tail_balance_and_hc_strip_and_graph() {
    using namespace strata::agx;
    clear_all_env();

    // Scaled 0.75x knee at cap=2048 (knee = max(1024, 1536) = 1536):
    // 4500 = 2048 + 2048 + 404 -> k=3, raw=1500, align_up_256=1536 >= 1536, new_tail=1428 >= 1024.
    CHECK(resolve_tail_balanced_chunk_agx(4500, 2048, 1024) == 1536, "cap=2048 scaled knee unlocks 4500 -> 1536");
    // 2500 = 2048 + 452 -> k=2, raw=1250, align_up_256=1280 < knee(1536) -> refused (keeps 2048).
    CHECK(resolve_tail_balanced_chunk_agx(2500, 2048, 1024) == 2048, "cap=2048 knee=1536 refuses 1280");
    // 10552 = 5*2048 + 312 -> k=6, raw=1759, align_up_256=1792, new_tail=1592 >= 1024.
    CHECK(resolve_tail_balanced_chunk_agx(10552, 2048, 1024) == 1792, "cap=2048 balances 10552 -> 1792");

    // Hard new_tail >= eff_floor enforcement on stream_all_min = 1536 and 3072:
    // 4500 @ cap=2048, floor=1536: c_prime=1536, new_tail=1428 < 1536 -> MUST refuse!
    CHECK(resolve_tail_balanced_chunk_agx(4500, 2048, 1536) == 2048,
          "floor=1536 refuses 4500 because new_tail=1428 < 1536");
    // 10552 @ cap=2048, floor=1536: c_prime=1792, new_tail=1592 >= 1536 -> allowed!
    CHECK(resolve_tail_balanced_chunk_agx(10552, 2048, 1536) == 1792,
          "floor=1536 allows 10552 because new_tail=1592 >= 1536");
    // 8995 @ cap=4096, floor=3072: c_prime=3072, new_tail=2851 < 3072 -> MUST refuse!
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 3072) == 4096,
          "floor=3072 refuses 8995 because new_tail=2851 < 3072");
    // 45500 @ cap=4096, floor=3072: c_prime=3840, new_tail=3260 >= 3072 -> allowed!
    CHECK(resolve_tail_balanced_chunk_agx(45500, 4096, 3072) == 3840,
          "floor=3072 allows 45500 because new_tail=3260 >= 3072");

    // pf_hc_strip == 512 -> align_up_512:
    CHECK(resolve_tail_balanced_chunk_agx(4500, 2048, 1024, 0, 512) == 1536,
          "pf_hc_strip=512 keeps 512-aligned 1536");
    CHECK(resolve_tail_balanced_chunk_agx(10552, 2048, 1024, 0, 512) == 2048,
          "pf_hc_strip=512 rejects non-512-aligned 1792 (align_up_512=2048==cap)");
    CHECK(resolve_tail_balanced_chunk_agx(16800, 4096, 1024, 0, 512) == 3584,
          "pf_hc_strip=512 rounds 16800 up to 512-aligned 3584");
    CHECK(resolve_tail_balanced_chunk_agx(45500, 4096, 1024, 0, 512) == 4096,
          "pf_hc_strip=512 rejects non-512-aligned 3840");

    // pf_cuda_graph > 0 rejects non-{512,1024,2048} buckets:
    CHECK(resolve_tail_balanced_chunk_agx(4500, 2048, 1024, 1, 0) == 2048,
          "pf_cuda_graph=1 rejects 1536 (not in {512,1024,2048})");
    CHECK(resolve_tail_balanced_chunk_agx(10552, 2048, 1024, 1, 0) == 2048,
          "pf_cuda_graph=1 rejects 1792");
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 1024, 1, 0) == 4096,
          "pf_cuda_graph=1 rejects 3072");

    // Stacked stage_micro_chunk + tail_balance + pf_hc_strip=512 env wiring + idempotency:
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", "1");
    set_env_var("STRATA_PREFILL_TAIL_BALANCE", "1");
    set_env_var("STRATA_PF_HC_STRIP", "0");
    reset_prefill_env_for_tests();
    // PP2 n=10552: stage_mc -> 2048, tail_balance -> 1792, run_chunk(1792) -> 1792.
    CHECK(prefill_plan_chunk_cap_agx(10552, 4096, 4096, 0, 2, 1024) == 1792,
          "stacked stage_mc + tail_balance maps PP2 10552 -> 2048 -> 1792");
    CHECK(prefill_resolve_run_chunk_agx(1792, 10552, 2, 1024) == 1792,
          "stacked run_chunk is idempotent at 1792");

    set_env_var("STRATA_PF_HC_STRIP", "512");
    reset_prefill_env_for_tests();
    CHECK(prefill_plan_chunk_cap_agx(10552, 4096, 4096, 0, 2, 1024) == 2048,
          "stacked stage_mc + tail_balance + strip=512 keeps 512-aligned 2048 for 10552");

    clear_all_env();
    std::printf("[PASS] test_scaled_tail_balance_and_hc_strip_and_graph\n");
}

void test_conveyor_main_ss_collision_and_partial_nullptr() {
    using namespace strata::agx;
    clear_all_env();

    int m0 = 0, m1 = 1, m2 = 2, m3 = 3;
    int b0 = 10, b1 = 11, b2 = 12, b3 = 13;
    int c0 = 20, c1 = 21, c2 = 22, c3 = 23;
    const std::vector<const void*> main_ss = {&m0, &m1, &m2, &m3};

    // 1. Lead (empty stage_ss -> main_ss) vs disjoint follower (bslot_ss): NO collision when main_ss known!
    CHECK(!prefill_conveyor_sessions_collide_agx({{}}, {&b0, &b1, &b2, &b3}, main_ss),
          "lead({}) vs disjoint follower does NOT collide when main_ss resolved");
    CHECK(!prefill_conveyor_sessions_collide_agx({{&b0, &b1, &b2, &b3}}, {}, main_ss),
          "disjoint follower vs lead({}) does NOT collide when main_ss resolved");

    // 2. Lead vs follower when main_ss is UNAVAILABLE -> MUST conservatively return true!
    CHECK(prefill_conveyor_sessions_collide_agx({{}}, {&b0, &b1, &b2, &b3}),
          "lead({}) vs follower conservatively collides when main_ss empty");
    CHECK(prefill_conveyor_sessions_collide_agx({{}}, {&b0, &b1, &b2, &b3}, {&m0, &m1, nullptr, &m3}),
          "lead({}) vs follower conservatively collides when main_ss[2] unavailable");

    // 3. Partial-nullptr follower MUST collide with lead on stage 1 (resolves nullptr -> main_ss[1])!
    CHECK(prefill_conveyor_sessions_collide_agx({{}}, {&b0, nullptr, &b2, &b3}, main_ss),
          "partial-nullptr follower collides with lead on stage 1");
    CHECK(prefill_conveyor_sessions_collide_agx({{&b0, nullptr, &b2, &b3}}, {&c0, nullptr, &c2, &c3}, main_ss),
          "two partial-nullptr followers both using main_ss[1] collide");
    CHECK(!prefill_conveyor_sessions_collide_agx({{&b0, nullptr, &b2, &b3}}, {&c0, &c1, &c2, &c3}, main_ss),
          "partial-nullptr follower (main_ss[1]) vs fully explicit disjoint follower does NOT collide");

    // 4. Follower explicitly passing main_ss[0] MUST collide with lead!
    CHECK(prefill_conveyor_sessions_collide_agx({{}}, {&m0, &b1, &b2, &b3}, main_ss),
          "follower aliasing main_ss[0] collides with lead({})");

    // 5. Truncated stage_ss (shorter than stage_count) falls back to main_ss for missing tail stages!
    CHECK(prefill_conveyor_sessions_collide_agx({{&b0, &b1}}, {&c0, &c1}, main_ss),
          "two truncated stage_ss vectors collide on implicit main_ss[2..3]");
    CHECK(prefill_conveyor_sessions_collide_agx({{&b0, &b1}}, {&c0, &c1, &c2, &m3}, main_ss),
          "truncated stage_ss collides with explicit main_ss[3]");
    CHECK(!prefill_conveyor_sessions_collide_agx({{&b0, &b1}}, {&c0, &c1, &c2, &c3}, main_ss),
          "truncated stage_ss (main_ss[2..3]) vs fully disjoint 4-stage follower does NOT collide");

    // 6. Tagged inflight self-collision skip strictly when inf.seg_idx == cand_seg_idx!
    const std::vector<PrefillConveyorInflightEntry> inf_same = {
        PrefillConveyorInflightEntry{0u, {&b0, &b1, &b2, &b3}},
    };
    CHECK(!prefill_conveyor_sessions_collide_agx(inf_same, 0u, {&b0, &b1, &b2, &b3}, main_ss),
          "same seg_idx skips self-collision");
    CHECK(prefill_conveyor_sessions_collide_agx(inf_same, 1u, {&b0, &b1, &b2, &b3}, main_ss),
          "different seg_idx sharing sessions STILL collides");
    const std::vector<PrefillConveyorInflightEntry> inf_mixed = {
        PrefillConveyorInflightEntry{0u, {&b0, &b1, &b2, &b3}},
        PrefillConveyorInflightEntry{1u, {&c0, &b1, &c2, &c3}},
    };
    CHECK(prefill_conveyor_sessions_collide_agx(inf_mixed, 0u, {&b0, &b1, &b2, &b3}, main_ss),
          "self-skip on seg 0 still catches cross-segment collision with seg 1 on stage 1");

    clear_all_env();
    std::printf("[PASS] test_conveyor_main_ss_collision_and_partial_nullptr\n");
}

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
    int64_t forced_chunk = 0;
    bool forced_single = false;
    bool forced_planned = false;
};

struct MockConveyorPrefill {
    int64_t chunk_sz = 4096;
    int64_t floor_sz = 1024;
    int64_t next_forced = 0;
    bool next_single = false;
    bool next_planned = false;
    int drains = 0;
    std::vector<const void*> main_ss;
    std::vector<CallRec> calls;
    std::vector<int64_t> fifo_pos_order;

    int64_t chunk() const noexcept { return chunk_sz; }
    int64_t stream_all_min_tokens() const noexcept { return floor_sz; }
    std::vector<const void*> conveyor_main_ss_agx() const { return main_ss; }
    int64_t plan_chunk(int64_t) const noexcept { return 0; }
    void force_chunk(int64_t c, bool single, bool planned) noexcept {
        next_forced = c;
        next_single = single;
        next_planned = planned;
    }
    bool run_nodrain_agx(const int64_t*, int64_t n, int64_t pos0, std::string&,
                         const std::vector<const void*>*, size_t seg_idx) {
        calls.push_back(CallRec{seg_idx, pos0, n, next_forced, next_single, next_planned});
        fifo_pos_order.push_back(pos0);
        next_forced = 0;
        next_single = false;
        next_planned = false;
        return true;
    }
    bool drain_conveyor_agx(std::string&, bool) {
        ++drains;
        return true;
    }
};

void test_conveyor_e2e_lead_follower_sarathi_and_cohort_sizing() {
    using namespace strata::agx;
    clear_all_env();

    int m[4] = {0, 1, 2, 3};
    int b[8][4] = {};
    std::vector<int64_t> toks(16384, 7);

    // 1. Lead (empty stage_ss) + disjoint follower: ZERO false drain when main_ss resolved!
    {
        MockConveyorPrefill pf;
        pf.main_ss = {&m[0], &m[1], &m[2], &m[3]};
        std::vector<MockSeg> segs = {
            MockSeg{toks.data(), 4096, 0, {}},                                  // lead (main_ss)
            MockSeg{toks.data(), 4096, 0, {&b[0][0], &b[0][1], &b[0][2], &b[0][3]}},  // follower
        };
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "lead+follower succeeded");
        CHECK(pf.drains == 1, "lead({}) + disjoint follower drains ONCE (0 false mid-cohort drain)");
    }

    // 2. Lead + partial-nullptr follower: MUST drain between them on stage-1 collision!
    {
        MockConveyorPrefill pf;
        pf.main_ss = {&m[0], &m[1], &m[2], &m[3]};
        std::vector<MockSeg> segs = {
            MockSeg{toks.data(), 4096, 0, {}},
            MockSeg{toks.data(), 4096, 0, {&b[0][0], nullptr, &b[0][2], &b[0][3]}},
        };
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "lead+partial-nullptr succeeded");
        CHECK(pf.drains == 2, "partial-nullptr follower triggers collision drain + final drain");
    }

    // 3. Lead + follower when main_ss unavailable: MUST conservatively drain!
    {
        MockConveyorPrefill pf;  // pf.main_ss empty!
        std::vector<MockSeg> segs = {
            MockSeg{toks.data(), 4096, 0, {}},
            MockSeg{toks.data(), 4096, 0, {&b[0][0], &b[0][1], &b[0][2], &b[0][3]}},
        };
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "lead+follower w/o main_ss succeeded");
        CHECK(pf.drains == 2, "unavailable main_ss conservatively triggers collision drain");
    }

    // 4. Sarathi mid-prompt piece continuation without yield: self-skip avoids false drain,
    //    preserves strict FIFO pos0 order, AND still honors STRATA_PF_CONVEYOR_PP4_MAX_DEPTH!
    {
        MockConveyorPrefill pf;
        pf.main_ss = {&m[0], &m[1], &m[2], &m[3]};
        // Simulate decoders live for piece 0 slicing (4096 of 12288), then decoders finish before
        // post-piece yield check -> piece 1 (8192) runs immediately for the SAME seg_idx=0!
        int poll = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 4096;
        ctx.has_active_decoders = [&]() {
            ++poll;
            return poll == 1;  // true when choosing piece_n=4096, false at post-piece yield check
        };
        ctx.yield_round_fn = [&](std::string&) { return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::vector<MockSeg> segs = {
            MockSeg{toks.data(), 12288, 0, {&b[0][0], &b[0][1], &b[0][2], &b[0][3]}},
        };
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "Sarathi self-skip run succeeded");
        CHECK(pf.calls.size() == 2u, "segment sliced into 2 pieces (4096 + 8192)");
        CHECK(pf.drains == 1, "same-segment continuation skips false self-collision drain (1 final drain only)");
        CHECK(pf.fifo_pos_order.size() == 2u && pf.fifo_pos_order[0] == 0 && pf.fifo_pos_order[1] == 4096,
              "FIFO stage pos0 order strictly preserved on self-skip");
    }
    {
        // Verify inflight.size() >= max_depth drain stays intact even on self-continuation!
        clear_all_env();
        set_env_var("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH", "1");
        prefill_conveyor_pp4_reset_for_tests_agx();
        MockConveyorPrefill pf;
        pf.main_ss = {&m[0], &m[1], &m[2], &m[3]};
        int poll = 0;
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = 4096;
        ctx.has_active_decoders = [&]() {
            ++poll;
            return poll == 1;
        };
        ctx.yield_round_fn = [&](std::string&) { return true; };
        ScopedSarathiYieldHookAgx guard(&ctx);
        std::vector<MockSeg> segs = {
            MockSeg{toks.data(), 12288, 0, {&b[0][0], &b[0][1], &b[0][2], &b[0][3]}},
        };
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "max_depth=1 run succeeded");
        CHECK(pf.drains == 2, "inflight.size() >= max_depth drain STILL fires on same-segment continuation");
    }

    // 5. Cohort-total micro-chunk sizing when packed conveyor declines (e.g. 8 x 3024 = 24,192 on PP4):
    //    Each segment individually is <=12K (would shrink to 1024), but cohort total is 24,192 (>12K) -> 2048!
    clear_all_env();
    set_env_var("STRATA_PREFILL_STAGE_MICRO_CHUNK", "1");
    reset_prefill_env_for_tests();
    {
        MockConveyorPrefill pf;
        pf.main_ss = {&m[0], &m[1], &m[2], &m[3]};
        std::vector<MockSeg> segs;
        for (int i = 0; i < 8; ++i) {
            segs.push_back(MockSeg{toks.data(), 3024, 0, {&b[i][0], &b[i][1], &b[i][2], &b[i][3]}});
        }
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "PP4 8x3024 cohort succeeded");
        CHECK(pf.calls.size() == 8u, "all 8 segments executed");
        for (const auto& c : pf.calls) {
            CHECK(c.forced_chunk == 2048, "PP4 8x3024 cohort total 24192 > 12K forces C=2048 (not 1024)");
        }
        CHECK(pf.drains == 1, "8 disjoint segments drain once");
    }
    {
        // PP2 8 x 8192 = 65,536 (>49K): cohort total forces C=4096 (not per-segment 1024)!
        MockConveyorPrefill pf;
        pf.main_ss = {&m[0], &m[1]};
        std::vector<MockSeg> segs;
        for (int i = 0; i < 8; ++i) {
            segs.push_back(MockSeg{toks.data(), 8192, 0, {&b[i][0], &b[i][1]}});
        }
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 2, segs, err, false), "PP2 8x8192 cohort succeeded");
        for (const auto& c : pf.calls) {
            CHECK(c.forced_chunk == 4096, "PP2 8x8192 cohort total 65536 > 49K forces C=4096");
        }
    }
    {
        // PP4 4 x 1500 = 6,000 (<=12K) with live stream_all_min=1536 -> clamped to 1536 (never 1024)!
        MockConveyorPrefill pf;
        pf.floor_sz = 1536;
        pf.main_ss = {&m[0], &m[1], &m[2], &m[3]};
        std::vector<MockSeg> segs;
        for (int i = 0; i < 4; ++i) {
            segs.push_back(MockSeg{toks.data(), 1500, 0, {&b[i][0], &b[i][1], &b[i][2], &b[i][3]}});
        }
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(pf, 4, segs, err, false), "PP4 4x1500 floor=1536 cohort succeeded");
        for (const auto& c : pf.calls) {
            CHECK(c.forced_chunk == 1536, "cohort-total micro-chunk strictly clamps to live floor=1536");
        }
    }

    // 6. Registry-backed main_ss[st] auto-discovery path (identical to real Prefill via agx_ext()):
    //    Stage 0 records main_ss[0] in prefill_conveyor_bind_stage0_and_run_agx and Stages 1..3 record
    //    main_ss[1..3] in ScopedPrefillConveyorStageBind -> subsequent lead+follower drains ONCE!
    {
        clear_all_env();
        struct FakeExtPtr {
            const void* ptr = nullptr;
            const void* get() const noexcept { return ptr; }
        };
        struct FakeSeg {
            const int64_t* tokens = nullptr;
            int64_t n = 0;
            int64_t pos0 = 0;
            std::vector<strata::core::SessionState*> stage_ss;
        };
        int stage_tokens[4] = {100, 101, 102, 103};
        strata::core::SessionState main_s[4]{};
        strata::core::SessionState slot_s[4]{};
        struct RegistryPrefill {
            FakeExtPtr exts[4];
            strata::core::SessionState* ss_slots[4];
            int drains = 0;
            int64_t chunk() const noexcept { return 4096; }
            const FakeExtPtr& agx_ext() const noexcept { return exts[0]; }
            bool run_nodrain_agx(const int64_t*, int64_t, int64_t, std::string&,
                                 const std::vector<strata::core::SessionState*>* stage_ss, size_t seg_idx) {
                return prefill_conveyor_bind_stage0_and_run_agx(
                    exts[0], ss_slots[0], stage_ss, seg_idx,
                    [&]() {
                        PrefillConveyorTag tag = prefill_conveyor_next_tag_agx(exts[0]);
                        for (int st = 1; st < 4; ++st) {
                            ScopedPrefillConveyorStageBind<strata::core::SessionState*> bind(
                                exts[st], ss_slots[st], tag);
                            tag = prefill_conveyor_next_tag_agx(exts[st]);
                        }
                        return true;
                    });
            }
            bool drain_conveyor_agx(std::string&, bool) {
                ++drains;
                return true;
            }
        } rpf;
        for (int st = 0; st < 4; ++st) {
            rpf.exts[st].ptr = &stage_tokens[st];
            rpf.ss_slots[st] = &main_s[st];
        }
        std::vector<FakeSeg> segs = {
            FakeSeg{toks.data(), 4096, 0, {}},
            FakeSeg{toks.data(), 4096, 0, {&slot_s[0], &slot_s[1], &slot_s[2], &slot_s[3]}},
        };
        std::string err;
        CHECK(prefill_run_conveyor_pp4_agx(rpf, 4, segs, err, false),
              "registry-backed main_ss lead+follower succeeded");
        CHECK(rpf.drains == 1,
              "registry-backed main_ss auto-discovery eliminates false lead-vs-bslot drain (drains==1)");
        // Verify partial-nullptr follower against registry-discovered main_ss[1] STILL drains!
        rpf.drains = 0;
        segs[1].stage_ss[1] = nullptr;
        CHECK(prefill_run_conveyor_pp4_agx(rpf, 4, segs, err, false),
              "registry-backed partial-nullptr run succeeded");
        CHECK(rpf.drains == 2,
              "registry-backed main_ss catches partial-nullptr collision (drains==2)");
    }

    clear_all_env();
    std::printf("[PASS] test_conveyor_e2e_lead_follower_sarathi_and_cohort_sizing\n");
}

}  // namespace

int main() {
    test_env_parsing_and_alias_precedence();
    test_stage_micro_chunk_pp2_pp4_and_floor_clamping();
    test_scaled_tail_balance_and_hc_strip_and_graph();
    test_conveyor_main_ss_collision_and_partial_nullptr();
    test_conveyor_e2e_lead_follower_sarathi_and_cohort_sizing();
    if (g_failures != 0) {
        std::fprintf(stderr, "prefill_chunk_plan_agx_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("prefill_chunk_plan_agx_test: ALL PASSED\n");
    return 0;
}
