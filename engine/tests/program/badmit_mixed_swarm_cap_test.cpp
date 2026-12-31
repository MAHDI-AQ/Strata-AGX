// tests/program/badmit_mixed_swarm_cap_test.cpp - Host unit tests for mixed-decode-safe
// BADMIT sub-cohort token-volume splitting and inter-leader pump_interleave_fn() safety guards.
#define STRATA_BADMIT_CPU_STANDALONE 1

#include "strata/agx/badmit_driver.hpp"

#include <cstdio>
#include <vector>

static int g_fails = 0;
#define CHECK(expr)                                                           \
    do {                                                                      \
        if (!(expr)) {                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);       \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

int main() {
    using namespace strata::agx;

    // 1. Default-OFF opt-in invariants (0-ULP unchanged when STRATA_BADMIT_MIXED_SWARM_CAP unset).
    CHECK(!badmit_mixed_swarm_cap_agx());
    CHECK(badmit_subcohort_max_toks_agx() == 0);

    // 2. Full 16-state truth table for `badmit_should_interleave_leader_pump_agx`:
    //    MUST return true IFF (mixed_swarm_cap_on && !conc_green_active && !any_shared_kv_flag && has_active_decoders).
    for (int cap = 0; cap <= 1; ++cap) {
        for (int green = 0; green <= 1; ++green) {
            for (int skv = 0; skv <= 1; ++skv) {
                for (int dec = 0; dec <= 1; ++dec) {
                    const bool got = badmit_should_interleave_leader_pump_agx(
                        cap != 0, green != 0, skv != 0, dec != 0);
                    const bool want = (cap != 0) && (green == 0) && (skv == 0) && (dec != 0);
                    CHECK(got == want);
                }
            }
        }
    }

    // 3. Token-volume sub-cohort wave splitting under !any_shared_kv_flag vs fail-closed shared KV.
    {
        std::vector<int64_t> segs_6x8k = {8192, 8192, 8192, 8192, 8192, 8192};
        // !any_shared_kv_flag with max_wave_toks=16384 -> 3 waves of 2x8192 (=16384).
        auto w_ok = badmit_plan_subcohort_waves_agx(
            segs_6x8k.size(), /*stream_on=*/true, /*subcohort_size=*/8, /*any_shared_kv=*/false,
            /*total_pf_toks=*/49152, /*min_pf_toks=*/8192, &segs_6x8k, /*max_wave_toks=*/16384);
        CHECK(w_ok.size() == 3u);
        CHECK(w_ok[0].first == 0u && w_ok[0].second == 2u);
        CHECK(w_ok[1].first == 2u && w_ok[1].second == 4u);
        CHECK(w_ok[2].first == 4u && w_ok[2].second == 6u);

        // any_shared_kv_flag == true MUST fail closed to a single wave [0, 6).
        auto w_skv = badmit_plan_subcohort_waves_agx(
            segs_6x8k.size(), /*stream_on=*/true, /*subcohort_size=*/8, /*any_shared_kv=*/true,
            /*total_pf_toks=*/49152, /*min_pf_toks=*/8192, &segs_6x8k, /*max_wave_toks=*/16384);
        CHECK(w_skv.size() == 1u && w_skv[0].first == 0u && w_skv[0].second == 6u);

        // Oversized single segments (> max_wave_toks) still emit >= 1 segment/wave without stalling.
        std::vector<int64_t> segs_big = {24576, 4096, 20480};
        auto w_big = badmit_plan_subcohort_waves_agx(
            segs_big.size(), /*stream_on=*/true, /*subcohort_size=*/8, /*any_shared_kv=*/false,
            /*total_pf_toks=*/49152, /*min_pf_toks=*/8192, &segs_big, /*max_wave_toks=*/16384);
        CHECK(w_big.size() == 3u);
        CHECK(w_big[0].first == 0u && w_big[0].second == 1u);
        CHECK(w_big[1].first == 1u && w_big[1].second == 2u);
        CHECK(w_big[2].first == 2u && w_big[2].second == 3u);

        // Short SUS24/FAN24 cohort (<= min_pf_toks=8192) stays atomic [0, 24).
        std::vector<int64_t> sus24(24, 58);
        auto w_sus = badmit_plan_subcohort_waves_agx(
            sus24.size(), /*stream_on=*/true, /*subcohort_size=*/8, /*any_shared_kv=*/false,
            /*total_pf_toks=*/1392, /*min_pf_toks=*/8192, &sus24, /*max_wave_toks=*/16384);
        CHECK(w_sus.size() == 1u && w_sus[0].first == 0u && w_sus[0].second == 24u);
    }

    if (g_fails != 0) {
        std::printf("badmit_mixed_swarm_cap_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("badmit_mixed_swarm_cap_test: ALL PASSED\n");
    return 0;
}
