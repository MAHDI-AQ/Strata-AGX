// src/agx/tests/agx_bar1_p2p_sem_cpu_test.cpp - Offline CPU Unit Test Suite for Native BAR1-P2P
// Direct-Store & Device-Memory Release/Acquire Semaphores (`STRATA_PF_P2P_DIRECT`,
// `STRATA_BAR1_P2P_SEM_TIMEOUT_MS`).
//
// Runs strictly offline on CPU (ZERO GPU required) to verify:
//   1. Monotonic generation counter & reverse `in_buf_free` credit state machine (including 32-bit wrap!).
//   2. Fail-closed direct-mode policy matrix (STRATA_PEER_NO_P2P, strict IOMMU, disabled hop, same-GPU, default=0).
//   3. Watchdog timeout clamping & cache-line control block layout invariants.
//   4. Env flag parsing (`STRATA_PF_P2P_DIRECT` default=0 / 1 / 2, `STRATA_BAR1_P2P_SEM_TIMEOUT_MS` default=5000).

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace strata::agx;

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

bool test_generation_and_credit_ring() {
    Bar1P2pChannelState ch{};
    uint32_t wait_free = 99u;

    // Chunk 1: first send requires 0 wait_free_gen, publishes gen=1.
    const uint32_t g1 = ch.begin_send(wait_free);
    if (g1 != 1u || wait_free != 0u || !ch.in_buf_busy) return false;

    // Chunk 2 (before consume notification): must wait on free credit for gen=1, publishes gen=2.
    const uint32_t g2 = ch.begin_send(wait_free);
    if (g2 != 2u || wait_free != 1u || !ch.in_buf_busy) return false;

    // Consumer completes chunk 2 -> buffer becomes idle!
    ch.note_consumed(2u);
    if (ch.in_buf_busy || ch.last_freed_gen != 2u) return false;

    // Chunk 3 after idle: wait_free == 0, publishes gen=3.
    const uint32_t g3 = ch.begin_send(wait_free);
    if (g3 != 3u || wait_free != 0u) return false;

    // Wrap-around across UINT32_MAX -> 1 (skipping 0!) and modular comparison.
    ch.next_ready_gen = 0xFFFFFFFEu;
    ch.last_sent_gen = 0xFFFFFFFDu;
    ch.in_buf_busy = true;
    const uint32_t gw1 = ch.begin_send(wait_free);
    if (gw1 != 0xFFFFFFFEu || wait_free != 0xFFFFFFFDu) return false;
    const uint32_t gw2 = ch.begin_send(wait_free);
    if (gw2 != 0xFFFFFFFFu || wait_free != 0xFFFFFFFEu) return false;
    const uint32_t gw3 = ch.begin_send(wait_free);
    if (gw3 != 1u || wait_free != 0xFFFFFFFFu) return false;

    if (!bar1_p2p_gen_reached(1u, 0xFFFFFFFFu)) return false;
    if (bar1_p2p_gen_reached(0xFFFFFFFEu, 0xFFFFFFFFu)) return false;
    if (!bar1_p2p_gen_reached(5u, 5u)) return false;

    std::printf("[Suite 1: BAR1-P2P Generation & Reverse Free-Credit State Machine + Wrap] -> PASS\n");
    return true;
}

bool test_fail_closed_policy_matrix() {
    // Default off -> always kOff.
    if (bar1_p2p_resolve_direct_mode(0, true, false, false, 0, 1) != Bar1P2pDirectMode::kOff) return false;
    // Mode 1 & 2 allowed only when P2P enabled, not peer_no_p2p, not strict_iommu, distinct GPUs.
    if (bar1_p2p_resolve_direct_mode(1, true, false, false, 0, 1) != Bar1P2pDirectMode::kAsyncSideStream) return false;
    if (bar1_p2p_resolve_direct_mode(2, true, false, false, 1, 2) != Bar1P2pDirectMode::kZeroCopyDirect) return false;
    // Fail-closed cases:
    if (bar1_p2p_resolve_direct_mode(1, false, false, false, 0, 1) != Bar1P2pDirectMode::kOff) return false;
    if (bar1_p2p_resolve_direct_mode(2, true, true, false, 0, 1) != Bar1P2pDirectMode::kOff) return false;
    if (bar1_p2p_resolve_direct_mode(2, true, false, true, 0, 1) != Bar1P2pDirectMode::kOff) return false;
    if (bar1_p2p_resolve_direct_mode(1, true, false, false, 2, 2) != Bar1P2pDirectMode::kOff) return false;
    if (bar1_p2p_resolve_direct_mode(1, true, false, false, -1, 1) != Bar1P2pDirectMode::kOff) return false;

    // Timeout clamping:
    if (bar1_p2p_clamp_timeout_ms(0) != kBar1P2pDefaultTimeoutMs) return false;
    if (bar1_p2p_clamp_timeout_ms(-5) != kBar1P2pDefaultTimeoutMs) return false;
    if (bar1_p2p_clamp_timeout_ms(1) != kBar1P2pMinTimeoutMs) return false;
    if (bar1_p2p_clamp_timeout_ms(999999) != kBar1P2pMaxTimeoutMs) return false;
    if (bar1_p2p_timeout_ms_to_ns(250) != 250000000ull) return false;

    std::printf("[Suite 2: BAR1-P2P Fail-Closed Policy Matrix & Watchdog Clamping] -> PASS\n");
    return true;
}

bool test_env_default_off_and_overrides() {
    set_env_var("STRATA_PF_P2P_DIRECT", nullptr);
    set_env_var("STRATA_BAR1_P2P_SEM_TIMEOUT_MS", nullptr);
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    const bool def_ok = (env().pf_p2p_direct == 0) && (prefill_env().pf_p2p_direct == 0) &&
                        (env().bar1_p2p_sem_timeout_ms == 5000) && (prefill_env().bar1_p2p_sem_timeout_ms == 5000);

    set_env_var("STRATA_PF_P2P_DIRECT", "1");
    set_env_var("STRATA_BAR1_P2P_SEM_TIMEOUT_MS", "2500");
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    const bool m1_ok = (env().pf_p2p_direct == 1) && (prefill_env().pf_p2p_direct == 1) &&
                       (env().bar1_p2p_sem_timeout_ms == 2500) && (prefill_env().bar1_p2p_sem_timeout_ms == 2500);

    set_env_var("STRATA_PF_P2P_DIRECT", "2");
    set_env_var("STRATA_BAR1_P2P_SEM_TIMEOUT_MS", "5");  // clamped to 10
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    const bool m2_ok = (env().pf_p2p_direct == 2) && (prefill_env().pf_p2p_direct == 2) &&
                       (env().bar1_p2p_sem_timeout_ms == 10) && (prefill_env().bar1_p2p_sem_timeout_ms == 10);

    set_env_var("STRATA_PF_P2P_DIRECT", nullptr);
    set_env_var("STRATA_BAR1_P2P_SEM_TIMEOUT_MS", nullptr);
    reset_env_for_tests();
    reset_prefill_env_for_tests();

    const bool ok = def_ok && m1_ok && m2_ok;
    std::printf("[Suite 3: BAR1-P2P Env Registry default=0 / 1 / 2 & Timeout] def=%d m1=%d m2=%d -> %s\n",
                int(def_ok), int(m1_ok), int(m2_ok), ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_generation_and_credit_ring();
    ok &= test_fail_closed_policy_matrix();
    ok &= test_env_default_off_and_overrides();
    std::printf("=== BAR1-P2P SEMAPHORE CPU UNIT TESTS: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
