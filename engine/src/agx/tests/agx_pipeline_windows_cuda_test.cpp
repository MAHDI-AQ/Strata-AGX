// src/agx/tests/agx_pipeline_windows_cuda_test.cpp
// CPU-standalone unit & state-machine verification suite for CUDA --pipeline-windows 2.
// Covers all 7 multi-stage overlapped speculative decode hazards:
//   H1: Solo ReplaySSM / State16 sidecar guard (!always_publish) + 0-ULP PlSnap rollback model.
//   H2: STOP -> BGEN handoff drop_window() on both !B.launched and B.launched (undo_keep == 0).
//   H3: sn.side -> pl_stream WAR event ordering on doomed rollback, non-spec commits & pl_drain.
//   H4: Odd-parity hand_b[si] BAR1-P2P policy mirroring hand[si] (hop mask + host fallback).
//   H5: CUDA3 <-> CUDA0 wrap hop (kP2pHopGroupMtp bit 3) before mtp.bind() + host fallback.
//   H6: a_whole() MoE-truncation short-circuit to 0.0f when active_len < T.
//   H7: Middle front-stage PlSnap VRAM reserve + fail-closed static-AR exec_nr_ capture skip.

#include "strata/agx/env.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/pipeline_windows_agx.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    if (val == nullptr) {
        _putenv_s(name, "");
    } else {
        _putenv_s(name, val);
    }
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

// -------------------------------------------------------------------------------------------------
// Suite 1: Hazard 1 (P0 KL — GDN ReplaySSM / State16 solo guard + 0-ULP rollback simulation)
// -------------------------------------------------------------------------------------------------
void test_hazard1_gdn_sidecar_guard() {
    check(!strata::agx::pipeline_solo_gdn_sidecar_allowed_agx(/*always_publish=*/true),
          "H1: solo ReplaySSM/State16 must be disabled when always_publish=true (pipelined ver/ver_b)");
    check(strata::agx::pipeline_solo_gdn_sidecar_allowed_agx(/*always_publish=*/false),
          "H1: solo ReplaySSM/State16 remains allowed when always_publish=false (non-pipelined)");

    // Simulate canonical ss.gdn_state vs buggy sidecar ring under speculative B rollback.
    // Canonical path: A commits directly to ss.gdn_state; B's speculative work is undone by
    // restoring PlSnap(pre-A) and replaying A's real accept count (a + 1).
    auto step_state = [](double s, int tok) -> double { return s * 0.9 + static_cast<double>(tok) * 0.125; };
    const double s_pre_a = 1.25;
    const std::array<int, 4> a_tok = {10, 20, 30, 40};
    const std::array<int, 3> b_tok = {99, 88, 77};
    const int real_keep = 2;  // A accepted 2 of 4 tokens (off-path -> B doomed!)

    // Oracle serial result after keeping 2 tokens of A:
    double s_oracle = s_pre_a;
    for (int i = 0; i < real_keep; ++i) s_oracle = step_state(s_oracle, a_tok[static_cast<size_t>(i)]);

    // Pipelined path with Hazard 1 fix (canonical ss.gdn_state, no hidden sidecar ring):
    double ss_gdn = s_pre_a;
    const double pl_snap_a = ss_gdn;  // snap_take(st, A.seq) before A spec-commit
    // Speculative commit of A (all 4 tokens) before launching B:
    for (int t : a_tok) ss_gdn = step_state(ss_gdn, t);
    // B runs reading post-A ss_gdn (does not mutate ss_gdn before commit).
    // Verdict arrives off-path (real_keep = 2): restore PlSnap(A) + replay A(real_keep):
    ss_gdn = pl_snap_a;
    for (int i = 0; i < real_keep; ++i) ss_gdn = step_state(ss_gdn, a_tok[static_cast<size_t>(i)]);
    check(ss_gdn == s_oracle, "H1: canonical ss.gdn_state + PlSnap rollback matches serial oracle at 0-ULP");

    // Demonstrate what the unguarded sidecar ring bug did (B overwrote shared ring with b_tok):
    double buggy_ring_tail = ss_gdn;
    for (int t : b_tok) buggy_ring_tail = step_state(buggy_ring_tail, t);
    check(buggy_ring_tail != s_oracle, "H1: unguarded sidecar ring diverges from oracle (proves bug & guard)");
}

// -------------------------------------------------------------------------------------------------
// Suite 2: Hazard 2 (P0 KL — STOP -> BGEN handoff drop_window across all stages)
// -------------------------------------------------------------------------------------------------
struct MockStageState {
    uint64_t gdn = 0;
    uint64_t idx_tail = 0;
    uint64_t ple_hist = 0;
    int32_t ple_prev[2] = {-1, -1};
    // Per-parity Verifier private snapshots (0 = even, 1 = odd)
    uint64_t tail_snap[2] = {0, 0};
    uint64_t hist_snap[2] = {0, 0};
    // PlSnap double buffers
    uint64_t pl_snap_gdn[2] = {0, 0};
};

void test_hazard2_stop_handoff_drop_window() {
    // 4-stage pipeline: stages 0,1,2 are front stages (pl_nf=3), stage 3 is last stage.
    constexpr int kStages = 4;
    constexpr int kPlNf = 3;

    auto init_stages = []() {
        std::array<MockStageState, kStages> st{};
        for (int s = 0; s < kStages; ++s) {
            st[s].gdn = 1000u + static_cast<uint64_t>(s);
            st[s].idx_tail = 2000u + static_cast<uint64_t>(s);
            st[s].ple_hist = (s == 0) ? 3000u : 0u;
            st[s].ple_prev[0] = 41;
            st[s].ple_prev[1] = 42;
        }
        return st;
    };

    auto run_verify_on_stage = [](MockStageState& st, int s, int par, uint64_t dirty_tag) {
        // Verifier::record_window snapshots idx_tail & ple.hist BEFORE writing dirty window tokens.
        st.tail_snap[par] = st.idx_tail;
        if (s == 0) st.hist_snap[par] = st.ple_hist;
        st.idx_tail = dirty_tag + static_cast<uint64_t>(s);
        if (s == 0) st.ple_hist = dirty_tag + 900u;
    };

    auto run_drop_window_chain = [&](std::array<MockStageState, kStages>& st, int par) {
        // Mirrors Verifier::drop_window() walking next_ from stage 0 -> kStages-1.
        for (int s = 0; s < kStages; ++s) {
            st[s].idx_tail = st[s].tail_snap[par];
            if (s == 0) st[s].ple_hist = st[s].hist_snap[par];
        }
    };

    // Case 2A: stop_skip with B.launched == false (A ran all 4 stages, never committed)
    {
        auto st = init_stages();
        const auto pre_a = st;
        const int a_par = 0;
        for (int s = 0; s < kStages; ++s) run_verify_on_stage(st[s], s, a_par, 7700u);

        const auto plan = strata::agx::compute_pipeline_stop_rollback_plan(kPlNf, /*a_com=*/0u, /*b_launched=*/false, true);
        check(plan.drop_window_now && !plan.defer_to_doomed_undo && !plan.drop_window_on_undo,
              "H2A: !B.launched drops window immediately via VF(0, A).drop_window()");
        check(plan.gdn_restore_stage_mask == 0u && plan.war_wait_doomed_stage_mask == 0u,
              "H2A: !B.launched needs no GDN undo restore");

        if (plan.drop_window_now) run_drop_window_chain(st, a_par);
        for (int s = 0; s < kStages; ++s) {
            check(st[s].gdn == pre_a[s].gdn && st[s].idx_tail == pre_a[s].idx_tail &&
                  st[s].ple_hist == pre_a[s].ple_hist && st[s].ple_prev[0] == pre_a[s].ple_prev[0] &&
                  st[s].ple_prev[1] == pre_a[s].ple_prev[1],
                  "H2A: !B.launched stop_skip restores exact pre-A state across all 4 stages");
        }
    }

    // Case 2B: stop_skip with B.launched == true across partial & full A.com masks (0x1, 0x3, 0x7)
    for (uint32_t a_com : {0x1u, 0x3u, 0x7u}) {
        auto st = init_stages();
        const auto pre_a = st;
        const int a_par = 1;
        const int b_par = 0;  // opposite parity!
        int32_t undo_ple[2] = {-1, -1};

        // A snapshots GDN and runs verify on all 4 stages.
        for (int s = 0; s < kPlNf; ++s) st[s].pl_snap_gdn[a_par] = st[s].gdn;
        for (int s = 0; s < kStages; ++s) run_verify_on_stage(st[s], s, a_par, 8800u);

        // B launches on front stages marked in a_com: spec-commits A, snapshots post-A GDN, runs B verify.
        for (int s = 0; s < kPlNf; ++s) {
            if ((a_com & (1u << s)) == 0u) continue;
            if (s == 0) {
                undo_ple[0] = st[0].ple_prev[0];
                undo_ple[1] = st[0].ple_prev[1];
                st[0].ple_prev[0] = 101;
                st[0].ple_prev[1] = 102;
            }
            st[s].gdn = 5500u + static_cast<uint64_t>(s);  // A spec-committed
            st[s].pl_snap_gdn[b_par] = st[s].gdn;          // snap_take(s, B.seq)
            run_verify_on_stage(st[s], s, b_par, 9900u);   // B writes opposite parity snaps + dirty idx_tail/ple_hist
        }

        const auto plan = strata::agx::compute_pipeline_stop_rollback_plan(kPlNf, a_com, /*b_launched=*/true, true);
        check(!plan.drop_window_now && plan.defer_to_doomed_undo && plan.drop_window_on_undo,
              "H2B: B.launched defers drop_window to doomed undo once !D.fl");
        check(plan.gdn_restore_stage_mask == a_com && plan.war_wait_doomed_stage_mask == a_com && plan.restore_ple_prev,
              "H2B: B.launched restores GDN & waits WAR event on exact committed front stages + ple_prev");

        // Execute doomed undo (undo_keep == 0):
        for (int s = 0; s < kPlNf; ++s) {
            if ((plan.gdn_restore_stage_mask & (1u << s)) == 0u) continue;
            st[s].gdn = st[s].pl_snap_gdn[a_par];
            if (s == 0 && plan.restore_ple_prev) {
                st[0].ple_prev[0] = undo_ple[0];
                st[0].ple_prev[1] = undo_ple[1];
            }
        }
        if (plan.drop_window_on_undo) run_drop_window_chain(st, a_par);

        for (int s = 0; s < kStages; ++s) {
            check(st[s].gdn == pre_a[s].gdn && st[s].idx_tail == pre_a[s].idx_tail &&
                  st[s].ple_hist == pre_a[s].ple_hist && st[s].ple_prev[0] == pre_a[s].ple_prev[0] &&
                  st[s].ple_prev[1] == pre_a[s].ple_prev[1],
                  "H2B: B.launched stop_skip restores exact pre-A state across all 4 stages (even uncommitted ones)");
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Suite 3: Hazard 3 (P1 racecheck WAR — stream-event happens-before verifier)
// -------------------------------------------------------------------------------------------------
void test_hazard3_war_event_ordering() {
    constexpr int kPlNf = 3;
    // Check commit WAR wait mask for all combinations of A.com across 3 front stages:
    for (uint32_t a_com = 0; a_com < 8u; ++a_com) {
        const uint32_t m_on = strata::agx::pipeline_commit_war_wait_mask(kPlNf, a_com, /*snap_overlap=*/true);
        const uint32_t m_off = strata::agx::pipeline_commit_war_wait_mask(kPlNf, a_com, /*snap_overlap=*/false);
        check(m_on == (0x7u & ~a_com), "H3: commit WAR wait mask covers every uncommitted front stage when overlap=true");
        check(m_off == 0u, "H3: commit WAR wait mask is 0 when snap_overlap=false");
    }

    // State-machine simulation tracking pending sn.side reads of sn.state on each front stage.
    // Any write to sn.state while side_read_pending[st] == true without waiting on the matching
    // event flags an immediate WAR race violation.
    uint32_t rng = 0xC0FFEE17u;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };

    int war_violations = 0;
    int seq = 0;
    for (int iter = 0; iter < 1000; ++iter) {
        std::array<bool, kPlNf> side_read_pending = {false, false, false};
        std::array<int, kPlNf> side_read_par = {-1, -1, -1};

        auto snap_take = [&](int st, int w_seq) {
            side_read_pending[st] = true;
            side_read_par[st] = w_seq & 1;
        };
        auto wait_ev = [&](int st, int w_seq) {
            if (side_read_pending[st] && side_read_par[st] == (w_seq & 1)) {
                side_read_pending[st] = false;
            }
        };
        auto write_state = [&](int st) {
            if (side_read_pending[st]) ++war_violations;
        };

        const int a_seq = seq++;
        const int b_seq = seq++;
        // A launches on all front stages:
        for (int st = 0; st < kPlNf; ++st) snap_take(st, a_seq);

        // B optionally launches on front stages 0..b_depth-1:
        const int b_depth = static_cast<int>(next_u32() % (kPlNf + 1));
        uint32_t a_com = 0u;
        for (int st = 0; st < b_depth; ++st) {
            // Line 33337: wait sn.ev[A.seq & 1], spec-commit A, then snap_take(st, B.seq)
            wait_ev(st, a_seq);
            write_state(st);
            snap_take(st, b_seq);
            a_com |= (1u << st);
        }

        const uint32_t outcome = next_u32() % 3u;
        if (outcome == 0u) {
            // Verdict off-path (or on-path) non-speculative commits on uncommitted front stages:
            const uint32_t wait_mask = strata::agx::pipeline_commit_war_wait_mask(kPlNf, a_com, true);
            for (int st = 0; st < kPlNf; ++st) {
                if ((a_com & (1u << st)) == 0u) {
                    if ((wait_mask & (1u << st)) != 0u) wait_ev(st, a_seq);
                    write_state(st);
                }
            }
            if (b_depth > 0) {
                // Doomed D rollback: wait sn.ev[D.seq & 1] BEFORE overwriting sn.state!
                for (int st = 0; st < kPlNf; ++st) {
                    if ((a_com & (1u << st)) == 0u) continue;
                    wait_ev(st, b_seq);
                    write_state(st);
                }
            }
        } else if (outcome == 1u) {
            // stop_skip:
            const auto plan = strata::agx::compute_pipeline_stop_rollback_plan(kPlNf, a_com, b_depth > 0, true);
            for (int st = 0; st < kPlNf; ++st) {
                if ((plan.war_wait_doomed_stage_mask & (1u << st)) != 0u) wait_ev(st, b_seq);
                if ((plan.gdn_restore_stage_mask & (1u << st)) != 0u) write_state(st);
            }
            // pl_drain syncs sn.side on all front stages:
            for (int st = 0; st < kPlNf; ++st) side_read_pending[st] = false;
            for (int st = 0; st < kPlNf; ++st) write_state(st);  // next request writes safely
        } else {
            // On-path promotion: commit uncommitted front stages, then pl_drain at end:
            const uint32_t wait_mask = strata::agx::pipeline_commit_war_wait_mask(kPlNf, a_com, true);
            for (int st = 0; st < kPlNf; ++st) {
                if ((a_com & (1u << st)) == 0u) {
                    if ((wait_mask & (1u << st)) != 0u) wait_ev(st, a_seq);
                    write_state(st);
                }
            }
            for (int st = 0; st < kPlNf; ++st) side_read_pending[st] = false;
        }
    }
    check(war_violations == 0, "H3: 1000 randomized multi-stage pipeline traces have 0 sn.side->pl_stream WAR races");
}

// -------------------------------------------------------------------------------------------------
// Suite 4 & 5: Hazard 4 (hand_b BAR1-P2P) & Hazard 5 (CUDA3<->CUDA0 wrap hop kP2pHopGroupMtp)
// -------------------------------------------------------------------------------------------------
void test_hazard4_and_5_p2p_policy() {
    // Hazard 4 legacy predicate:
    check(!strata::agx::pipeline_p2p_handoff_requested(nullptr, false), "H4: unset + partial_p2p=0 -> false");
    check(!strata::agx::pipeline_p2p_handoff_requested("", false), "H4: empty + partial_p2p=0 -> false");
    check(!strata::agx::pipeline_p2p_handoff_requested("0", false), "H4: '0' + partial_p2p=0 -> false");
    check(strata::agx::pipeline_p2p_handoff_requested("1", false), "H4: STRATA_P2P_HANDOFF=1 -> true");
    check(strata::agx::pipeline_p2p_handoff_requested(nullptr, true), "H4: partial_p2p=1 -> true");

    // Hazard 5 wrap-hop trigger predicate:
    check(strata::agx::pipeline_mtp_stage0_needs_wrap_p2p(true, true, 3, 0),
          "H5: pipe && mtp_first && CUDA3 != CUDA0 -> needs wrap hop");
    check(!strata::agx::pipeline_mtp_stage0_needs_wrap_p2p(false, true, 3, 0),
          "H5: !pipe -> no wrap hop");
    check(!strata::agx::pipeline_mtp_stage0_needs_wrap_p2p(true, false, 3, 0),
          "H5: !mtp_first -> no wrap hop");
    check(!strata::agx::pipeline_mtp_stage0_needs_wrap_p2p(true, true, 0, 0),
          "H5: same device -> no wrap hop");
    check(!strata::agx::pipeline_mtp_stage0_needs_wrap_p2p(true, true, -1, 0),
          "H5: invalid last_dev -> no wrap hop");

    // Exercise actual partial_p2p hop policy across STRATA_P2P_HOP_MASK=0xF, 0x7, 0x0, and STRATA_PEER_NO_P2P=1.
    set_env_var("STRATA_PEER_NO_P2P", nullptr);
    set_env_var("STRATA_P2P_HOP_MASK", "0xF");
    strata::agx::reset_env_for_tests();
    bool explicit_mask = false;
    check(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage01, false, &explicit_mask) && explicit_mask,
          "H4: mask 0xF enables hop 0 (0->1) for hand_b");
    check(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage12, false, &explicit_mask) && explicit_mask,
          "H4: mask 0xF enables hop 1 (1->2) for hand_b");
    check(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage23, false, &explicit_mask) && explicit_mask,
          "H4: mask 0xF enables hop 2 (2->3) for hand_b");
    check(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopGroupMtp, true, &explicit_mask) && explicit_mask,
          "H5: mask 0xF enables hop 3 (CUDA3<->CUDA0 wrap) for mtp_first");

    set_env_var("STRATA_P2P_HOP_MASK", "0x7");
    strata::agx::reset_env_for_tests();
    check(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage23, false),
          "H4: mask 0x7 keeps stage 2->3 enabled");
    check(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopGroupMtp, true),
          "H5: mask 0x7 cleanly blocks hop 3 (host-bounce fallback via cudaMemcpyDefault)");

    set_env_var("STRATA_P2P_HOP_MASK", "0x0");
    strata::agx::reset_env_for_tests();
    check(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage01, true),
          "H4: mask 0x0 forces host fallback on all hand_b hops");
    check(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopGroupMtp, true),
          "H5: mask 0x0 forces host fallback on MTP wrap hop");

    set_env_var("STRATA_P2P_HOP_MASK", "0xF");
    set_env_var("STRATA_PEER_NO_P2P", "1");
    strata::agx::reset_env_for_tests();
    check(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage01, true),
          "H4: STRATA_PEER_NO_P2P=1 fails closed even with mask 0xF");
    check(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopGroupMtp, true),
          "H5: STRATA_PEER_NO_P2P=1 fails closed on MTP wrap hop");

    // Clean env restore
    set_env_var("STRATA_PEER_NO_P2P", nullptr);
    set_env_var("STRATA_P2P_HOP_MASK", nullptr);
    strata::agx::reset_env_for_tests();
}

// -------------------------------------------------------------------------------------------------
// Suite 6: Hazard 6 (P2 Perf — a_whole() short-circuits to 0.0f under solo MoE truncation)
// -------------------------------------------------------------------------------------------------
void test_hazard6_a_whole_trunc_gate() {
    check(strata::agx::pipeline_a_whole_after_trunc(0.95f, /*T=*/6, /*trunc_active_len=*/4) == 0.0f,
          "H6: truncated A (4 < 6) forces a_whole() == 0.0f so doomed B is never launched");
    check(strata::agx::pipeline_a_whole_after_trunc(0.82f, /*T=*/6, /*trunc_active_len=*/5) == 0.0f,
          "H6: truncated A (5 < 6) forces a_whole() == 0.0f");
    check(std::fabs(strata::agx::pipeline_a_whole_after_trunc(0.82f, /*T=*/6, /*trunc_active_len=*/6) - 0.82f) < 1e-7f,
          "H6: untruncated A (6 == 6) preserves exact a_whole() probability");
    check(std::fabs(strata::agx::pipeline_a_whole_after_trunc(0.75f, /*T=*/1, /*trunc_active_len=*/1) - 0.75f) < 1e-7f,
          "H6: T=1 preserves exact a_whole()");
}

// -------------------------------------------------------------------------------------------------
// Suite 7: Hazard 7 (P2 VRAM hygiene — middle front-stage PlSnap reserve + static-AR exec_nr_ skip)
// -------------------------------------------------------------------------------------------------
void test_hazard7_vram_hygiene() {
    // 16.75 MiB per GDN snapshot on 8-layer middle stage -> 33.5 MiB double-buffered PlSnap:
    const size_t snap_bytes = static_cast<size_t>(16u * 1024u * 1024u + 768u * 1024u);
    check(strata::agx::pipeline_front_stage_snap_reserve_bytes_agx(2, true, snap_bytes) ==
              static_cast<int64_t>(2u * snap_bytes),
          "H7a: middle front stage reserves exact 2 * gdn_snapshot_bytes when pipeline_windows >= 2");
    check(strata::agx::pipeline_front_stage_snap_reserve_bytes_agx(2, false, snap_bytes) == 0,
          "H7a: last stage reserves 0 PlSnap bytes");
    check(strata::agx::pipeline_front_stage_snap_reserve_bytes_agx(1, true, snap_bytes) == 0,
          "H7a: pipeline_windows == 1 reserves 0 PlSnap bytes");
    check(strata::agx::pipeline_front_stage_snap_reserve_bytes_agx(0, true, snap_bytes) == 0,
          "H7a: pipeline_windows == 0 reserves 0 PlSnap bytes");

    // Static-AR eligibility predicate (fail-closed on any dynamic residency mutator):
    check(strata::agx::pipeline_config_is_static_ar(true, false, 0, false, false, false),
          "H7b: no_prefill_borrow + !pf_borrow + adapt=0 + !kv_grow + !vram_elastic -> static-AR");
    check(!strata::agx::pipeline_config_is_static_ar(false, false, 0, false, false, false),
          "H7b: !no_prefill_borrow -> NOT static-AR");
    check(!strata::agx::pipeline_config_is_static_ar(true, true, 0, false, false, false),
          "H7b: pf_borrow=true -> NOT static-AR");
    check(!strata::agx::pipeline_config_is_static_ar(true, false, 16, false, false, false),
          "H7b: adapt_every>0 -> NOT static-AR");
    check(!strata::agx::pipeline_config_is_static_ar(true, false, 0, true, false, false),
          "H7b: adapt_async=true -> NOT static-AR");
    check(!strata::agx::pipeline_config_is_static_ar(true, false, 0, false, true, false),
          "H7b: kv_grow=true -> NOT static-AR");
    check(!strata::agx::pipeline_config_is_static_ar(true, false, 0, false, false, true),
          "H7b: vram_elastic=true -> NOT static-AR");

    // Skip evaluation + env override:
    check(strata::agx::pipeline_should_skip_nr_capture_eval(true, false, true, nullptr),
          "H7b: skips redundant exec_nr_ when all_resident && !ar_off && static_ar && env unset");
    check(strata::agx::pipeline_should_skip_nr_capture_eval(true, false, true, "0"),
          "H7b: skips redundant exec_nr_ when STRATA_PIPELINE_CAPTURE_NR=0");
    check(!strata::agx::pipeline_should_skip_nr_capture_eval(true, false, true, "1"),
          "H7b: STRATA_PIPELINE_CAPTURE_NR=1 forces exec_nr_ capture");
    check(!strata::agx::pipeline_should_skip_nr_capture_eval(false, false, true, nullptr),
          "H7b: !all_resident fails closed (captures)");
    check(!strata::agx::pipeline_should_skip_nr_capture_eval(true, true, true, nullptr),
          "H7b: ar_off=true fails closed (captures)");
    check(!strata::agx::pipeline_should_skip_nr_capture_eval(true, false, false, nullptr),
          "H7b: !static_ar fails closed (captures)");

    // Live process atomic toggle:
    set_env_var("STRATA_PIPELINE_CAPTURE_NR", nullptr);
    strata::agx::pipeline_set_static_ar_agx(false);
    check(!strata::agx::pipeline_should_skip_nr_capture_agx(true, false),
          "H7b: default static_ar=false does not skip exec_nr_");
    strata::agx::pipeline_set_static_ar_agx(true);
    check(strata::agx::pipeline_should_skip_nr_capture_agx(true, false),
          "H7b: static_ar=true skips exec_nr_ on all_resident && !ar_off");
    set_env_var("STRATA_PIPELINE_CAPTURE_NR", "1");
    check(!strata::agx::pipeline_should_skip_nr_capture_agx(true, false),
          "H7b: STRATA_PIPELINE_CAPTURE_NR=1 overrides static_ar=true");
    set_env_var("STRATA_PIPELINE_CAPTURE_NR", nullptr);
    strata::agx::pipeline_set_static_ar_agx(false);
}

}  // namespace

int main() {
    test_hazard1_gdn_sidecar_guard();
    test_hazard2_stop_handoff_drop_window();
    test_hazard3_war_event_ordering();
    test_hazard4_and_5_p2p_policy();
    test_hazard6_a_whole_trunc_gate();
    test_hazard7_vram_hygiene();
    std::printf("agx_pipeline_windows_cuda_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
