"""serve/test_pp4_balance_hrrn_cold_badmit.py — Unit tests for opt-in Qwen4 mixed/burst scheduling levers:
- STRATA_QWEN4_PP4_GROUP_BALANCE (phase-aware pick_slot across PP4 decode groups)
- STRATA_QWEN4_SCHED_HRRN_LREM (starvation-free HRRN admission scoring on uncached delta L_rem)
- STRATA_QWEN4_BADMIT_CONC_PREFILL (work-conserving cold BADMIT cohorts with COLD_CAP, COLD_MAX_DELTA, 12288 budget)

No live engine process or GPU required.
"""
from __future__ import annotations

import collections
import os
import queue
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import AdmitTicket, SessionLeaseRegistry, StrataEngine  # noqa: E402


def _make_pp4_engine(batch: int = 16, groups: int = 4) -> StrataEngine:
    """Create a 16-slot, 4-group PP4 StrataEngine without spawning a subprocess."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = batch
    e.slot_groups = groups
    e.slot_gs = batch // groups
    e.mtp_piped = True
    e.slot_group = [b // e.slot_gs for b in range(batch)]
    e.slot_order = [g * e.slot_gs + k for k in range(e.slot_gs) for g in range(groups)]
    e.slot_busy = [False] * batch
    e.slot_q = [queue.Queue() for _ in range(batch)]
    e.slot_held = [[] for _ in range(batch)]
    e.slot_used = [float(b) for b in range(batch)]
    e.slot_live = [None] * batch
    e.slot_claims = set()
    e.slot_releasing = set()
    e._orphan_seen = {}
    e.slot_cv = threading.Condition()
    e.session_leases = SessionLeaseRegistry(default_ttl=180.0)
    e.waiting = 0
    e.admitting = 0
    e.wait_lens = []
    e.ctl_epoch = 0
    e.arrivals = collections.deque(maxlen=64)
    e.ctl = threading.Lock()
    e._admit_tickets = []
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    e.env = {}
    e.args = []
    return e


class Pp4GroupBalanceTest(unittest.TestCase):
    def test_short_arrival_fills_zero_decode_group_even_when_prefilling(self):
        e = _make_pp4_engine()
        # Group 0: 1 decoding (ctx=2048); Group 1: 1 decoding (ctx=2048);
        # Group 2: 0 decoding, 1 prefilling (ctx=8192); Group 3: 1 decoding (ctx=2048).
        for slot, state, ptok in [
            (0, "decoding", 2048),
            (4, "decoding", 2048),
            (8, "reading", 8192),
            (12, "decoding", 2048),
        ]:
            e.slot_busy[slot] = True
            e.slot_live[slot] = {"slot": slot, "state": state, "prompt_tokens": ptok, "generated": 0}

        # With flag OFF (default): phase-blind busy_in is 1 for all 4 groups -> picks earliest free slot (group 0, slot 1)
        with mock.patch.dict(os.environ, {"STRATA_QWEN4_PP4_GROUP_BALANCE": "0"}):
            slot_off = e.pick_slot([1] * 512)
            self.assertEqual(e.slot_group[slot_off], 0)

        # With flag ON: short arrival (L_rem=512 <= 2048) MUST pick Group 2 (the only group with decoding_in == 0)
        with mock.patch.dict(os.environ, {"STRATA_QWEN4_PP4_GROUP_BALANCE": "1"}):
            slot_on = e.pick_slot([1] * 512, l_rem=512)
            self.assertEqual(e.slot_group[slot_on], 2)

    def test_short_arrival_balances_ctx_tokens_when_all_groups_decoding(self):
        e = _make_pp4_engine()
        # All 4 groups have 1 decoding slot, but Group 3 has the smallest QSA context weight.
        for g, ctx in [(0, 16384), (1, 8192), (2, 12288), (3, 1024)]:
            s = g * 4
            e.slot_busy[s] = True
            e.slot_live[s] = {"slot": s, "state": "decoding", "prompt_tokens": ctx, "generated": 64}

        with mock.patch.dict(os.environ, {"STRATA_QWEN4_PP4_GROUP_BALANCE": "1"}):
            slot = e.pick_slot([1] * 256, l_rem=256)
            self.assertEqual(e.slot_group[slot], 3)

    def test_cold_heavy_arrival_isolates_into_low_decode_and_low_prefill_group(self):
        e = _make_pp4_engine()
        # Group 0: 2 decoding; Group 1: 1 decoding; Group 2: 0 decoding, 1 prefilling; Group 3: 0 decoding, 0 prefilling.
        for slot, state, ptok in [
            (0, "decoding", 2048),
            (1, "decoding", 2048),
            (4, "decoding", 2048),
            (8, "reading", 8192),
        ]:
            e.slot_busy[slot] = True
            e.slot_live[slot] = {"slot": slot, "state": state, "prompt_tokens": ptok, "generated": 0}

        with mock.patch.dict(os.environ, {"STRATA_QWEN4_PP4_GROUP_BALANCE": "1"}):
            slot = e.pick_slot([1] * 4096, l_rem=4096)
            self.assertEqual(e.slot_group[slot], 3)

            # Now mark Group 3 as prefilling 4096 and Group 2 has prefilling 8192 -> next cold 4K chooses Group 3 (lower ctx_tok)
            e.slot_busy[slot] = True
            e.slot_live[slot] = {"slot": slot, "state": "reading", "prompt_tokens": 4096, "generated": 0}
            slot2 = e.pick_slot([1] * 4096, l_rem=4096)
            self.assertEqual(e.slot_group[slot2], 3)

    def test_tier1_vram_lease_affinity_preserved(self):
        e = _make_pp4_engine()
        # Group 0 has 3 decoding slots, Group 1..3 are empty, but session "sess-a" holds a Tier-1 VRAM lease on slot 3 (Group 0).
        for s in (0, 1, 2):
            e.slot_busy[s] = True
            e.slot_live[s] = {"slot": s, "state": "decoding", "prompt_tokens": 4096, "generated": 0}
        e.session_leases.acquire(session_id="sess-a", slot=3, ttl=180.0, held_count=2048, token_ids=[1] * 2048)

        with mock.patch.dict(os.environ, {"STRATA_QWEN4_PP4_GROUP_BALANCE": "1"}):
            self.assertEqual(e.pick_slot([1] * 2500, session_id="sess-a", l_rem=452), 3)


class SchedHrrnLremTest(unittest.TestCase):
    def test_smooth_ordering_eliminates_2048_fifo_cliff(self):
        e = _make_pp4_engine()
        now = time.monotonic()
        # Burst arrives while an earlier prefill runs (~50 ms wait): 8K arrives first, then 4K, then 2.5K.
        e8 = [8192, now - 0.055, True, [1] * 8192, threading.Event(), None]
        e4 = [4096, now - 0.052, True, [1] * 4096, threading.Event(), None]
        e2 = [2500, now - 0.051, True, [1] * 2500, threading.Event(), None]
        e.wait_lens = [e8, e4, e2]

        # With HRRN OFF and ADMIT_SHORT_FIRST=2048: binary cliff collapses 2500/4096/8192 to FIFO -> e8 wins!
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), mock.patch.dict(
            os.environ, {"STRATA_QWEN4_SCHED_HRRN_LREM": "0"}
        ):
            self.assertIs(e._admit_next(), e8)

        # With HRRN ON: 2500 (S_est=71ms) outranks 4096 (117ms) and 8192 (234ms) smoothly!
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0), mock.patch.dict(
            os.environ, {"STRATA_QWEN4_SCHED_HRRN_LREM": "1"}
        ):
            self.assertIs(e._admit_next(), e2)
            e.wait_lens.remove(e2)
            self.assertIs(e._admit_next(), e4)

    def test_tier_hit_bonus_prefers_warm_over_identical_cold(self):
        e = _make_pp4_engine()
        now = time.monotonic()
        # Both have L_rem = 1024, identical arrival; warm has prompt len 8192 (cached prefix hit!).
        e_cold = [1024, now - 0.010, True, [1] * 1024, threading.Event(), None]
        e_warm = [1024, now - 0.010, True, [1] * 8192, threading.Event(), None]
        e.wait_lens = [e_cold, e_warm]

        with mock.patch.dict(os.environ, {"STRATA_QWEN4_SCHED_HRRN_LREM": "1"}):
            self.assertIs(e._admit_next(), e_warm)

    def test_32k_prompt_starvation_free_well_under_12s(self):
        e = _make_pp4_engine()
        now = time.monotonic()
        # 32K prompt waited 3.0s; fresh 2K arrival waited 100ms.
        # Priority(32K) = (3000 + 936.2) / 936.2 = 4.20 > Priority(2K) = (100 + 58.5) / 58.5 = 2.71.
        e32 = [32768, now - 3.0, True, [1] * 32768, threading.Event(), None]
        e2 = [2048, now - 0.1, True, [1] * 2048, threading.Event(), None]
        e.wait_lens = [e2, e32]

        with mock.patch.dict(os.environ, {"STRATA_QWEN4_SCHED_HRRN_LREM": "1"}):
            self.assertIs(e._admit_next(), e32)

    def test_session_lease_requires_overlap_or_held_tokens_for_tier_hit(self):
        e = _make_pp4_engine()
        # Lease with held_count=0 and no token_ids must NOT earn tier_hit boost on full-length cold prompt.
        e.session_leases.acquire(session_id="sess-empty", slot=0, ttl=180.0, held_count=0, token_ids=[])
        c_empty = threading.Event()
        c_empty._strata_session_id = "sess-empty"
        l_rem, hit = e._hrrn_lrem_and_hit(1024, [1] * 1024, c_empty)
        self.assertEqual(l_rem, 1024)
        self.assertFalse(hit)

        # Lease with disjoint token_ids must NOT earn tier_hit boost.
        e.session_leases.acquire(session_id="sess-disjoint", slot=1, ttl=180.0, held_count=512, token_ids=[9] * 512)
        c_dis = threading.Event()
        c_dis._strata_session_id = "sess-disjoint"
        l_rem2, hit2 = e._hrrn_lrem_and_hit(1024, [1] * 1024, c_dis)
        self.assertEqual(l_rem2, 1024)
        self.assertFalse(hit2)

        # Lease with matching prefix token_ids DOES earn tier_hit and narrows l_rem.
        e.session_leases.acquire(session_id="sess-hit", slot=2, ttl=180.0, held_count=512, token_ids=[1] * 512)
        c_hit = threading.Event()
        c_hit._strata_session_id = "sess-hit"
        l_rem3, hit3 = e._hrrn_lrem_and_hit(1024, [1] * 1024, c_hit)
        self.assertEqual(l_rem3, 512)
        self.assertTrue(hit3)


class BadmitConcPrefillCohortTest(unittest.TestCase):
    def _run_cohort(self, prompts: list[list[int]], env_overrides: dict[str, str], short_first: int = 0):
        e = _make_pp4_engine(batch=16, groups=4)
        sent_batches: list[list[tuple[int, int]]] = []

        def fake_send(records):
            sent_batches.append([(slot, len(ids)) for slot, _head, ids in records])

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                e._set_admit_outcome(t, "cohort")
            if False:
                yield None

        e._send_batch_admit = fake_send
        e._drain_admit_outcomes = fake_drain

        now = time.monotonic()
        tickets = []
        for idx, pr in enumerate(prompts):
            cancel = threading.Event()
            entry = [len(pr), now + idx * 0.001, True, pr, cancel, None]
            t = AdmitTicket(entry, cancel, list(pr), len(pr), {}, None, 16, 1)
            e._admit_tickets.append(t)
            e.wait_lens.append(entry)
            tickets.append(t)

        t0 = time.monotonic()
        with mock.patch.object(server, "BATCH_ADMIT", True), mock.patch.object(
            server, "BATCH_ADMIT_WINDOW_MS", 50
        ), mock.patch.object(server, "BATCH_ADMIT_MAX", 8), mock.patch.object(
            server, "BATCH_ADMIT_MAX_DELTA", 2048
        ), mock.patch.object(
            server, "ADMIT_SHORT_FIRST", short_first
        ), mock.patch.dict(os.environ, env_overrides):
            gen = e._admit_cohort(tickets[0], 1, collections.deque())
            try:
                while True:
                    next(gen)
            except StopIteration:
                pass
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return sent_batches, tickets, elapsed_ms

    def test_default_off_rejects_4k_cold_prompts(self):
        sent, _tickets, _ms = self._run_cohort(
            [[1] * 4096, [2] * 4096],
            {"STRATA_QWEN4_BADMIT_CONC_PREFILL": "0"},
        )
        self.assertEqual(sent, [])

    def test_cold_conc_batches_pair_of_4k_with_zero_hold(self):
        sent, _tickets, elapsed_ms = self._run_cohort(
            [[1] * 4096, [2] * 4096, [3] * 4096],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "2",
                "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "8192",
            },
        )
        self.assertEqual(len(sent), 1)
        # COLD_CAP=2 admits 2 x 4K = 8192 <= 12288 and defers the 3rd!
        self.assertEqual([n for _s, n in sent[0]], [4096, 4096])
        # 0 ms hold window (BATCH_ADMIT_WINDOW_MS=50 must NOT be waited!)
        self.assertLess(elapsed_ms, 30.0)

    def test_cold_conc_enforces_12288_budget_vram_guard(self):
        # Explicit COLD_COHORT_BUDGET=12288: two 8K prompts sum to 16384 > 12288 -> falls back to serial BGENB.
        sent_two_8k, _tickets, _ms = self._run_cohort(
            [[1] * 8192, [2] * 8192],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "2",
                "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "12288",
            },
        )
        self.assertEqual(sent_two_8k, [])

        # Two 6K prompts sum to 12288 <= 12288 -> allowed!
        sent_two_6k, _tickets, _ms = self._run_cohort(
            [[1] * 6144, [2] * 6144],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "2",
                "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "12288",
            },
        )
        self.assertEqual(len(sent_two_6k), 1)
        self.assertEqual(sum(n for _s, n in sent_two_6k[0]), 12288)

    def test_cold_conc_rejects_over_cold_max_delta(self):
        sent, _tickets, _ms = self._run_cohort(
            [[1] * 10000, [2] * 10000],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "2",
                "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "8192",
            },
        )
        self.assertEqual(sent, [])

    def test_short_led_cohort_not_dragged_by_cold_ticket(self):
        sent, _tickets, _ms = self._run_cohort(
            [[1] * 1024, [2] * 1024, [3] * 4096],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
            },
        )
        self.assertEqual(len(sent), 1)
        self.assertEqual([n for _s, n in sent[0]], [1024, 1024])


class ColdCoalescerAndBudgetTest(unittest.TestCase):
    def _make_admit_harness(self, batch: int = 16, groups: int = 4):
        e = _make_pp4_engine(batch=batch, groups=groups)
        sent_batches: list[list[tuple[int, int]]] = []

        def fake_send(records):
            sent_batches.append([(slot, len(ids)) for slot, _head, ids in records])

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                e._set_admit_outcome(t, "cohort")
            if False:
                yield None

        e._send_batch_admit = fake_send
        e._drain_admit_outcomes = fake_drain
        return e, sent_batches

    def _enqueue(self, e: StrataEngine, prompts: list[list[int]], base_ts: float | None = None):
        now = time.monotonic() if base_ts is None else base_ts
        tickets = []
        with e.slot_cv:
            for idx, pr in enumerate(prompts):
                cancel = threading.Event()
                entry = [len(pr), now + idx * 0.0001, True, pr, cancel, None]
                t = AdmitTicket(entry, cancel, list(pr), len(pr), {}, None, 16, 1)
                e._admit_tickets.append(t)
                e.wait_lens.append(entry)
                tickets.append(t)
            e.slot_cv.notify_all()
        return tickets

    def _drive_cohort(
        self,
        e: StrataEngine,
        lead: AdmitTicket,
        env_overrides: dict[str, str],
        *,
        short_first: int = 2048,
        batch_admit_max: int = 8,
    ) -> float:
        t0 = time.monotonic()
        with mock.patch.object(server, "BATCH_ADMIT", True), mock.patch.object(
            server, "BATCH_ADMIT_WINDOW_MS", 50
        ), mock.patch.object(server, "BATCH_ADMIT_MAX", batch_admit_max), mock.patch.object(
            server, "BATCH_ADMIT_MAX_DELTA", 2048
        ), mock.patch.object(
            server, "ADMIT_SHORT_FIRST", short_first
        ), mock.patch.dict(os.environ, env_overrides):
            gen = e._admit_cohort(lead, 1, collections.deque())
            try:
                while True:
                    next(gen)
            except StopIteration:
                pass
        return (time.monotonic() - t0) * 1000.0

    def test_32k_cohort_packs_16x2k_exact_and_above_2048_with_short_first(self):
        # 16 x 2048 exact with ADMIT_SHORT_FIRST=2048 and default BATCH_ADMIT_MAX=8 -> packs all 16 into 1 cohort!
        e1, sent1 = self._make_admit_harness(batch=16, groups=4)
        tickets1 = self._enqueue(e1, [[i + 1] * 2048 for i in range(16)])
        ms1 = self._drive_cohort(
            e1,
            tickets1[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
            },
            short_first=2048,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent1), 1)
        self.assertEqual(len(sent1[0]), 16)
        self.assertEqual(sum(n for _s, n in sent1[0]), 32768)
        self.assertLess(ms1, 25.0)  # immediate early-exit at COLD_CAP / COLD_COHORT_BUDGET

        # 16 x 2060 (> 2048 template prompts) with COLD_COHORT_BUDGET=36864 -> packs all 16 into 1 cohort!
        e2, sent2 = self._make_admit_harness(batch=16, groups=4)
        tickets2 = self._enqueue(e2, [[i + 1] * 2060 for i in range(16)])
        ms2 = self._drive_cohort(
            e2,
            tickets2[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "36864",
            },
            short_first=2048,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent2), 1)
        self.assertEqual(len(sent2[0]), 16)
        self.assertEqual(sum(n for _s, n in sent2[0]), 16 * 2060)
        self.assertLess(ms2, 25.0)

    def test_active_decode_caps_cold_cohort_budget_and_uses_zero_hold(self):
        # 2 active decode slots -> mixed-traffic guard caps 16 x 2048 to MIXED_COLD_BUDGET=4096 (2 slots) with 0 ms hold.
        e, sent = self._make_admit_harness(batch=16, groups=4)
        for s in (0, 4):
            e.slot_busy[s] = True
            e.slot_live[s] = {"slot": s, "state": "decoding", "prompt_tokens": 2048, "generated": 16}
        tickets = self._enqueue(e, [[i + 1] * 2048 for i in range(8)])
        ms = self._drive_cohort(
            e,
            tickets[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "4096",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "8",
            },
            short_first=2048,
            batch_admit_max=16,
        )
        self.assertEqual(len(sent), 1)
        self.assertEqual(sum(n for _s, n in sent[0]), 4096)
        self.assertLess(ms, 20.0)

        # Default MIXED_COLD_BUDGET=8192 caps 4 x 4096 to 2 x 4096 = 8192 when decoding is active (even with HRRN/short_first=0).
        e2, sent2 = self._make_admit_harness(batch=16, groups=4)
        e2.slot_busy[0] = True
        e2.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 2048, "generated": 32}
        tickets2 = self._enqueue(e2, [[i + 1] * 4096 for i in range(4)])
        ms2 = self._drive_cohort(
            e2,
            tickets2[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "8",
            },
            short_first=0,
            batch_admit_max=16,
        )
        self.assertEqual(len(sent2), 1)
        self.assertEqual(sum(n for _s, n in sent2[0]), 8192)
        self.assertLess(ms2, 20.0)

    def test_w_init_solo_hold_and_zero_override_and_no_c1_short_or_32k_penalty(self):
        # 1. Solo 2K cold prompt with W_init=8 ms waits ~8 ms then falls back to serial.
        e1, sent1 = self._make_admit_harness()
        t1 = self._enqueue(e1, [[1] * 2048])
        ms1 = self._drive_cohort(
            e1,
            t1[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "8",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS": "15",
            },
        )
        self.assertEqual(sent1, [])
        self.assertGreaterEqual(ms1, 5.5)
        self.assertLess(ms1, 35.0)

        # 2. W_init=0 disables the solo hold completely (0 ms).
        e2, sent2 = self._make_admit_harness()
        t2 = self._enqueue(e2, [[1] * 2048])
        ms2 = self._drive_cohort(
            e2,
            t2[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
        )
        self.assertEqual(sent2, [])
        self.assertLess(ms2, 4.0)

        # 3. Solo c=1 short decode (115 tok) pays 0 ms even when W_init=8.
        e3, sent3 = self._make_admit_harness()
        t3 = self._enqueue(e3, [[1] * 115])
        ms3 = self._drive_cohort(
            e3,
            t3[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "8",
            },
        )
        self.assertEqual(sent3, [])
        self.assertLess(ms3, 4.0)

        # 4. Solo c=1 32K prompt (> COLD_MAX_DELTA=8704) pays 0 ms even when W_init=8.
        e4, sent4 = self._make_admit_harness()
        t4 = self._enqueue(e4, [[1] * 32768])
        ms4 = self._drive_cohort(
            e4,
            t4[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "8",
            },
        )
        self.assertEqual(sent4, [])
        self.assertLess(ms4, 4.0)

    def test_staggered_burst_coalesces_via_stage2_w_gap_and_early_exits_at_cap(self):
        e, sent = self._make_admit_harness(batch=16, groups=4)
        lead = self._enqueue(e, [[1] * 2048])[0]

        def feeder():
            time.sleep(0.002)
            for i in range(1, 16):
                self._enqueue(e, [[i + 1] * 2048])
                time.sleep(0.0004)

        th = threading.Thread(target=feeder, daemon=True)
        th.start()
        ms = self._drive_cohort(
            e,
            lead,
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "8",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS": "3",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS": "15",
            },
            short_first=2048,
            batch_admit_max=8,
        )
        th.join(timeout=2.0)
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(sent[0]), 16)
        self.assertEqual(sum(n for _s, n in sent[0]), 32768)
        self.assertLess(ms, 45.0)

    def test_cold_cohort_budget_enforced_with_admit_short_first_zero(self):
        # Repro 1: ADMIT_SHORT_FIRST=0 + COLD_CAP=16 + COLD_COHORT_BUDGET=12288 on 16x2048
        # must cap the cohort at 6x2048 = 12288 (never 16x2048 = 32768).
        e, sent = self._make_admit_harness(batch=16, groups=4)
        tickets = self._enqueue(e, [[i + 1] * 2048 for i in range(16)])
        self._drive_cohort(
            e,
            tickets[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "12288",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=0,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(sent[0]), 6)
        self.assertEqual(sum(n for _s, n in sent[0]), 12288)
        self.assertEqual(len(e._admit_tickets), 10)

    def test_active_decode_mixed_budget_enforced_with_sub1k_and_short_first_zero(self):
        # Repro 2: active_decode > 0 + MIXED_COLD_BUDGET=8192 + ADMIT_SHORT_FIRST=0 must cap
        # 4x2048 + 4x1000 (both orders) and 10x1000 at <= 8192 (never 12192).
        e1, sent1 = self._make_admit_harness(batch=16, groups=4)
        e1.slot_busy[0] = True
        e1.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 2048, "generated": 16}
        prompts1 = [[i + 1] * 2048 for i in range(4)] + [[100 + i] * 1000 for i in range(4)]
        t1 = self._enqueue(e1, prompts1)
        self._drive_cohort(
            e1,
            t1[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=0,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent1), 1)
        self.assertEqual([n for _s, n in sent1[0]], [2048, 2048, 2048, 2048])
        self.assertLessEqual(sum(n for _s, n in sent1[0]), 8192)
        self.assertEqual(len(e1._admit_tickets), 4)

        # Reversed arrival order: 4x1000 followed by 4x2048 -> 4x1000 + 2x2048 = 8096 <= 8192.
        e2, sent2 = self._make_admit_harness(batch=16, groups=4)
        e2.slot_busy[0] = True
        e2.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 2048, "generated": 16}
        prompts2 = [[100 + i] * 1000 for i in range(4)] + [[i + 1] * 2048 for i in range(4)]
        t2 = self._enqueue(e2, prompts2)
        self._drive_cohort(
            e2,
            t2[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=0,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent2), 1)
        self.assertEqual(sum(n for _s, n in sent2[0]), 8096)
        self.assertLessEqual(sum(n for _s, n in sent2[0]), 8192)

        # All <1024 tickets under active_decode > 0 still obey MIXED_COLD_BUDGET=8192.
        e3, sent3 = self._make_admit_harness(batch=16, groups=4)
        e3.slot_busy[0] = True
        e3.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 2048, "generated": 16}
        t3 = self._enqueue(e3, [[200 + i] * 1000 for i in range(10)])
        self._drive_cohort(
            e3,
            t3[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=0,
            batch_admit_max=16,
        )
        self.assertEqual(len(sent3), 1)
        self.assertEqual(sum(n for _s, n in sent3[0]), 8000)
        self.assertLessEqual(sum(n for _s, n in sent3[0]), 8192)

    def test_warm_prefix_fallback_to_cold_slot_enforces_actual_delta_budget(self):
        # Repro 3: shared warm-prefix tickets with optimistic eff=512 (<1024) that fall back
        # to cold slots (actual delta_t=2048) must enforce cold_cohort_budget on actual delta_t.
        shared = list(range(100, 100 + 1536))
        prompts = [shared + [10000 + i] * 512 for i in range(8)]

        # Case A: slot 0 is busy decoding with shared prefix -> all 8 estimate eff=512 but claim cold delta_t=2048.
        e1, sent1 = self._make_admit_harness(batch=16, groups=4)
        e1.slot_busy[0] = True
        e1.slot_held[0] = list(shared)
        e1.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 1536, "generated": 16}
        t1 = self._enqueue(e1, prompts)
        self._drive_cohort(
            e1,
            t1[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=0,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent1), 1)
        self.assertEqual(len(sent1[0]), 4)
        self.assertEqual(sum(n for _s, n in sent1[0]), 8192)
        self.assertEqual(len(e1._admit_tickets), 4)

        # Case B: slot 0 decoding + idle slot 4 holds shared prefix -> ticket 0 gets warm delta=512,
        # tickets 1..3 get cold delta=2048 (sum=6656); ticket 4 passes _cohort_budget_exceeded
        # (6656 + eff=512 = 7168 <= 8192) and MUST be deferred by _try_claim_ticket on actual delta_t=2048.
        e2, sent2 = self._make_admit_harness(batch=16, groups=4)
        e2.slot_busy[0] = True
        e2.slot_live[0] = {"slot": 0, "state": "decoding", "prompt_tokens": 2048, "generated": 16}
        e2.slot_held[4] = list(shared)
        t2 = self._enqueue(e2, prompts)
        self._drive_cohort(
            e2,
            t2[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
                "STRATA_SLOT_AFFINITY_V2": "1",
            },
            short_first=0,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent2), 1)
        self.assertEqual([n for _s, n in sent2[0]], [512, 2048, 2048, 2048])
        self.assertEqual(sum(n for _s, n in sent2[0]), 6656)
        self.assertEqual(len(e2._admit_tickets), 4)

        # Case C: active_decode=0 with COLD_COHORT_BUDGET=8192, idle slot 0 holds shared prefix ->
        # same _try_claim_ticket actual delta_t guard caps burst-cold cohort at 512 + 3*2048 = 6656 <= 8192.
        e3, sent3 = self._make_admit_harness(batch=16, groups=4)
        e3.slot_held[0] = list(shared)
        t3 = self._enqueue(e3, prompts)
        self._drive_cohort(
            e3,
            t3[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "8192",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
                "STRATA_SLOT_AFFINITY_V2": "1",
            },
            short_first=0,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent3), 1)
        self.assertEqual([n for _s, n in sent3[0]], [512, 2048, 2048, 2048])
        self.assertEqual(sum(n for _s, n in sent3[0]), 6656)
        self.assertEqual(len(e3._admit_tickets), 4)

    def test_short_led_cohort_not_dragged_into_32k_cold_burst(self):
        # Repro 4: under ADMIT_SHORT_FIRST=2048 + COLD_CAP=16 + COLD_COHORT_BUDGET=32768,
        # a short-led (<1024) cohort must stay capped at BATCH_ADMIT_MAX_DELTA (2048)
        # so 1x115 is NEVER dragged into a 30,835-tok cohort with 15x2048.
        e1, sent1 = self._make_admit_harness(batch=16, groups=4)
        t1 = self._enqueue(e1, [[99] * 115] + [[i + 1] * 2048 for i in range(15)])
        self._drive_cohort(
            e1,
            t1[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=2048,
            batch_admit_max=8,
        )
        self.assertEqual(sent1, [])
        self.assertEqual(t1[0].outcome, "serial")
        self.assertEqual(len(e1._admit_tickets), 15)

        # 2x115 + 14x2048 -> packs only [115, 115] and defers all 14x2048.
        e2, sent2 = self._make_admit_harness(batch=16, groups=4)
        t2 = self._enqueue(e2, [[98] * 115, [99] * 115] + [[i + 1] * 2048 for i in range(14)])
        self._drive_cohort(
            e2,
            t2[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=2048,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent2), 1)
        self.assertEqual([n for _s, n in sent2[0]], [115, 115])
        self.assertEqual(len(e2._admit_tickets), 14)

        # 1x115 + 1x1024 + 14x2048 -> short-led stays capped at 2048 even after admitting 1024.
        e3, sent3 = self._make_admit_harness(batch=16, groups=4)
        t3 = self._enqueue(e3, [[99] * 115, [97] * 1024] + [[i + 1] * 2048 for i in range(14)])
        self._drive_cohort(
            e3,
            t3[0],
            {
                "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
            },
            short_first=2048,
            batch_admit_max=8,
        )
        self.assertEqual(len(sent3), 1)
        self.assertEqual([n for _s, n in sent3[0]], [115, 1024])
        self.assertEqual(len(e3._admit_tickets), 14)

    def test_default_cold_max_delta_8704_admits_8k_plus_chat_template(self):
        # Default STRATA_QWEN4_BADMIT_COLD_MAX_DELTA=8704 admits 8192 + 23 chat-template = 8215 tokens.
        saved = os.environ.pop("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", None)
        try:
            self.assertEqual(server._qwen4_badmit_cold_max_delta(), 8704)
            e, sent = self._make_admit_harness(batch=16, groups=4)
            tickets = self._enqueue(e, [[1] * 8215, [2] * 8215])
            self._drive_cohort(
                e,
                tickets[0],
                {
                    "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                    "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                    "STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET": "32768",
                    "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
                },
            )
            self.assertEqual(len(sent), 1)
            self.assertEqual([n for _s, n in sent[0]], [8215, 8215])
        finally:
            if saved is not None:
                os.environ["STRATA_QWEN4_BADMIT_COLD_MAX_DELTA"] = saved

    def test_default_cold_cohort_budget_34816_packs_chat_templated_full_cohorts(self):
        # Default STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET=34816 = 16*(2048+128) = 8*(4096+256) = 4*(8192+512)
        # packs 16x2071, 8x4119, and 4x8215 into full clean cohorts without stranding Ticket #16!
        saved_budget = os.environ.pop("STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET", None)
        saved_delta = os.environ.pop("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", None)
        try:
            self.assertEqual(server._qwen4_badmit_cold_cohort_budget(), 34816)

            # 1. 16 x 2071 (33,136 <= 34,816) -> 1 cohort of 16, 0 stranded!
            e16, sent16 = self._make_admit_harness(batch=16, groups=4)
            t16 = self._enqueue(e16, [[i + 1] * 2071 for i in range(16)])
            self._drive_cohort(
                e16,
                t16[0],
                {
                    "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                    "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                    "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
                },
                short_first=2048,
                batch_admit_max=8,
            )
            self.assertEqual(len(sent16), 1)
            self.assertEqual(len(sent16[0]), 16)
            self.assertEqual(sum(n for _s, n in sent16[0]), 16 * 2071)
            self.assertEqual(len(e16._admit_tickets), 0)

            # 2. 8 x 4119 (32,952 <= 34,816) -> 1 cohort of 8; 16 x 4119 splits cleanly 8 + 8 (never 9 + 7).
            e8, sent8 = self._make_admit_harness(batch=16, groups=4)
            t8 = self._enqueue(e8, [[i + 1] * 4119 for i in range(16)])
            self._drive_cohort(
                e8,
                t8[0],
                {
                    "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                    "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                    "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
                },
                short_first=2048,
                batch_admit_max=8,
            )
            self.assertEqual(len(sent8), 1)
            self.assertEqual(len(sent8[0]), 8)
            self.assertEqual(sum(n for _s, n in sent8[0]), 8 * 4119)
            self.assertEqual(len(e8._admit_tickets), 8)

            # 3. 4 x 8215 (32,860 <= 34,816) -> 1 cohort of 4; 8 x 8215 splits cleanly 4 + 4.
            e4, sent4 = self._make_admit_harness(batch=16, groups=4)
            t4 = self._enqueue(e4, [[i + 1] * 8215 for i in range(8)])
            self._drive_cohort(
                e4,
                t4[0],
                {
                    "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
                    "STRATA_QWEN4_BADMIT_COLD_CAP": "16",
                    "STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS": "0",
                },
                short_first=2048,
                batch_admit_max=8,
            )
            self.assertEqual(len(sent4), 1)
            self.assertEqual(len(sent4[0]), 4)
            self.assertEqual(sum(n for _s, n in sent4[0]), 4 * 8215)
            self.assertEqual(len(e4._admit_tickets), 4)

            # 4. Python COLD_MAX_DELTA upper clamp matches C++ [256, 131072].
            with mock.patch.dict(os.environ, {"STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "200000"}):
                self.assertEqual(server._qwen4_badmit_cold_max_delta(), 131072)

            # 5. Default OFF (STRATA_QWEN4_BADMIT_CONC_PREFILL=0) remains byte-identical: rejects 2071 cold prompts.
            e_off, sent_off = self._make_admit_harness(batch=16, groups=4)
            t_off = self._enqueue(e_off, [[i + 1] * 2071 for i in range(4)])
            self._drive_cohort(
                e_off,
                t_off[0],
                {"STRATA_QWEN4_BADMIT_CONC_PREFILL": "0"},
                short_first=2048,
                batch_admit_max=8,
            )
            self.assertEqual(sent_off, [])
        finally:
            if saved_budget is not None:
                os.environ["STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET"] = saved_budget
            if saved_delta is not None:
                os.environ["STRATA_QWEN4_BADMIT_COLD_MAX_DELTA"] = saved_delta


if __name__ == "__main__":
    unittest.main()
