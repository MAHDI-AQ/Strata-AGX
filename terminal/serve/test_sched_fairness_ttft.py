"""serve/test_sched_fairness_ttft.py - Mixed-priority scheduler fairness & interactive TTFT unit tests.

    python -m unittest serve.test_sched_fairness_ttft -v
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.test_admit_order import AdmitOrderTest  # noqa: E402
from serve.test_batch_admit import _TimedLines, _make_engine, _run, _ticket  # noqa: E402


class TestMixedPriorityShortFirst(AdmitOrderTest):
    def test_admit_next_prefers_smaller_delta_within_short_first_budget(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0):
            order = self.queue(("heavy1", 1024), ("heavy2", 1024), ("short1", 128), ("heavy3", 1024))
        self.assertEqual(order[0], "short1")
        self.assertEqual(order[1:], ["heavy1", "heavy2", "heavy3"])

    def test_admit_next_ages_out_heavy_past_max_wait(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "ADMIT_MAX_WAIT_S", 0.2):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("heavy_old", 1024, new=True)
            self.until(lambda: self.e.waiting == 1)
            time.sleep(0.35)
            self.take("short_new", 128, new=True)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=10.0)
        self.assertEqual(self.order, ["heavy_old", "short_new"])


class TestCohortHeavyIsolation(unittest.TestCase):
    def setUp(self):
        self.eng = _make_engine(batch=8)
        self.slots = iter(range(8))
        self.eng.pick_slot = lambda prompt, session_id=None, allow_lease_steal=True, allow_nvme_promote=True: next(
            self.slots, None
        )
        self.eng._estimate_uncached_len = lambda prompt, session_id=None: (
            128 if len(prompt) <= 8192 else 1024
        )

    def _make_warm_ticket(self, slot_idx: int, ctx_len: int, delta_len: int, arrival_ts: float):
        prefix = [100 + slot_idx] + [1] * (ctx_len - delta_len - 1)
        prompt = prefix + [2] * delta_len
        self.eng.slot_held[slot_idx] = list(prefix)
        t = _ticket(self.eng, prompt)
        t.plen = delta_len
        t.entry = [delta_len, arrival_ts, True, prompt, t.cancel, None]
        return t

    def test_cohort_prioritizes_short_over_heavy_and_isolates_heavy_turns(self):
        self.eng._admit_tickets.clear()
        now = time.monotonic()
        heavy1 = self._make_warm_ticket(0, 196608, 1024, now - 0.010)
        heavy2 = self._make_warm_ticket(1, 262144, 1024, now - 0.008)
        short1 = self._make_warm_ticket(2, 4096, 128, now - 0.004)
        short2 = self._make_warm_ticket(3, 4096, 128, now - 0.002)
        slot_map = {196608: 0, 262144: 1}
        short_iter = iter([2, 3])
        self.eng.pick_slot = lambda prompt, session_id=None, allow_lease_steal=True, allow_nvme_promote=True: (
            slot_map[len(prompt)] if len(prompt) in slot_map else next(short_iter, None)
        )

        lines = _TimedLines([
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 2 1",
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 3 1",
        ])
        with mock.patch.object(server, "BATCH_ADMIT", True), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 1):
            self.eng.ctl.acquire()
            try:
                lead = _run(self.eng._admit_cohort(short1, self.eng.gen, lines))
            finally:
                self.eng._release_control()

        self.assertTrue(lead)
        raw = self.eng.proc.stdin.raw
        self.assertTrue(raw.startswith(b"BADMIT 2 2 3\n"), raw[:80])
        self.assertEqual(short1.outcome, "cohort")
        self.assertEqual(short2.outcome, "cohort")
        self.assertIsNone(heavy1.outcome)
        self.assertIsNone(heavy2.outcome)
        self.assertIn(heavy1, self.eng._admit_tickets)
        self.assertIn(heavy2, self.eng._admit_tickets)

    def test_cohort_packs_heavy_turns_up_to_delta_budget_when_no_short_waiting(self):
        self.eng._admit_tickets.clear()
        now = time.monotonic()
        heavies = [
            self._make_warm_ticket(i, 196608 + i * 32768, 1024, now + i * 0.001)
            for i in range(4)
        ]
        lines = _TimedLines([
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 0 1",
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 1 1",
        ])
        with mock.patch.object(server, "BATCH_ADMIT", True), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 1):
            self.eng.ctl.acquire()
            try:
                lead = _run(self.eng._admit_cohort(heavies[0], self.eng.gen, lines))
            finally:
                self.eng._release_control()

        self.assertTrue(lead)
        self.assertTrue(self.eng.proc.stdin.raw.startswith(b"BADMIT 2 0 1\n"), self.eng.proc.stdin.raw[:80])
        self.assertEqual(heavies[0].outcome, "cohort")
        self.assertEqual(heavies[1].outcome, "cohort")
        self.assertIsNone(heavies[2].outcome)
        self.assertIsNone(heavies[3].outcome)
        self.assertIn(heavies[2], self.eng._admit_tickets)
        self.assertIn(heavies[3], self.eng._admit_tickets)

    def test_ticket_can_lead_yields_to_serial_short_request(self):
        self.eng._admit_tickets.clear()
        self.eng.wait_lens.clear()
        now = time.monotonic()
        heavy = self._make_warm_ticket(0, 196608, 1024, now - 0.010)
        short_cancel = threading.Event()
        short_entry = [128, now, True, [1] * 4096, short_cancel, None]
        self.eng.wait_lens.append(heavy.entry)
        self.eng.wait_lens.append(short_entry)
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertFalse(self.eng._ticket_can_lead(heavy))
            short_cancel._strata_admit_ticket = _ticket(self.eng, [1] * 4096)
            self.assertTrue(self.eng._ticket_can_lead(heavy))

    def test_cohort_still_batches_four_short_turns_together(self):
        self.eng._admit_tickets.clear()
        now = time.monotonic()
        shorts = [self._make_warm_ticket(i, 4096, 128, now + i * 0.001) for i in range(4)]
        lines = _TimedLines([
            line
            for i in range(4)
            for line in (
                f"DONE 0 {i} 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0",
                f"BADM {i} 1",
            )
        ])
        with mock.patch.object(server, "BATCH_ADMIT", True), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 1):
            self.eng.ctl.acquire()
            try:
                lead = _run(self.eng._admit_cohort(shorts[0], self.eng.gen, lines))
            finally:
                self.eng._release_control()

        self.assertTrue(lead)
        self.assertTrue(self.eng.proc.stdin.raw.startswith(b"BADMIT 4 0 1 2 3\n"))
        for s in shorts:
            self.assertEqual(s.outcome, "cohort")

    def test_opt_in_heavy_max_delta_packs_four_heavy_turns_while_isolating_shorts(self):
        self.eng._admit_tickets.clear()
        now = time.monotonic()
        heavies = [
            self._make_warm_ticket(i, 196608 + i * 32768, 1024, now + i * 0.001)
            for i in range(5)
        ]
        lines = _TimedLines([
            line
            for i in range(4)
            for line in (
                f"DONE 0 {i} 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0",
                f"BADM {i} 1",
            )
        ])
        with mock.patch.object(server, "BATCH_ADMIT", True), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
             mock.patch.object(server, "BADMIT_HEAVY_MAX_DELTA", 4096), \
             mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 1):
            self.eng.ctl.acquire()
            try:
                lead = _run(self.eng._admit_cohort(heavies[0], self.eng.gen, lines))
            finally:
                self.eng._release_control()

        self.assertTrue(lead)
        self.assertTrue(self.eng.proc.stdin.raw.startswith(b"BADMIT 4 0 1 2 3\n"), self.eng.proc.stdin.raw[:80])
        for i in range(4):
            self.assertEqual(heavies[i].outcome, "cohort")
        self.assertIsNone(heavies[4].outcome)
        self.assertIn(heavies[4], self.eng._admit_tickets)

    def test_opt_in_heavy_prep_window_coalesces_staggered_heavies(self):
        self.eng._admit_tickets.clear()
        now = time.monotonic()
        h0 = self._make_warm_ticket(0, 196608, 1024, now)
        self.eng._pre_admit = 1

        def arrive_second_heavy():
            time.sleep(0.020)
            with self.eng.slot_cv:
                h1 = self._make_warm_ticket(1, 262144, 1024, time.monotonic())
                self.eng._pre_admit = 0
                self.eng.slot_cv.notify_all()
                arrived.append(h1)

        arrived = []
        lines = _TimedLines([
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 0 1",
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 1 1",
        ])
        th = threading.Thread(target=arrive_second_heavy, daemon=True)
        with mock.patch.object(server, "BATCH_ADMIT", True), \
             mock.patch.object(server, "BATCH_ADMIT_WAKE", True), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
             mock.patch.object(server, "BADMIT_HEAVY_MAX_DELTA", 4096), \
             mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 5), \
             mock.patch.object(server, "BATCH_ADMIT_PREP_WINDOW_MS", 0), \
             mock.patch.object(server, "BADMIT_HEAVY_PREP_WINDOW_MS", 120):
            th.start()
            self.eng.ctl.acquire()
            try:
                lead = _run(self.eng._admit_cohort(h0, self.eng.gen, lines))
            finally:
                self.eng._release_control()
            th.join(timeout=2.0)

        self.assertTrue(lead)
        self.assertEqual(len(arrived), 1)
        self.assertTrue(self.eng.proc.stdin.raw.startswith(b"BADMIT 2 0 1\n"), self.eng.proc.stdin.raw[:80])
        self.assertEqual(h0.outcome, "cohort")
        self.assertEqual(arrived[0].outcome, "cohort")

    def test_opt_in_heavy_prep_window_snaps_back_immediately_on_short_arrival(self):
        self.eng._admit_tickets.clear()
        now = time.monotonic()
        h0 = self._make_warm_ticket(0, 196608, 1024, now)
        self.eng._pre_admit = 1
        arrived_shorts = []

        def arrive_shorts():
            time.sleep(0.015)
            with self.eng.slot_cv:
                s0 = self._make_warm_ticket(2, 4096, 128, time.monotonic())
                s1 = self._make_warm_ticket(3, 4096, 128, time.monotonic())
                arrived_shorts.extend([s0, s1])
                self.eng.slot_cv.notify_all()

        slot_map = {196608: 0}
        short_iter = iter([2, 3])
        self.eng.pick_slot = lambda prompt, session_id=None, allow_lease_steal=True, allow_nvme_promote=True: (
            slot_map[len(prompt)] if len(prompt) in slot_map else next(short_iter, None)
        )
        lines = _TimedLines([
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 2 1",
            "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 3 1",
        ])
        th = threading.Thread(target=arrive_shorts, daemon=True)
        t0 = time.monotonic()
        with mock.patch.object(server, "BATCH_ADMIT", True), \
             mock.patch.object(server, "BATCH_ADMIT_WAKE", True), \
             mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
             mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
             mock.patch.object(server, "BADMIT_HEAVY_MAX_DELTA", 4096), \
             mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 5), \
             mock.patch.object(server, "BATCH_ADMIT_PREP_WINDOW_MS", 0), \
             mock.patch.object(server, "BADMIT_HEAVY_PREP_WINDOW_MS", 500):
            th.start()
            self.eng.ctl.acquire()
            try:
                _run(self.eng._admit_cohort(h0, self.eng.gen, lines))
            finally:
                self.eng._release_control()
            th.join(timeout=2.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # Must snap back well before the 500ms heavy prep window and admit the shorts first.
        self.assertLess(elapsed_ms, 200.0)
        self.assertTrue(self.eng.proc.stdin.raw.startswith(b"BADMIT 2 2 3\n"), self.eng.proc.stdin.raw[:80])
        self.assertEqual(arrived_shorts[0].outcome, "cohort")
        self.assertEqual(arrived_shorts[1].outcome, "cohort")
        self.assertIsNone(h0.outcome)
        self.assertIn(h0, self.eng._admit_tickets)

    def test_think_stripped_turn2_matches_last_turn_idx_checkpoint_in_badmit(self):
        import array
        import zlib

        for fast_meta in (True, False):
            self.eng = _make_engine(batch=8)
            slots = iter(range(8))
            self.eng.pick_slot = lambda prompt, session_id=None, allow_lease_steal=True, allow_nvme_promote=True, _s=slots: next(
                _s, None
            )
            self.eng._estimate_uncached_len = lambda prompt, session_id=None: 128
            self.eng._admit_tickets.clear()
            turn_id = self.eng.TURN_ID
            now = time.monotonic()

            # Simulate two leased slots after Turn 1: slot_held includes `<|im_start|>assistant<think>...gen`,
            # while Turn 2 strips `<think>` and diverges right at `turn_k = last_turn_idx`.
            expected_pfx: list[int] = []
            expected_crc: list[int] = []
            tickets = []
            for idx, base_len in enumerate((4096, 4096)):
                shared = [100 + idx] + [7] * (base_len - 1)
                held = shared + [turn_id, 501, 502, 503, 900, 901, 902]  # assistant header + <think> + gen
                prompt2 = shared + [turn_id, 501, 600, 601] + [8] * 124  # <think>-stripped Turn 2 (+128 delta)
                self.eng.slot_held[idx] = held
                expected_pfx.append(base_len)
                expected_crc.append(zlib.crc32(array.array("i", shared).tobytes()) & 0xFFFFFFFF)
                t = _ticket(self.eng, prompt2)
                t.plen = len(prompt2) - base_len
                t.entry = [t.plen, now + idx * 0.001, True, prompt2, t.cancel, None]
                tickets.append(t)

            lines = _TimedLines([
                "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 0 1",
                "DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0 0.0 0 0 chunk=0", "BADM 1 1",
            ])
            with mock.patch.object(server, "BATCH_ADMIT", True), \
                 mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), \
                 mock.patch.object(server, "BATCH_ADMIT_MAX_DELTA", 2048), \
                 mock.patch.object(server, "SLOT_HELD_FAST_META", fast_meta), \
                 mock.patch.object(server, "BATCH_ADMIT_WINDOW_MS", 1):
                self.eng.ctl.acquire()
                try:
                    lead = _run(self.eng._admit_cohort(tickets[0], self.eng.gen, lines))
                finally:
                    self.eng._release_control()

            self.assertTrue(lead, f"failed with fast_meta={fast_meta}")
            raw = self.eng.proc.stdin.raw
            self.assertTrue(raw.startswith(b"BADMIT 2 0 1\n"), raw[:120])
            for idx, t in enumerate(tickets):
                self.assertEqual(t.outcome, "cohort")
                self.assertEqual(t.pfx, expected_pfx[idx])
                self.assertEqual(t.held_crc, expected_crc[idx])
                expected_hdr = f"pfx={expected_pfx[idx]} pfx_hash={expected_crc[idx]:08x}".encode("ascii")
                self.assertIn(expected_hdr, raw)


if __name__ == "__main__":
    unittest.main()
