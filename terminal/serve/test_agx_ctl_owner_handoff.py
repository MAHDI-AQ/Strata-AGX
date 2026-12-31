"""Stress & correctness tests for direct `_ctl_owner` transfer + single `my_ev.set()` in badmit.py.

Verifies:
  1) 36-thread FIFO (`STRATA_ADMIT_FIFO=1`) and `fair_o1` (`STRATA_SCHED_FAIR_MAX_COLD=1`) direct
     `_ctl_owner` transfer eliminates 36-thread `slot_cv.notify_all()` GIL storms.
  2) Guaranteed `finally` release/re-transfer on cancel, `QueueWaitExpired`, `EngineDied`, and
     generator `.close()` (`GeneratorExit`) with 0 deadlocks and 0 leaked locks.
  3) `notify_all()` + all-event wake on `not self.alive()` so all queued waiters raise `EngineDied`.
"""
from __future__ import annotations

import collections
import os
import random
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
TERMINAL_DIR = SERVE_DIR.parent
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import server as srv  # noqa: E402
from serve.server import EngineDied, QueueWaitExpired  # noqa: E402


class CountingCondition(threading.Condition):
    def __init__(self):
        super().__init__()
        self.notify_all_calls = 0

    def notify_all(self):
        self.notify_all_calls += 1
        return super().notify_all()


def _make_engine(*, alive_flag: list[bool] | None = None) -> srv.StrataEngine:
    eng = srv.StrataEngine.__new__(srv.StrataEngine)
    eng.slot_cv = CountingCondition()
    eng.waiting = 0
    eng.wait_lens = []
    eng.arrivals = collections.deque(maxlen=64)
    eng.ctl_epoch = 0
    eng.ctl = threading.Lock()
    eng._ctl_owner = None
    eng._ctl_fifo_q = collections.deque()
    eng._ctl_held = False
    eng._admit_tickets = []
    eng.slot_busy = [False] * 36
    eng.slot_held = [[] for _ in range(36)]
    eng.slot_live = [None] * 36
    eng.slot_claims = set()
    eng.starting = False
    eng.ended = False
    eng.closing = False
    if alive_flag is None:
        alive_flag = [True]
    eng._alive_flag = alive_flag
    eng.alive = lambda: alive_flag[0]
    return eng


def _consume_gen(gen):
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


class TestCtlOwnerDirectHandoff(unittest.TestCase):
    def tearDown(self):
        srv._refresh_env_settings()

    def _run_36_thread_storm_check(self, env_vars: dict[str, str], check_order: bool):
        eng = _make_engine()
        with mock.patch.dict(os.environ, env_vars, clear=False):
            srv._refresh_env_settings()
            order: list[int] = []
            errors: list[tuple[int, BaseException]] = []
            holder_ready = threading.Event()
            release_holder = threading.Event()

            def holder():
                try:
                    c = threading.Event()
                    ok = _consume_gen(eng._take_control(c, 128, new=True))
                    self.assertTrue(ok)
                    holder_ready.set()
                    release_holder.wait(timeout=5.0)
                    order.append(0)
                    eng._release_control()
                except BaseException as exc:  # noqa: BLE001
                    errors.append((0, exc))

            t0 = threading.Thread(target=holder)
            t0.start()
            self.assertTrue(holder_ready.wait(timeout=2.0))

            threads = [t0]
            for idx in range(1, 36):
                def worker(i: int = idx):
                    try:
                        c = threading.Event()
                        ok = _consume_gen(eng._take_control(c, 128 + i, new=True))
                        self.assertTrue(ok)
                        order.append(i)
                        eng._release_control()
                    except BaseException as exc:  # noqa: BLE001
                        errors.append((i, exc))

                t = threading.Thread(target=worker)
                t.start()
                dl = time.monotonic() + 3.0
                while time.monotonic() < dl:
                    with eng.slot_cv:
                        if eng.waiting >= idx:
                            break
                    time.sleep(0.001)
                threads.append(t)

            with eng.slot_cv:
                self.assertEqual(eng.waiting, 35)
                notify_before = eng.slot_cv.notify_all_calls

            release_holder.set()
            for t in threads:
                t.join(timeout=8.0)
                self.assertFalse(t.is_alive(), "worker thread deadlocked")

            self.assertEqual(errors, [])
            self.assertEqual(len(order), 36)
            if check_order:
                self.assertEqual(order, list(range(36)))
            self.assertIsNone(eng._ctl_owner)
            self.assertFalse(eng.ctl.locked())
            self.assertGreaterEqual(eng.__dict__.get("_ctl_direct_handoffs", 0), 35)
            # Zero 36-thread slot_cv.notify_all() GIL storms during the 35 handoffs!
            self.assertEqual(
                eng.slot_cv.notify_all_calls - notify_before,
                0,
                f"expected 0 slot_cv.notify_all() calls during 35 handoffs, got {eng.slot_cv.notify_all_calls - notify_before}",
            )

    def test_36_thread_fifo_direct_handoff_zero_notify_all(self):
        self._run_36_thread_storm_check(
            {"STRATA_ADMIT_FIFO": "1", "STRATA_ADMIT_SHORT_FIRST": "0", "STRATA_SCHED_FAIR_MAX_COLD": "0"},
            check_order=True,
        )

    def test_36_thread_fair_o1_direct_handoff_zero_notify_all(self):
        self._run_36_thread_storm_check(
            {"STRATA_ADMIT_FIFO": "0", "STRATA_ADMIT_SHORT_FIRST": "0", "STRATA_SCHED_FAIR_MAX_COLD": "1"},
            check_order=False,
        )

    def _run_cancel_retransfer_check(self, env_vars: dict[str, str]):
        eng = _make_engine()
        with mock.patch.dict(os.environ, env_vars, clear=False):
            srv._refresh_env_settings()
            c0, c1, c2 = threading.Event(), threading.Event(), threading.Event()
            res: dict[int, object] = {}
            t0_ready = threading.Event()
            t0_go = threading.Event()

            def w0():
                res[0] = _consume_gen(eng._take_control(c0, 100, new=True))
                t0_ready.set()
                t0_go.wait(timeout=5.0)
                eng._release_control()

            def w1():
                res[1] = _consume_gen(eng._take_control(c1, 100, new=True))
                if res[1] is True:
                    eng._release_control()

            def w2():
                res[2] = _consume_gen(eng._take_control(c2, 100, new=True))
                if res[2] is True:
                    eng._release_control()

            t0 = threading.Thread(target=w0)
            t0.start()
            self.assertTrue(t0_ready.wait(timeout=2.0))

            t1 = threading.Thread(target=w1)
            t1.start()
            dl = time.monotonic() + 2.0
            while time.monotonic() < dl:
                with eng.slot_cv:
                    if eng.waiting >= 1:
                        break
                time.sleep(0.001)

            t2 = threading.Thread(target=w2)
            t2.start()
            while time.monotonic() < dl:
                with eng.slot_cv:
                    if eng.waiting >= 2:
                        break
                time.sleep(0.001)

            # Cancel waiter 1 right before holder 0 releases control:
            # ownership MUST transfer cleanly to waiter 2 with 0 deadlocks.
            c1.set()
            t0_go.set()

            for t in (t0, t1, t2):
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive(), "cancel re-transfer deadlocked")

            self.assertIs(res[0], True)
            self.assertIs(res[1], False)
            self.assertIs(res[2], True)
            self.assertIsNone(eng._ctl_owner)
            self.assertFalse(eng.ctl.locked())

    def test_cancel_retransfers_ctl_owner_fifo_and_fair_o1(self):
        self._run_cancel_retransfer_check({"STRATA_ADMIT_FIFO": "1", "STRATA_SCHED_FAIR_MAX_COLD": "0"})
        self._run_cancel_retransfer_check({"STRATA_ADMIT_FIFO": "0", "STRATA_SCHED_FAIR_MAX_COLD": "1"})

    def _run_deadline_expired_retransfer_check(self, env_vars: dict[str, str]):
        eng = _make_engine()
        with mock.patch.dict(os.environ, env_vars, clear=False):
            srv._refresh_env_settings()
            c0, c1, c2 = threading.Event(), threading.Event(), threading.Event()
            c1._strata_queue_deadline = time.monotonic() + 0.06
            res: dict[int, object] = {}
            t0_ready = threading.Event()
            t0_go = threading.Event()

            def w0():
                res[0] = _consume_gen(eng._take_control(c0, 100, new=True))
                t0_ready.set()
                t0_go.wait(timeout=5.0)
                eng._release_control()

            def w1():
                try:
                    res[1] = _consume_gen(eng._take_control(c1, 100, new=True))
                    if res[1] is True:
                        eng._release_control()
                except QueueWaitExpired:
                    res[1] = "expired"

            def w2():
                res[2] = _consume_gen(eng._take_control(c2, 100, new=True))
                if res[2] is True:
                    eng._release_control()

            t0 = threading.Thread(target=w0)
            t0.start()
            self.assertTrue(t0_ready.wait(timeout=2.0))
            t1 = threading.Thread(target=w1)
            t1.start()
            t2 = threading.Thread(target=w2)
            t2.start()

            dl = time.monotonic() + 2.0
            while time.monotonic() < dl:
                with eng.slot_cv:
                    if eng.waiting >= 2:
                        break
                time.sleep(0.001)

            # Wait until w1's deadline has expired (or is right at expiration), then release w0.
            time.sleep(0.08)
            t0_go.set()

            for t in (t0, t1, t2):
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive(), "QueueWaitExpired re-transfer deadlocked")

            self.assertIs(res[0], True)
            self.assertEqual(res[1], "expired")
            self.assertIs(res[2], True)
            self.assertIsNone(eng._ctl_owner)
            self.assertFalse(eng.ctl.locked())

    def test_queue_wait_expired_retransfers_ctl_owner_fifo_and_fair_o1(self):
        self._run_deadline_expired_retransfer_check({"STRATA_ADMIT_FIFO": "1", "STRATA_SCHED_FAIR_MAX_COLD": "0"})
        self._run_deadline_expired_retransfer_check({"STRATA_ADMIT_FIFO": "0", "STRATA_SCHED_FAIR_MAX_COLD": "1"})

    def _run_engine_died_wakes_all_36_check(self, env_vars: dict[str, str]):
        alive = [True]
        eng = _make_engine(alive_flag=alive)
        with mock.patch.dict(os.environ, env_vars, clear=False):
            srv._refresh_env_settings()
            died_count = [0]
            lock_cnt = threading.Lock()
            t0_ready = threading.Event()
            t0_go = threading.Event()

            def holder():
                c = threading.Event()
                ok = _consume_gen(eng._take_control(c, 100, new=True))
                self.assertTrue(ok)
                t0_ready.set()
                t0_go.wait(timeout=5.0)
                eng._release_control()

            t0 = threading.Thread(target=holder)
            t0.start()
            self.assertTrue(t0_ready.wait(timeout=2.0))

            waiters = []
            for idx in range(1, 36):
                def waiter(i: int = idx):
                    c = threading.Event()
                    try:
                        ok = _consume_gen(eng._take_control(c, 100 + i, new=True))
                        if ok is True:
                            eng._release_control()
                    except EngineDied:
                        with lock_cnt:
                            died_count[0] += 1

                t = threading.Thread(target=waiter)
                t.start()
                waiters.append(t)

            dl = time.monotonic() + 3.0
            while time.monotonic() < dl:
                with eng.slot_cv:
                    if eng.waiting == 35:
                        break
                time.sleep(0.002)

            # Kill engine and release holder -> MUST notify_all() & wake all 35 waiters with EngineDied!
            alive[0] = False
            notify_before = eng.slot_cv.notify_all_calls
            t0_go.set()

            t0.join(timeout=3.0)
            self.assertFalse(t0.is_alive())
            for t in waiters:
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive(), "waiter hung on EngineDied")

            self.assertEqual(died_count[0], 35)
            self.assertGreater(eng.slot_cv.notify_all_calls, notify_before)
            self.assertIsNone(eng._ctl_owner)
            self.assertFalse(eng.ctl.locked())

    def test_engine_died_wakes_all_35_waiters_fifo_and_fair_o1(self):
        self._run_engine_died_wakes_all_36_check({"STRATA_ADMIT_FIFO": "1", "STRATA_SCHED_FAIR_MAX_COLD": "0"})
        self._run_engine_died_wakes_all_36_check({"STRATA_ADMIT_FIFO": "0", "STRATA_SCHED_FAIR_MAX_COLD": "1"})

    def test_direct_transferred_owner_finally_releases_on_cancel_and_generator_close(self):
        # Deterministic test: manually transfer _ctl_owner to waiter 1 whose cancel fires BEFORE it
        # wakes up, and to waiter 2 whose generator is closed -> waiter 3 MUST acquire cleanly!
        for env_vars in (
            {"STRATA_ADMIT_FIFO": "1", "STRATA_SCHED_FAIR_MAX_COLD": "0"},
            {"STRATA_ADMIT_FIFO": "0", "STRATA_SCHED_FAIR_MAX_COLD": "1"},
        ):
            eng = _make_engine()
            with mock.patch.dict(os.environ, env_vars, clear=False):
                srv._refresh_env_settings()
                # Force waiter 1 to yield None (heartbeat) so we can inject direct _ctl_owner + close().
                c0, c1, c2 = threading.Event(), threading.Event(), threading.Event()
                self.assertTrue(_consume_gen(eng._take_control(c0, 64, new=True)))

                # Start waiter 1 generator until it yields heartbeat None
                g1 = eng._take_control(c1, 64, new=True)
                orig_mono = time.monotonic
                calls = [0]

                def fast_beat():
                    calls[0] += 1
                    return orig_mono() + (0.0 if calls[0] <= 2 else 15.0)

                w2_done = threading.Event()
                w2_ok = [False]

                def w2():
                    w2_ok[0] = bool(_consume_gen(eng._take_control(c2, 64, new=True)))
                    if w2_ok[0]:
                        eng._release_control()
                    w2_done.set()

                with mock.patch("serve.agx.badmit.time.monotonic", side_effect=fast_beat):
                    # Step g1 to first yield None (it is now enqueued and waiting while c0 holds ctl).
                    self.assertIsNone(next(g1))

                # Enqueue w2 behind g1
                t2 = threading.Thread(target=w2)
                t2.start()
                dl = orig_mono() + 2.0
                while orig_mono() < dl:
                    with eng.slot_cv:
                        if eng.waiting >= 2:
                            break
                    time.sleep(0.001)

                # Release c0 -> directly transfers _ctl_owner to g1!
                eng._release_control()
                with eng.slot_cv:
                    self.assertIsNotNone(eng._ctl_owner)
                    self.assertTrue(eng.ctl.locked())

                # Now close g1 (GeneratorExit) while g1 holds transferred _ctl_owner!
                # g1's finally MUST re-transfer _ctl_owner directly to w2!
                g1.close()
                self.assertTrue(w2_done.wait(timeout=3.0), "w2 deadlocked after g1.close()")
                t2.join(timeout=3.0)
                self.assertTrue(w2_ok[0])
                self.assertIsNone(eng._ctl_owner)
                self.assertFalse(eng.ctl.locked())

    def test_chaos_36_thread_mixed_cancel_timeout_stress(self):
        rng = random.Random(172)
        for env_vars in (
            {"STRATA_ADMIT_FIFO": "1", "STRATA_SCHED_FAIR_MAX_COLD": "0", "STRATA_ADMIT_SHORT_FIRST": "256"},
            {"STRATA_ADMIT_FIFO": "0", "STRATA_SCHED_FAIR_MAX_COLD": "1", "STRATA_ADMIT_SHORT_FIRST": "256"},
        ):
            eng = _make_engine()
            with mock.patch.dict(os.environ, env_vars, clear=False):
                srv._refresh_env_settings()
                counts = {"ok": 0, "cancel": 0, "expired": 0, "err": 0}
                cnt_lock = threading.Lock()
                threads = []
                cancels = []

                for i in range(36):
                    c = threading.Event()
                    mode = i % 4
                    if mode == 1:
                        c._strata_queue_deadline = time.monotonic() + rng.uniform(0.005, 0.03)
                    cancels.append((mode, c))

                    def worker(idx: int = i, cancel_ev: threading.Event = c):
                        try:
                            ok = _consume_gen(eng._take_control(cancel_ev, 128 if idx % 3 == 0 else 1024, new=True))
                            if ok is True:
                                time.sleep(0.002)
                                eng._release_control()
                                with cnt_lock:
                                    counts["ok"] += 1
                            else:
                                with cnt_lock:
                                    counts["cancel"] += 1
                        except QueueWaitExpired:
                            with cnt_lock:
                                counts["expired"] += 1
                        except BaseException:  # noqa: BLE001
                            with cnt_lock:
                                counts["err"] += 1

                    t = threading.Thread(target=worker)
                    threads.append(t)
                    t.start()

                # Randomly cancel ~25% of threads concurrently while others are handing off
                time.sleep(0.005)
                for mode, c in cancels:
                    if mode == 2:
                        c.set()

                for t in threads:
                    t.join(timeout=10.0)
                    self.assertFalse(t.is_alive(), "chaos stress worker deadlocked")

                self.assertEqual(counts["err"], 0)
                self.assertEqual(counts["ok"] + counts["cancel"] + counts["expired"], 36)
                self.assertGreater(counts["ok"], 0)
                self.assertIsNone(eng._ctl_owner)
                self.assertFalse(eng.ctl.locked())


if __name__ == "__main__":
    unittest.main()
