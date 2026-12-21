"""serve/test_badmit_zero_split_coalesce.py - Unit tests for opt-in BADMIT zero-split admission:
- STRATA_BADMIT_IDLE_COALESCE_MS (micro-coalesce wait before idle bypass; default 0)
- STRATA_BADMIT_PREP_SLIDE_MAX_MS (bounded <= 24 ms sliding pre_admit extension; default 0)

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
from serve.server import Service, StrataEngine  # noqa: E402


class _RecordingPipe:
    def __init__(self) -> None:
        self.text_headers: list[str] = []
        self._lock = threading.Lock()

    def write(self, data):
        text = data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data)
        with self._lock:
            for line in text.splitlines():
                if line:
                    self.text_headers.append(line)
        return len(data)

    def flush(self) -> None:
        pass


class _FakeProc:
    def __init__(self) -> None:
        self.stdin = _RecordingPipe()

    def poll(self):
        return None


def _make_batch_engine(batch: int = 16, groups: int = 4) -> StrataEngine:
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = batch
    e.slot_groups = groups
    e.slot_gs = max(1, batch // groups)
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
    e.waiting = 0
    e.admitting = 0
    e.wait_lens = []
    e.ctl_epoch = 0
    e.arrivals = collections.deque(maxlen=64)
    e.ctl = threading.Lock()
    e._admit_tickets = []
    e._pre_admit = 0
    e._idle_coalesce_waiters = 0
    e.lines = queue.Queue()
    e.proc = _FakeProc()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    e.env = {}
    e.args = []
    return e


def _exhaust_gen(gen) -> bool:
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return bool(stop.value)


def _release_if_serial(eng: StrataEngine, cancel: threading.Event) -> None:
    tk = getattr(cancel, "_strata_admit_ticket", None)
    if tk is None or getattr(tk, "outcome", None) != "cohort":
        eng._release_control()


def _queue_badmit_replies(eng: StrataEngine, count: int) -> None:
    for s in range(count):
        eng.lines.put("DONE 64 1 1.0 0.0 stop 0")
        eng.lines.put(f"BADM {s} 1")


class BadmitZeroSplitCoalesceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "STRATA_BATCH_ADMIT",
                "STRATA_ADMIT_FIFO",
                "STRATA_BATCH_ADMIT_WAKE",
                "STRATA_BATCH_ADMIT_WINDOW_MS",
                "STRATA_BATCH_ADMIT_MAX",
                "STRATA_BATCH_ADMIT_MAX_DELTA",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS",
                "STRATA_BADMIT_ZERO_WAIT_BYPASS",
                "STRATA_BADMIT_IDLE_COALESCE_MS",
                "STRATA_BADMIT_PREP_SLIDE_MAX_MS",
                "STRATA_QWEN4_BADMIT_CONC_PREFILL",
            )
        }
        for k in self._saved_env:
            os.environ.pop(k, None)
        server._refresh_env_settings()

    def tearDown(self) -> None:
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        server._refresh_env_settings()

    def test_defaults_and_clamping(self) -> None:
        self.assertEqual(server._badmit_idle_coalesce_ms(), 0.0)
        self.assertEqual(server._badmit_prep_slide_max_ms(), 0.0)
        self.assertEqual(server.BADMIT_IDLE_COALESCE_MS, 0.0)
        self.assertEqual(server.BADMIT_PREP_SLIDE_MAX_MS, 0.0)

        with mock.patch.dict(os.environ, {
            "STRATA_BADMIT_IDLE_COALESCE_MS": "99",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "80",
        }):
            self.assertEqual(server._badmit_idle_coalesce_ms(), 20.0)
            self.assertEqual(server._badmit_prep_slide_max_ms(), 24.0)

        with mock.patch.dict(os.environ, {
            "STRATA_BADMIT_IDLE_COALESCE_MS": "-5",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "off",
        }):
            self.assertEqual(server._badmit_idle_coalesce_ms(), 0.0)
            self.assertEqual(server._badmit_prep_slide_max_ms(), 0.0)

    def test_default_zero_preserves_instant_idle_bypass_and_noop_prep_guard(self) -> None:
        eng = _make_batch_engine(batch=16)
        svc = Service.__new__(Service)
        svc.engine = eng
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "0",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "0",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "0",
        })
        server._refresh_env_settings()

        cancel = threading.Event()
        guard = svc.begin_admission_prep(cancel)
        self.assertFalse(guard.active)
        self.assertEqual(eng._pre_admit, 0)

        cohort_calls: list[int] = []
        eng._admit_cohort = lambda *a, **kw: cohort_calls.append(1)  # type: ignore[method-assign]
        t0 = time.monotonic()
        ok = _exhaust_gen(eng._take_control(cancel, 64, new=True, prompt=[1] * 64))
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertTrue(ok)
        self.assertEqual(cohort_calls, [])
        self.assertLess(elapsed_ms, 10.0)
        eng._release_control()

    def test_solo_request_with_idle_coalesce_exits_promptly(self) -> None:
        eng = _make_batch_engine(batch=16)
        svc = Service.__new__(Service)
        svc.engine = eng
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "0",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "2.5",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "24",
        })
        server._refresh_env_settings()

        cancel = threading.Event()
        guard = svc.begin_admission_prep(cancel)
        self.assertTrue(guard.active)
        cohort_calls: list[int] = []
        eng._admit_cohort = lambda *a, **kw: cohort_calls.append(1)  # type: ignore[method-assign]
        try:
            t0 = time.monotonic()
            ok = _exhaust_gen(eng._take_control(cancel, 64, new=True, prompt=[1] * 64))
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertTrue(ok)
            self.assertEqual(cohort_calls, [])
            self.assertEqual(eng._pre_admit, 0)
            self.assertEqual(eng._idle_coalesce_waiters, 0)
            # Waits ~2.5 ms micro-coalesce window, never falls into 12 ms / 24 ms cohort hold.
            self.assertGreaterEqual(elapsed_ms, 2.0)
            self.assertLess(elapsed_ms, 12.0)
            eng._release_control()
        finally:
            guard.release()

    def test_sixteen_staggered_requests_coalesce_into_single_wave_zero_split(self) -> None:
        eng = _make_batch_engine(batch=16)
        svc = Service.__new__(Service)
        svc.engine = eng
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "0",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "3",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "24",
            "STRATA_QWEN4_BADMIT_CONC_PREFILL": "0",
        })
        server._refresh_env_settings()

        sent_waves: list[int] = []

        def fake_send(records):
            sent_waves.append(len(records))

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None

        eng._send_batch_admit = fake_send  # type: ignore[method-assign]
        eng._drain_admit_outcomes = fake_drain  # type: ignore[method-assign]

        outcomes: list[bool] = []
        outcomes_lock = threading.Lock()
        errors: list[BaseException] = []

        # Request 0 enters and finishes prepare immediately (0 ms) while siblings 1..15 start
        # entering AdmissionPrepGuard ~1.2 ms later and trickle out of prepare() across 4..18 ms.
        def run_req(idx: int) -> None:
            cancel = threading.Event()
            guard = None
            try:
                if idx > 0:
                    time.sleep(0.0012 + (idx - 1) * 0.0001)
                guard = svc.begin_admission_prep(cancel)
                if idx > 0:
                    # Spread completions from ~4 ms to ~18 ms (> 12 ms base window, < 24 ms slide cap).
                    time.sleep(0.003 + (idx - 1) * 0.001)
                ok = _exhaust_gen(eng._take_control(cancel, 64, new=True, prompt=[idx + 1] * 64))
                with outcomes_lock:
                    outcomes.append(ok)
                if ok:
                    _release_if_serial(eng, cancel)
            except BaseException as exc:  # pragma: no cover - surfaced by assertion
                with outcomes_lock:
                    errors.append(exc)
            finally:
                if guard is not None:
                    guard.release()

        t0 = time.monotonic()
        threads = [threading.Thread(target=run_req, args=(i,), daemon=True) for i in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=3.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        self.assertEqual(errors, [])
        self.assertEqual(len(outcomes), 16)
        self.assertTrue(all(outcomes))
        self.assertEqual(sent_waves, [16], f"expected single n=16 wave, got {sent_waves}")
        self.assertEqual(eng._pre_admit, 0)
        self.assertEqual(eng._idle_coalesce_waiters, 0)
        self.assertLess(elapsed_ms, 80.0)

    def test_sliding_window_early_exits_when_pre_admit_clears_and_caps_stuck_peer(self) -> None:
        eng = _make_batch_engine(batch=16)
        svc = Service.__new__(Service)
        svc.engine = eng
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "0",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "3",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "24",
        })
        server._refresh_env_settings()

        sent_waves: list[int] = []

        def fake_send(records):
            sent_waves.append(len(records))

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None

        eng._send_batch_admit = fake_send  # type: ignore[method-assign]
        eng._drain_admit_outcomes = fake_drain  # type: ignore[method-assign]

        # Stuck peer stays in prepare() for 120 ms with zero new arrivals after t=0 -> must NOT stall.
        c_stuck = threading.Event()
        g_stuck = svc.begin_admission_prep(c_stuck)
        c1, c2 = threading.Event(), threading.Event()
        g1 = svc.begin_admission_prep(c1)
        g2 = svc.begin_admission_prep(c2)
        results: list[bool] = []

        def run_p(cancel, delay_s):
            if delay_s > 0:
                time.sleep(delay_s)
            ok = _exhaust_gen(eng._take_control(cancel, 64, new=True, prompt=[1] * 64))
            results.append(ok)
            if ok:
                _release_if_serial(eng, cancel)

        try:
            t0 = time.monotonic()
            th1 = threading.Thread(target=run_p, args=(c1, 0.0), daemon=True)
            th2 = threading.Thread(target=run_p, args=(c2, 0.002), daemon=True)
            th1.start()
            th2.start()
            th1.join(timeout=2.0)
            th2.join(timeout=2.0)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
        finally:
            g1.release()
            g2.release()
            g_stuck.release()

        self.assertEqual(sent_waves, [2])
        self.assertEqual(results, [True, True])
        # Base 12 ms window fires promptly when no more arrivals appear (never waits 80-120 ms).
        self.assertLess(elapsed_ms, 45.0)
        self.assertEqual(eng._pre_admit, 0)

    def test_sliding_window_hard_caps_at_24ms_under_continuous_arrivals(self) -> None:
        eng = _make_batch_engine(batch=16)
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "0",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "24",
        })
        server._refresh_env_settings()

        sent_waves: list[int] = []
        eng._send_batch_admit = lambda recs: sent_waves.append(len(recs))  # type: ignore[method-assign]

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None

        eng._drain_admit_outcomes = fake_drain  # type: ignore[method-assign]

        # Hold pre_admit > 0 and trickle tickets every 2.5 ms for 45 ms (> 24 ms hard cap).
        eng._pre_admit = 1
        stop = threading.Event()

        def add_ticket(idx: int) -> None:
            c = threading.Event()
            e = [64, time.monotonic(), True, [idx] * 64, c, None]
            t = server.AdmitTicket(e, c, [idx] * 64, 64, {}, None, 16, 1)
            with eng.slot_cv:
                eng._admit_tickets.append(t)
                eng.wait_lens.append(e)
                eng.waiting += 1
                eng.slot_cv.notify_all()

        add_ticket(1)
        lead = eng._admit_tickets[0]

        def feeder() -> None:
            for idx in range(2, 14):
                if stop.is_set():
                    break
                time.sleep(0.0025)
                add_ticket(idx)

        th = threading.Thread(target=feeder, daemon=True)
        th.start()
        t0 = time.monotonic()
        _exhaust_gen(eng._admit_cohort(lead, 1, collections.deque()))
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        stop.set()
        th.join(timeout=2.0)

        self.assertEqual(len(sent_waves), 1)
        self.assertGreaterEqual(sent_waves[0], 4)
        self.assertLess(sent_waves[0], 14)
        # Hard-capped at 24 ms (+ modest scheduler slack on WSL).
        self.assertGreaterEqual(elapsed_ms, 20.0)
        self.assertLess(elapsed_ms, 45.0)

    def test_idle_coalesce_without_prep_guard_prevents_double_bypass(self) -> None:
        eng = _make_batch_engine(batch=16)
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "0",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "4",
        })
        server._refresh_env_settings()

        sent_waves: list[int] = []
        eng._send_batch_admit = lambda recs: sent_waves.append(len(recs))  # type: ignore[method-assign]

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None

        eng._drain_admit_outcomes = fake_drain  # type: ignore[method-assign]

        results: list[bool] = []

        def run_req(idx: int) -> None:
            if idx == 1:
                time.sleep(0.001)
            c = threading.Event()
            ok = _exhaust_gen(eng._take_control(c, 64, new=True, prompt=[idx + 1] * 64))
            results.append(ok)
            if ok:
                _release_if_serial(eng, c)

        th0 = threading.Thread(target=run_req, args=(0,), daemon=True)
        th1 = threading.Thread(target=run_req, args=(1,), daemon=True)
        th0.start()
        th1.start()
        th0.join(timeout=2.0)
        th1.join(timeout=2.0)

        self.assertEqual(results, [True, True])
        self.assertEqual(sent_waves, [2], f"expected single n=2 wave, got {sent_waves}")
        self.assertEqual(eng._idle_coalesce_waiters, 0)

    def test_fifo_enqueue_happens_under_slot_cv(self) -> None:
        eng = _make_batch_engine(batch=4)
        with mock.patch.dict(os.environ, {"STRATA_ADMIT_FIFO": "1", "STRATA_BATCH_ADMIT": "0"}):
            server._refresh_env_settings()
            eng.ctl.acquire()
            observed_under_lock: list[bool] = []
            orig_cv = eng.slot_cv

            class _CheckingDeque(collections.deque):
                def append(self, item):
                    observed_under_lock.append(orig_cv._is_owned())
                    super().append(item)

            eng._ctl_fifo_q = _CheckingDeque()
            cancel = threading.Event()
            gen = eng._take_control(cancel, 32, new=True, prompt=[1] * 32)
            t = threading.Thread(target=lambda: _exhaust_gen(gen), daemon=True)
            t.start()
            time.sleep(0.03)
            cancel.set()
            with eng.slot_cv:
                eng.slot_cv.notify_all()
            eng.ctl.release()
            t.join(timeout=2.0)
            self.assertEqual(observed_under_lock, [True])

    def test_idle_coalesce_skips_sleep_when_ctl_locked_and_notifies_on_cancel(self) -> None:
        eng = _make_batch_engine(batch=16)
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "20",
        })
        server._refresh_env_settings()
        # Hold ctl so _wait_idle_coalesce_locked must NOT sleep for 20ms.
        eng.ctl.acquire()
        cancel = threading.Event()
        t0 = time.monotonic()
        gen = eng._take_control(cancel, 64, new=True, prompt=[1] * 64)
        th = threading.Thread(target=lambda: _exhaust_gen(gen), daemon=True)
        th.start()
        deadline = time.monotonic() + 0.015
        while eng.waiting == 0 and time.monotonic() < deadline:
            time.sleep(0.0005)
        enq_ms = (time.monotonic() - t0) * 1000.0
        self.assertEqual(eng.waiting, 1)
        self.assertLess(enq_ms, 15.0)
        cancel.set()
        with eng.slot_cv:
            eng.slot_cv.notify_all()
        eng.ctl.release()
        th.join(timeout=2.0)

        # Cancel inside _wait_idle_coalesce_locked must wake a waiter on slot_cv via notify_all().
        woke = threading.Event()

        def _waiter():
            with eng.slot_cv:
                if eng.slot_cv.wait(timeout=0.5):
                    woke.set()

        wt = threading.Thread(target=_waiter, daemon=True)
        wt.start()
        time.sleep(0.01)
        c2 = threading.Event()
        th2 = threading.Thread(
            target=lambda: _exhaust_gen(eng._take_control(c2, 64, new=True, prompt=[2] * 64)),
            daemon=True,
        )
        th2.start()
        time.sleep(0.003)
        c2.set()
        with eng.slot_cv:
            eng.slot_cv.notify_all()
        th2.join(timeout=2.0)
        wt.join(timeout=1.0)
        self.assertTrue(woke.is_set())
        self.assertEqual(eng._idle_coalesce_waiters, 0)

    def test_prep_ms_does_not_shadow_slide_max_ms_for_light_turns(self) -> None:
        eng = _make_batch_engine(batch=16)
        os.environ.update({
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "2",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "4",
            "STRATA_BADMIT_PREP_SLIDE_MAX_MS": "24",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_QWEN4_BADMIT_CONC_PREFILL": "0",
        })
        server._refresh_env_settings()
        svc = Service.__new__(Service)
        svc.engine = eng
        sent_waves: list[int] = []
        eng._send_batch_admit = lambda recs: sent_waves.append(len(recs))  # type: ignore[method-assign]

        def fake_drain(chosen, born, lines_q, ownership=None):
            for t in chosen:
                eng._set_admit_outcome(t, "cohort")
            if False:
                yield None

        eng._drain_admit_outcomes = fake_drain  # type: ignore[method-assign]
        # Hold one guard active so pre_admit > 0 throughout the sliding window.
        g_hold = svc.begin_admission_prep(threading.Event())
        try:
            # Seed an arrival before starting th0 so th0 joins cohort instead of idle bypass.
            with eng.slot_cv:
                eng.arrivals.append(time.monotonic())
            res: list[bool] = []
            res_lock = threading.Lock()

            def run_req(idx: int, delay_s: float) -> None:
                if delay_s > 0.0:
                    time.sleep(delay_s)
                c = threading.Event()
                ok = _exhaust_gen(eng._take_control(c, 64, new=True, prompt=[idx + 1] * 64))
                with res_lock:
                    res.append(ok)
                if ok:
                    _release_if_serial(eng, c)

            # First request arrives at t=0; staggered siblings arrive every 1.8ms (< 4ms slide gap),
            # extending past prep_ms=4ms (to ~7.2ms) while staying inside slide_max_ms=24ms.
            th0 = threading.Thread(target=run_req, args=(0, 0.0), daemon=True)
            th0.start()
            wait_dl = time.monotonic() + 0.5
            while eng.waiting == 0 and time.monotonic() < wait_dl:
                time.sleep(0.0002)
            t_start = time.monotonic()
            siblings = [
                threading.Thread(target=run_req, args=(i, i * 0.0018), daemon=True)
                for i in range(1, 5)
            ]
            for th in siblings:
                th.start()
            th0.join(timeout=2.0)
            for th in siblings:
                th.join(timeout=2.0)
            elapsed_ms = (time.monotonic() - t_start) * 1000.0
            self.assertEqual(res, [True] * 5)
            self.assertGreaterEqual(elapsed_ms, 7.0)
            self.assertEqual(sent_waves, [5], f"expected sliding prep to coalesce despite prep_ms=4, got {sent_waves}")
        finally:
            g_hold.release()

    def test_cold_conc_zero_hold_waits_for_active_idle_coalesce_waiter(self) -> None:
        eng = _make_batch_engine(batch=16)
        eng.slot_busy[0] = True
        with mock.patch.dict(os.environ, {
            "STRATA_BATCH_ADMIT": "1",
            "STRATA_BATCH_ADMIT_WAKE": "1",
            "STRATA_BATCH_ADMIT_WINDOW_MS": "0",
            "STRATA_BATCH_ADMIT_MAX": "16",
            "STRATA_BATCH_ADMIT_MAX_DELTA": "2048",
            "STRATA_BADMIT_ZERO_WAIT_BYPASS": "1",
            "STRATA_BADMIT_IDLE_COALESCE_MS": "15",
            "STRATA_QWEN4_BADMIT_CONC_PREFILL": "1",
            "STRATA_QWEN4_BADMIT_COLD_CAP": "4",
            "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA": "262144",
        }):
            server._refresh_env_settings()
            sent_waves: list[int] = []
            eng._send_batch_admit = lambda recs: sent_waves.append(len(recs))  # type: ignore[method-assign]

            def fake_drain(chosen, born, lines_q, ownership=None):
                for t in chosen:
                    eng._set_admit_outcome(t, "cohort")
                if False:
                    yield None

            eng._drain_admit_outcomes = fake_drain  # type: ignore[method-assign]
            eng.ctl.acquire()
            c_lead = threading.Event()
            lead_tk = server.AdmitTicket([4096, time.monotonic(), True, [1] * 4096, c_lead, None], c_lead, [1] * 4096, 4096, "", None, 1, eng.gen)
            with eng.slot_cv:
                eng._admit_tickets.append(lead_tk)
                eng._idle_coalesce_waiters = 1

            def clear_waiter():
                time.sleep(0.01)
                with eng.slot_cv:
                    eng._idle_coalesce_waiters = 0
                    eng.slot_cv.notify_all()

            cw = threading.Thread(target=clear_waiter, daemon=True)
            cw.start()
            t0 = time.monotonic()
            _exhaust_gen(eng._admit_cohort(lead_tk, eng.gen, eng.lines, {"handed": False}))
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            eng.ctl.release()
            cw.join(timeout=1.0)
            self.assertGreaterEqual(elapsed_ms, 8.0)


if __name__ == "__main__":
    unittest.main()
