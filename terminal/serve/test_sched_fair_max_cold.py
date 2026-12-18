#!/usr/bin/env python3
"""STRATA_SCHED_FAIR_MAX_COLD=1 scheduler unit & concurrency tests.

Verifies the 3 fair max_cold + O(1) wakeup invariants:
  (i)   cache_epoch bumps on ALL 3 cache mutations (BaseClone/Tier-0 publish, turn-end KV publish, eviction)
        with O(W) lazy (l_rem, hit) caching (zero O(W^2) recompute storms).
  (ii)  O(1) per-entry Event wakeup + lost-wakeup guard in finally: (cancel/disconnect/admit with waiters remaining).
  (iii) max_cold hoisted ABOVE STRATA_QWEN4_SCHED_HRRN_LREM=1; ADMIT_MAX_WAIT_S aging NEVER bypasses
        cold_active >= max_cold (zero 4-cold stampede), uses exact next_starve_deadline - now timeout
        (0 ms poll gap), and jumps aged cold ahead of warm as soon as cold_active < max_cold.
"""
from __future__ import annotations

import collections
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SERVE_DIR = Path(__file__).resolve().parent
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import server  # noqa: E402


def _make_stub_engine(n_slots: int = 8):
    eng = server.StrataEngine.__new__(server.StrataEngine)
    eng.slot_cv = threading.Condition()
    eng.ctl = threading.Lock()
    eng.ctl_epoch = 0
    eng.waiting = 0
    eng.wait_lens = []
    eng.arrivals = collections.deque(maxlen=64)
    eng._admit_tickets = []
    eng._ctl_seq = 0
    eng.batch = n_slots
    eng.slot_busy = [False] * n_slots
    eng.slot_claims = set()
    eng.slot_releasing = set()
    eng.slot_held = [[] for _ in range(n_slots)]
    eng.slot_used = [0.0] * n_slots
    eng.slot_live = [None] * n_slots
    eng.starting = False
    eng._alive_flag = True
    eng.alive = lambda: eng._alive_flag
    eng.session_leases = None
    return eng


class _FakeLeases:
    def __init__(self):
        self.tiers = {}
        self.evicted_seen = []

    def get_session_tier(self, sid: str):
        return self.tiers.get(sid, ("none", None))

    def sync_cpp_evictions(self, keys):
        for k in keys:
            self.evicted_seen.append(k)
            self.tiers.pop(k, None)

    def demote_to_ram(self, sid: str):
        self.tiers.pop(sid, None)


class _FakeBaseSF:
    def __init__(self):
        self.finished = []

    def finish_leader(self, key: str, *, cached_tokens: int = 0, ok: bool = True):
        self.finished.append((key, cached_tokens, ok))


class TestSchedFairMaxCold(unittest.TestCase):
    def test_default_off_preserves_legacy_hrrn_lrem_behavior(self):
        eng = _make_stub_engine(4)
        eng.slot_live[0] = {"state": "reading", "prompt_tokens": 131072, "prompt_read": 0}
        eng.slot_live[1] = {"state": "reading", "prompt_tokens": 131072, "prompt_read": 0}
        now = time.monotonic()
        cold = [65536, now - 10.0, True, [1] * 65536, threading.Event(), None]
        eng.wait_lens = [cold]
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                "STRATA_SCHED_FAIR_MAX_COLD": "0",
                "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
            },
            clear=False,
        ):
            # Legacy default=0: HRRN_LREM returns cold even though cold_active == 2
            with eng.slot_cv:
                self.assertIs(eng._admit_next(), cold)

    def test_max_cold_hoisted_above_hrrn_lrem_blocks_cold_and_admits_warm(self):
        eng = _make_stub_engine(4)
        eng.slot_live[0] = {"state": "reading", "prompt_tokens": 327680, "prompt_read": 1024}
        eng.slot_live[1] = {"state": "reading", "prompt_tokens": 327680, "prompt_read": 2048}
        now = time.monotonic()
        cold_a = [100000, now - 5.0, True, [1] * 100000, threading.Event(), None]
        warm_b = [256, now - 0.1, True, [1] * 32768, threading.Event(), None]
        eng.wait_lens = [cold_a, warm_b]
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                "STRATA_SCHED_FAIR_MAX_COLD": "1",
                "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
            },
            clear=False,
        ):
            with eng.slot_cv:
                self.assertIs(eng._admit_next(), warm_b)
                # When ONLY cold waiters remain and cold_active >= max_cold, MUST return None (no bypass!)
                eng.wait_lens = [cold_a]
                self.assertIsNone(eng._admit_next())
                # Once one reading slot finishes prefill -> decoding, cold_active drops 2 -> 1 -> cold admitted!
                eng.slot_live[0]["state"] = "decoding"
                self.assertIs(eng._admit_next(), cold_a)

    def test_aging_never_bypasses_max_cold_anti_stampede(self):
        eng = _make_stub_engine(8)
        eng.slot_live[0] = {"state": "reading", "prompt_tokens": 327680, "prompt_read": 0}
        eng.slot_live[1] = {"state": "reading", "prompt_tokens": 327680, "prompt_read": 0}
        now = time.monotonic()
        # 4 cold 320K requests ALL aged way past ADMIT_MAX_WAIT_S simultaneously!
        colds = [
            [320000, now - 60.0 + i * 0.01, True, [1] * 320000, threading.Event(), None]
            for i in range(4)
        ]
        warm = [128, now - 0.01, True, [1] * 32768, threading.Event(), None]
        with (
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 1.0),
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
        ):
            with eng.slot_cv:
                # Case A: 4 aged colds + 0 warms while cold_active == 2 -> MUST return None (zero stampede!)
                eng.wait_lens = list(colds)
                self.assertIsNone(eng._admit_next())
                # Case B: 4 aged colds + 1 fresh warm while cold_active == 2 -> ONLY warm admitted!
                eng.wait_lens = list(colds) + [warm]
                self.assertIs(eng._admit_next(), warm)
                # Case C: slot 0 transitions reading -> decoding (cold_active = 1 < max_cold = 2)
                # -> oldest aged cold IMMEDIATELY jumps ahead of warm!
                eng.slot_live[0]["state"] = "decoding"
                self.assertIs(eng._admit_next(), colds[0])

    def test_exact_starve_deadline_timeout_zero_poll_gap(self):
        eng = _make_stub_engine(4)
        now = time.monotonic()
        # Cold waiter arrives so it crosses ADMIT_MAX_WAIT_S in exactly 45 ms
        cold = [50000, now - 0.955, True, [1] * 50000, threading.Event(), None]
        warm = [128, now - 0.005, True, [1] * 32768, threading.Event(), None]
        eng.wait_lens = [cold, warm]
        with (
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 1.0),
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
        ):
            with eng.slot_cv:
                t_exact = eng._next_starve_timeout_locked(cold, now, 0.5)
                # Must be ~0.045s (NOT 0.5s 500ms poll gap!)
                self.assertGreater(t_exact, 0.01)
                self.assertLess(t_exact, 0.08)

                # When cold_active == max_cold, cold aging cannot fire anyway -> stays bounded by max_wait
                eng.slot_live[0] = {"state": "reading", "prompt_tokens": 320000, "prompt_read": 0}
                eng.slot_live[1] = {"state": "reading", "prompt_tokens": 320000, "prompt_read": 0}
                t_capped = eng._next_starve_timeout_locked(cold, now, 0.5)
                self.assertAlmostEqual(t_capped, 0.5, places=3)

    def test_cache_epoch_lazy_lrem_and_all_cache_mutations(self):
        eng = _make_stub_engine(4)
        leases = _FakeLeases()
        eng.session_leases = leases
        eng.base_singleflight = _FakeBaseSF()
        prompt = list(range(4096))
        now = time.monotonic()

        waiters = []
        for i in range(16):
            c = threading.Event()
            setattr(c, "_strata_session_id", f"sess-{i}")
            waiters.append([4096, now - 0.01 * i, True, prompt, c, None])
        eng.wait_lens = list(waiters)

        with mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                "STRATA_SCHED_FAIR_MAX_COLD": "1",
                "STRATA_DELTA_ADMIT_TIER2": "1",
            },
            clear=False,
        ):
            with eng.slot_cv:
                # First call computes 16 entries once; 10 more calls at same epoch do ZERO recomputes!
                for _ in range(10):
                    eng._admit_next()
                self.assertEqual(eng.__dict__["_sched_lrem_recomputes"], 16)
                ep0 = eng.__dict__.get("_sched_cache_epoch", 0)

            # Mutation 1: BaseClone / Tier-0 publish bumps cache_epoch!
            leader_c = threading.Event()
            setattr(leader_c, "_strata_base_singleflight_owned", True)
            setattr(leader_c, "_strata_base_save_key", "base-key-1")
            setattr(leader_c, "_strata_base_save_len", 3840)
            server.StrataEngine._release_base_singleflight(eng, leader_c, ok=True)
            ep1 = eng.__dict__["_sched_cache_epoch"]
            self.assertGreater(ep1, ep0)

            # Simulate sess-7 now having a cached prefix in session_leases after KV publish
            leases.tiers["sess-7"] = ("vram", {"held_count": 3900, "token_ids": prompt[:3900]})
            # Mutation 2: Turn-end KV publish (_set_slot_held + _tier2_shadow_park) bumps cache_epoch!
            eng._set_slot_held(0, prompt[:3900])
            ep2 = eng.__dict__["_sched_cache_epoch"]
            self.assertGreater(ep2, ep1)
            eng._tier2_shadow_park("sess-7", prompt[:3900], est_mib=4.0)
            ep2b = eng.__dict__["_sched_cache_epoch"]
            self.assertGreater(ep2b, ep2)

            # With cold_active == max_cold == 1, sess-7 is now recognized as WARM (l_rem = 196 < 2048)!
            eng.slot_live[0] = {"state": "reading", "prompt_tokens": 100000, "prompt_read": 0}
            with mock.patch.dict(os.environ, {"STRATA_MAX_CONCURRENT_COLD_PREFILLS": "1"}, clear=False):
                with eng.slot_cv:
                    picked = eng._admit_next()
                    self.assertIs(picked, waiters[7])

            # Mutation 3: Eviction (_tier2_shadow_delete + _tier2_shadow_reconcile_evictions) bumps cache_epoch!
            leases.sync_cpp_evictions(["sess-7"])
            self.assertTrue(eng._tier2_shadow_delete("sess-7"))
            ep3 = eng.__dict__["_sched_cache_epoch"]
            self.assertGreater(ep3, ep2b)

            # After eviction + epoch bump, sess-7 is cold again -> blocked while cold_active == 1!
            with mock.patch.dict(os.environ, {"STRATA_MAX_CONCURRENT_COLD_PREFILLS": "1"}, clear=False):
                with eng.slot_cv:
                    self.assertIsNone(eng._admit_next())

    def test_o1_wakeup_and_lost_wakeup_guard_on_cancel_and_drain(self):
        eng = _make_stub_engine(16)
        admitted_order: list[int] = []
        errors: list[BaseException] = []

        with (
            mock.patch.object(server, "BATCH_ADMIT", False),
            mock.patch.object(server, "ADMIT_FIFO", False),
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048),
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0),
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
        ):
            # Hold ctl so all 12 waiters queue up cleanly behind the gate
            eng.ctl.acquire()

            def _worker(idx: int, plen: int, cancel_ev: threading.Event, delay_hold: float = 0.002):
                try:
                    gen = eng._take_control(cancel_ev, plen=plen, new=True, prompt=[1] * plen)
                    got = False
                    while True:
                        try:
                            next(gen)
                        except StopIteration as st:
                            got = bool(st.value)
                            break
                    if got:
                        admitted_order.append(idx)
                        time.sleep(delay_hold)
                        eng._release_control()
                except BaseException as exc:
                    errors.append(exc)

            # Thread 0 is the highest-priority short warm request (plen=64) that gets CANCELLED
            # while selected as _sched_next_entry before ctl releases -> MUST trigger finally: lost-wakeup guard!
            cancels = [threading.Event() for _ in range(12)]
            plens = [64] + [128 + i * 32 for i in range(1, 12)]
            threads = [
                threading.Thread(target=_worker, args=(i, plens[i], cancels[i]), daemon=True)
                for i in range(12)
            ]
            for th in threads:
                th.start()

            # Wait until all 12 are queued
            t0 = time.monotonic()
            while time.monotonic() - t0 < 2.0:
                with eng.slot_cv:
                    if eng.waiting == 12:
                        break
                time.sleep(0.005)
            self.assertEqual(eng.waiting, 12)

            # Cancel the winning #0 entry BEFORE releasing ctl!
            cancels[0].set()
            with eng.slot_cv:
                eng._schedule_and_wake_next_locked()
            threads[0].join(timeout=2.0)
            self.assertFalse(threads[0].is_alive(), "cancelled winner must exit promptly")

            # Now release ctl — ALL remaining 11 threads MUST drain with ZERO lost wakeups!
            eng._release_control()
            for th in threads[1:]:
                th.join(timeout=4.0)
                self.assertFalse(th.is_alive(), "lost wakeup detected: waiter hung!")

            self.assertEqual(errors, [])
            self.assertEqual(sorted(admitted_order), list(range(1, 12)))
            # O(1) wakeup check: total single-entry wakeups should be O(N), not O(N^2) (~144)!
            wakes = eng.__dict__.get("_sched_o1_wakeups", 0)
            self.assertGreater(wakes, 0)
            self.assertLess(wakes, 60)

    def test_cold_waiters_blocked_until_reading_slot_transitions_to_decoding(self):
        eng = _make_stub_engine(4)
        eng.slot_live[0] = {"state": "reading", "prompt_tokens": 320000, "prompt_read": 0}
        eng.slot_live[1] = {"state": "reading", "prompt_tokens": 320000, "prompt_read": 0}
        admitted_at: list[float] = []

        with (
            mock.patch.object(server, "BATCH_ADMIT", False),
            mock.patch.object(server, "ADMIT_FIFO", False),
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 0.05),  # Ages quickly -> must STILL obey max_cold!
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
        ):
            cancel_ev = threading.Event()

            def _cold_worker():
                gen = eng._take_control(cancel_ev, plen=65536, new=True, prompt=[1] * 65536)
                got = False
                while True:
                    try:
                        next(gen)
                    except StopIteration as st:
                        got = bool(st.value)
                        break
                if got:
                    admitted_at.append(time.monotonic())
                    eng._release_control()

            th = threading.Thread(target=_cold_worker, daemon=True)
            th.start()
            # Sleep 120ms (> ADMIT_MAX_WAIT_S = 50ms!): cold waiter MUST STILL BE BLOCKED because cold_active == 2!
            time.sleep(0.12)
            self.assertEqual(admitted_at, [], "aged cold waiter bypassed cold_active >= max_cold!")

            # Now slot 0 finishes reading -> enters decoding -> notifies slot_live change -> immediate wakeup!
            t_release = time.monotonic()
            eng.slot_live[0]["state"] = "decoding"
            eng._notify_slot_live_changed()

            th.join(timeout=2.0)
            self.assertFalse(th.is_alive(), "cold waiter did not wake after reading->decoding transition!")
            self.assertEqual(len(admitted_at), 1)
            self.assertLess(admitted_at[0] - t_release, 0.25, "cold waiter wake latency exceeded 250ms!")

    def test_set_slot_held_updates_crc_and_meta_before_epoch_bump_and_wakes_on_empty(self):
        eng = _make_stub_engine(4)
        eng.slot_live[0] = {"state": "reading", "prompt_tokens": 320000, "prompt_read": 0}
        eng.slot_live[1] = {"state": "reading", "prompt_tokens": 320000, "prompt_read": 0}
        seen_snapshots = []
        orig_bump = eng._bump_sched_cache_epoch

        def _spy_bump(*, wake: bool = True):
            seen_snapshots.append((
                wake,
                list(eng.slot_held[0]),
                eng.slot_held_crc[0] if getattr(eng, "slot_held_crc", None) else None,
                eng.slot_held_meta[0] if getattr(eng, "slot_held_meta", None) else None,
            ))
            return orig_bump(wake=wake)

        with (
            mock.patch.object(server, "BATCH_ADMIT", False),
            mock.patch.object(server, "ADMIT_FIFO", False),
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_SLOT_HELD_FAST_META": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
            mock.patch.object(eng, "_bump_sched_cache_epoch", side_effect=_spy_bump),
        ):
            toks = list(range(100, 180))
            eng._set_slot_held(0, toks)
            self.assertEqual(len(seen_snapshots), 1)
            wake1, held1, crc1, meta1 = seen_snapshots[0]
            self.assertTrue(wake1)
            self.assertEqual(held1, toks)
            self.assertIsNotNone(crc1, "slot_held_crc must be populated BEFORE cache_epoch bump!")
            self.assertEqual(crc1[0], len(toks))
            self.assertIsNotNone(meta1, "slot_held_meta must be populated BEFORE cache_epoch bump!")
            self.assertEqual(meta1[0], len(toks))

            # Clearing a slot with tokens=[] MUST also clear crc/meta first AND pass wake=True!
            eng._set_slot_held(0, [])
            self.assertEqual(len(seen_snapshots), 2)
            wake2, held2, crc2, meta2 = seen_snapshots[1]
            self.assertTrue(wake2, "_set_slot_held(slot, []) must pass wake=True to avoid lost wakeups!")
            self.assertEqual(held2, [])
            self.assertIsNone(crc2)
            self.assertIsNone(meta2)

    def test_session_leases_acquire_and_cleanup_expired_bump_cache_epoch(self):
        eng = _make_stub_engine(4)
        eng.slot_order = [0, 1, 2, 3]
        eng.slot_groups = 1

        class _MutatingLeases(_FakeLeases):
            def __init__(self):
                super().__init__()
                self.expired_count = 1
                self.acquired = []

            def acquire(self, **kwargs):
                self.acquired.append(kwargs)
                return {"session_id": kwargs.get("session_id"), "slot": kwargs.get("slot")}

            def cleanup_expired(self) -> int:
                c = self.expired_count
                self.expired_count = 0
                return c

            def get_slot(self, sid: str):
                return None

            def get_leased_slots(self):
                return {}

        leases = _MutatingLeases()
        eng.session_leases = leases

        class _FakeSvc:
            pass

        svc = _FakeSvc()
        svc.engine = eng
        svc.session_leases = leases
        cancel = threading.Event()
        setattr(cancel, "_strata_session_id", "sess-acquire-1")
        setattr(cancel, "_strata_slot", 0)
        setattr(cancel, "_strata_held_count", 4096)

        with mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                "STRATA_SCHED_FAIR_MAX_COLD": "1",
            },
            clear=False,
        ):
            ep0 = int(eng.__dict__.get("_sched_cache_epoch", 0))
            server.maybe_acquire_session_lease(svc, "sess-acquire-1", cancel, "stop", False, req={}, api="openai")
            ep1 = int(eng.__dict__.get("_sched_cache_epoch", 0))
            self.assertGreater(ep1, ep0, "session_leases.acquire() must bump _sched_cache_epoch!")

            # pick_slot() calling cleanup_expired() returning >0 must bump _sched_cache_epoch!
            eng.pick_slot([1, 2, 3, 4], session_id="other-sid")
            ep2 = int(eng.__dict__.get("_sched_cache_epoch", 0))
            self.assertGreater(ep2, ep1, "session_leases.cleanup_expired() > 0 must bump _sched_cache_epoch!")

    def test_slot_release_and_orphan_reaper_wake_fair_o1_waiter_without_10s_stall(self):
        import queue as _q

        eng = _make_stub_engine(4)
        eng.gen = 1
        eng.QUARANTINE_S = 2.0
        eng.ORPHAN_SLOT_S = 0.01
        eng._orphan_seen = {}
        eng.slot_q = [_q.Queue() for _ in range(4)]
        eng._send = lambda cmd: None
        eng.slot_live[0] = {"state": "reading", "prompt_tokens": 65536, "prompt_read": 0}
        eng.slot_live[1] = {"state": "reading", "prompt_tokens": 65536, "prompt_read": 0}
        eng.slot_busy[0] = True
        eng.slot_busy[1] = True
        admitted_at: list[float] = []

        with (
            mock.patch.object(server, "BATCH_ADMIT", False),
            mock.patch.object(server, "ADMIT_FIFO", False),
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0),
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
        ):
            cancel_ev = threading.Event()

            def _cold_worker():
                gen = eng._take_control(cancel_ev, plen=65536, new=True, prompt=[7] * 65536)
                got = False
                while True:
                    try:
                        next(gen)
                    except StopIteration as st:
                        got = bool(st.value)
                        break
                if got:
                    admitted_at.append(time.monotonic())
                    eng._release_control()

            th = threading.Thread(target=_cold_worker, daemon=True)
            th.start()
            time.sleep(0.08)
            self.assertEqual(admitted_at, [], "cold waiter should be blocked while cold_active == 2")

            # Simulate client cancel/disconnect during reading: live_slots[0] = None + _release_slot_when_done -> BDONE
            t_rel = time.monotonic()
            eng.slot_live[0] = None
            eng._release_slot_when_done(0, [1, 2, 3], born=1)
            eng.slot_q[0].put("BDONE 0 0 stop")

            th.join(timeout=2.0)
            self.assertFalse(th.is_alive(), "_release_slot_when_done BDONE failed to wake fair_o1 waiter!")
            self.assertEqual(len(admitted_at), 1)
            self.assertLess(admitted_at[0] - t_rel, 0.35, "lost wakeup on _release_slot_when_done (>350ms)!")

            # Also verify _reap_orphan_slots wakes a blocked fair_o1 waiter cleanly.
            admitted_at.clear()
            eng.slot_live[0] = {"state": "reading", "prompt_tokens": 65536, "prompt_read": 0}
            eng.slot_live[1] = {"state": "reading", "prompt_tokens": 65536, "prompt_read": 0}
            eng.slot_claims.add(1)
            eng.slot_busy[2] = True
            th2 = threading.Thread(target=_cold_worker, daemon=True)
            th2.start()
            time.sleep(0.08)
            self.assertEqual(admitted_at, [])
            with eng.slot_cv:
                eng._reap_orphan_slots()  # records first-seen timestamp
            time.sleep(0.02)
            t_reap = time.monotonic()
            eng.slot_live[0] = None
            with eng.slot_cv:
                freed = eng._reap_orphan_slots()
            self.assertEqual(freed, [2])
            th2.join(timeout=2.0)
            self.assertFalse(th2.is_alive(), "_reap_orphan_slots failed to wake fair_o1 waiter!")
            self.assertEqual(len(admitted_at), 1)
            self.assertLess(admitted_at[0] - t_reap, 0.35, "lost wakeup on _reap_orphan_slots!")

    def test_after_epoch_ineligible_waiter_never_head_of_line_blocks_eligible_waiter(self):
        eng = _make_stub_engine(4)
        eng.ctl_epoch = 10
        order: list[tuple[str, float]] = []

        with (
            mock.patch.object(server, "BATCH_ADMIT", False),
            mock.patch.object(server, "ADMIT_FIFO", False),
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0),
            mock.patch.dict(
                os.environ,
                {
                    "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                    "STRATA_SCHED_FAIR_MAX_COLD": "1",
                    "STRATA_MAX_CONCURRENT_COLD_PREFILLS": "2",
                },
                clear=False,
            ),
        ):
            # Hold ctl briefly while both waiters enqueue:
            #   entry_A is shorter (would normally win HRRN_LREM!) but has after_epoch=10 (ineligible until ctl_epoch > 10)
            #   entry_B is longer but has after_epoch=None (eligible immediately!)
            eng.ctl.acquire()
            c_a = threading.Event()
            c_b = threading.Event()

            def _run(name: str, plen: int, cancel_ev: threading.Event, after_ep):
                gen = eng._take_control(cancel_ev, plen=plen, after_epoch=after_ep, new=True, prompt=[3] * plen)
                got = False
                while True:
                    try:
                        next(gen)
                    except StopIteration as st:
                        got = bool(st.value)
                        break
                if got:
                    order.append((name, time.monotonic()))
                    eng._release_control()

            th_a = threading.Thread(target=_run, args=("A_yielded", 128, c_a, 10), daemon=True)
            th_b = threading.Thread(target=_run, args=("B_eligible", 512, c_b, None), daemon=True)
            th_a.start()
            th_b.start()
            deadline = time.monotonic() + 2.0
            while eng.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(eng.waiting, 2)

            t_go = time.monotonic()
            eng._release_control()

            th_b.join(timeout=2.0)
            th_a.join(timeout=2.0)
            self.assertFalse(th_b.is_alive(), "B_eligible stalled behind after_epoch-ineligible A_yielded!")
            self.assertFalse(th_a.is_alive(), "A_yielded did not wake after B_eligible bumped ctl_epoch!")
            self.assertEqual([x[0] for x in order], ["B_eligible", "A_yielded"])
            self.assertLess(order[0][1] - t_go, 0.35, "B_eligible suffered head-of-line stall!")
            self.assertLess(order[1][1] - t_go, 0.50, "A_yielded did not proceed promptly after ctl_epoch bump!")


if __name__ == "__main__":
    unittest.main()
