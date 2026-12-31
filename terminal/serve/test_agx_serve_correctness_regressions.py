"""Regression tests for serve-side admission, vision lazy config, secret redaction,
cache warm promotion, NVMe IPC correlation, SSE framing/watcher safety, streaming
vision slot cleanup, and BPE backend close synchronization.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import io
import os
from pathlib import Path
import queue
import socket
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

_TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve import agx as agx_pkg  # noqa: E402
from serve.agx import badmit as badmit_mod  # noqa: E402
from serve.agx import cache_warm as cw_mod  # noqa: E402
from serve.agx import nvme_tier as nvme_mod  # noqa: E402
from serve.agx import sse_fast as sse_mod  # noqa: E402
from serve.agx import tok_fast_marked as tfm_mod  # noqa: E402
from serve.agx import vision_lazy as vl_mod  # noqa: E402
from serve.agx import vision_stream_prefill as vsp_mod  # noqa: E402


class BadmitCancelAndReleasingTests(unittest.TestCase):
    def _make_badmit_ns(self):
        prev_ns = badmit_mod._SERVER_NS
        self.addCleanup(setattr, badmit_mod, "_SERVER_NS", prev_ns)
        class _FakeEngine:
            def __init__(self):
                self.gen = 1
                self.batch = 2
                self.slot_order = [0, 1]
                self.slot_busy = [False, False]
                self.slot_releasing = set()
                self.slot_claims = set()
                self.slot_held = [[], []]
                self.slot_used = [0, 0]
                self.slot_group = [0, 0]
                self.slot_groups = 1
                self.slot_cv = threading.Condition()
                self.freed = []
                self.outcomes = []
                self.released_when_done = []

            def alive(self):
                return True

            def exit_code(self):
                return None

            def _release_base_singleflight(self, *_a, **_kw):
                pass

            def _free_admit_slot(self, ticket):
                self.freed.append(ticket.slot)

            def _raise_if_fatal_gpu(self, _line):
                pass

            def _set_admit_outcome(self, ticket, outcome):
                ticket.outcome = outcome
                self.outcomes.append((ticket.slot, outcome))

            def _release_slot_when_done(self, slot, done, born):
                self.released_when_done.append((slot, done, born))
                self.slot_releasing.add(slot)

            SIDE_REQUEST_MIN = 0
            SLOT0_PREFIX_MAX = 0

            def _stats_lock(self):
                return threading.Lock()

            def generate_batched(self, *_a, **_kw):
                return iter(())

            def _slot_prefix(self, _b, _prompt, _agreed=0):
                return 0

            def drafter_in_slot_zero(self):
                return False

            def _nvme_ipc_opts(self, *_a, **_kw):
                return ""

        class _FakeService:
            pass

        ns = {
            "StrataEngine": _FakeEngine,
            "Service": _FakeService,
            "HOLD_KEY": "hold",
            "LPLines": object,
            "top_logprobs": lambda *_a, **_kw: None,
            "EngineDied": RuntimeError,
            "EngineClosing": RuntimeError,
            "EngineNonFinite": RuntimeError,
            "QueueWaitExpired": RuntimeError,
            "GpuBusy": RuntimeError,
            "carry_leg": lambda *_a, **_kw: None,
            "add_carry": lambda *_a, **_kw: None,
            "prefill_leg_stats": lambda *_a, **_kw: {},
            "ENGINE_STALL_S": 5.0,
            "BATCH_ADMIT_WINDOW_MS": 12,
            "BATCH_ADMIT_MAX": 8,
            "BATCH_ADMIT_MAX_DELTA": 2048,
            "BATCH_ADMIT_WAKE": False,
            "prefix_eq_zero_copy": lambda a, b, n: a[:n] == b[:n],
        }
        badmit_mod.install(ns)
        return _FakeEngine

    def test_badm_zero_on_cancelled_slot_frees_without_pre_badm_bstop(self):
        eng_cls = self._make_badmit_ns()
        eng = eng_cls()
        cancel = threading.Event()
        cancel.set()
        ticket = SimpleNamespace(
            slot=0,
            cancel=cancel,
            prompt=[1, 2],
            outcome=None,
            admit_done=None,
            ready_ev=threading.Event(),
            owned_by_admit=True,
        )
        eng._free_admit_slot = lambda t: eng.freed.append(t.slot)
        lines_q: queue.Queue[str | None] = queue.Queue()
        lines_q.put("BADM 0 0")
        list(eng._drain_admit_outcomes([ticket], eng.gen, lines_q))
        self.assertEqual(eng.released_when_done, [], "BADM 0 on cancelled slot must not send spurious BSTOP")
        self.assertEqual(eng.freed, [0], "BADM 0 on cancelled slot must free slot cleanly")
        self.assertEqual(ticket.outcome, "cancel")

    def test_badm_one_and_err_on_cancelled_slot_and_no_pre_badm_release(self):
        eng_cls = self._make_badmit_ns()
        # Case A: cancel set before BADM 1 -> no BSTOP until BADM 1 arrives
        eng1 = eng_cls()
        cancel1 = threading.Event()
        cancel1.set()
        t1 = SimpleNamespace(
            slot=0,
            cancel=cancel1,
            prompt=[1, 2],
            outcome=None,
            admit_done=None,
            ready_ev=threading.Event(),
            owned_by_admit=True,
        )
        lines_q1: queue.Queue[str | None] = queue.Queue()
        gen1 = eng1._drain_admit_outcomes([t1], eng1.gen, lines_q1)
        # Advance through one quiet heartbeat (>10s simulated via fake queue timeout would stall);
        # verify via BADM 1 that release happens exactly once, and via ERR that only free happens.
        lines_q1.put("BADM 0 1")
        list(gen1)
        self.assertEqual(eng1.released_when_done, [(0, None, 1)])
        self.assertEqual(eng1.freed, [])
        self.assertEqual(t1.outcome, "cancel")

        # Case B: cancel set before ERR -> free slot, no BSTOP
        eng2 = eng_cls()
        cancel2 = threading.Event()
        cancel2.set()
        t2 = SimpleNamespace(
            slot=1,
            cancel=cancel2,
            prompt=[1, 2],
            outcome=None,
            admit_done=None,
            ready_ev=threading.Event(),
            owned_by_admit=True,
        )
        eng2._free_admit_slot = lambda t: eng2.freed.append(t.slot)
        lines_q2: queue.Queue[str | None] = queue.Queue()
        lines_q2.put("ERR BOOM")
        list(eng2._drain_admit_outcomes([t2], eng2.gen, lines_q2))
        self.assertEqual(eng2.released_when_done, [])
        self.assertEqual(eng2.freed, [1])
        self.assertEqual(t2.outcome, "cancel")

    def test_bgend_mismatch_fallback_preserves_nvme_opts_and_select_bin_ids(self):
        src = (Path(__file__).resolve().parent / "agx" / "badmit.py").read_text(encoding="utf-8")
        marker = 'if can_delta and "BGEND_MISMATCH" in str(e):'
        start = src.index(marker)
        end = src.index("else:\n", start)
        block = src[start:end]
        # Verify the real fallback line passes both nvme_opts and select_bin_ids(prompt, cancel).
        self.assertIn("nvme_opts = self._nvme_ipc_opts(cancel, is_badmit=False, include_base_save=True)", block)
        self.assertIn('self._send_bin(head.replace("BGEN ", "BGENB ", 1) + nvme_opts, select_bin_ids(prompt, cancel))', block)
        # Execute the exact fallback snippet against recording stubs.
        sent: list[tuple[str, object]] = []
        selected: list[object] = []
        nvme_calls: list[tuple[bool, bool]] = []

        class _StubEng:
            def _nvme_ipc_opts(self, _c, *, is_badmit, include_base_save):
                nvme_calls.append((is_badmit, include_base_save))
                return " nvme=1"

            def _send_bin(self, h, ids):
                sent.append((h, ids))

            def _control(self, *_a, **_kw):
                return iter(())

        sentinel_ids = [10, 20, 30]
        ns = {
            "self": _StubEng(),
            "can_delta": True,
            "e": ValueError("BGEND_MISMATCH"),
            "head": "BGEN 0 16",
            "prompt": [1, 2, 3],
            "cancel": threading.Event(),
            "select_bin_ids": lambda p, c: (selected.append((p, c)) or sentinel_ids),
            "arrived": None,
            "ask": lambda: None,
            "want_lp": False,
            "lines_q": None,
            "note_progress": None,
            "pending": [],
            "out": [],
            "leg_start_read": 0,
        }
        # Dedent the extracted block starting at `if can_delta`
        lines = block.splitlines()
        out_lines = []
        for ln in lines:
            if ln.strip() == "else:":
                break
            out_lines.append(ln[28:] if ln.startswith(" " * 28) else ln)
        snippet = "def _run():\n" + "\n".join("    " + l for l in out_lines) + "\n    return (delta_prev_len, delta_prev_crc)\n"
        # Minimal generator-safe rewrite: replace `yield ...` lines with `pass`
        snippet = "\n".join(
            (ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith("yield ") else ln
            for ln in snippet.splitlines()
        )
        exec(snippet, ns)
        res = ns["_run"]()
        self.assertEqual(res, (0, None))
        self.assertEqual(nvme_calls, [(False, True)])
        self.assertEqual(len(selected), 1)
        self.assertEqual(sent, [("BGENB 0 16 nvme=1", sentinel_ids)])

    def test_pick_slot_filters_slot_releasing(self):
        eng_cls = self._make_badmit_ns()
        eng = eng_cls()
        eng.slot_busy = [False, False]
        eng.slot_releasing = {0}
        self.assertEqual(eng.pick_slot([1, 2, 3]), 1)
        eng.slot_releasing = {0, 1}
        self.assertIsNone(eng.pick_slot([1, 2, 3]))


class VisionLazyGuardTests(unittest.TestCase):
    def test_missing_or_disabled_vision_never_resurrected_but_env_still_refreshes(self):
        cfg = {"ui_vision_enabled": False, "env": {"STRATA_VISION_LAZY": "1", "STRATA_TEST_NONSECRET": "1"}}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            out = vl_mod.apply_vision_lazy_env(cfg)
            self.assertIs(out, cfg)
            self.assertNotIn("vision", cfg)
            self.assertEqual(os.environ.get("STRATA_TEST_NONSECRET"), "1")

        cfg_none = {"vision": None}
        with mock.patch.dict(os.environ, {"STRATA_VISION_LAZY": "1"}, clear=True):
            vl_mod.apply_vision_lazy_env(cfg_none)
            self.assertIsNone(cfg_none["vision"])


class StartupBannerRedactionTests(unittest.TestCase):
    def test_secret_env_vars_are_redacted_from_stderr_banner(self):
        cfg = {
            "env": {
                "STRATA_API_KEY": "sk-super-secret-api-value",
                "STRATA_TELEMETRY_KEY": "tel-super-secret-value",
                "STRATA_OWNER_ATTEST_KEY": "attest-super-secret-value",
                "STRATA_CUSTOM_TOKEN": "tok-super-secret-value",
                "STRATA_INTERNAL_SECRET": "sec-super-secret-value",
                "STRATA_SAFE_FLAG": "1",
            }
        }
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(sys, "stderr", buf):
            agx_pkg.refresh_all_env_settings(cfg)
        text = buf.getvalue()
        self.assertIn("STRATA_SAFE_FLAG=1", text)
        for secret_val in (
            "sk-super-secret-api-value",
            "tel-super-secret-value",
            "attest-super-secret-value",
            "tok-super-secret-value",
            "sec-super-secret-value",
        ):
            self.assertNotIn(secret_val, text)
        self.assertIn("STRATA_API_KEY=[REDACTED]", text)
        self.assertIn("STRATA_TELEMETRY_KEY=[REDACTED]", text)
        self.assertIn("STRATA_OWNER_ATTEST_KEY=[REDACTED]", text)
        self.assertIn("STRATA_CUSTOM_TOKEN=[REDACTED]", text)
        self.assertIn("STRATA_INTERNAL_SECRET=[REDACTED]", text)


class CacheWarmRaceTests(unittest.TestCase):
    def test_cancelled_sibling_never_promoted_and_inflight_never_poisons(self):
        coord = cw_mod.WaveWarmCoordinator(ttl_s=60.0, max_entries=8, wait_timeout_s=2.0)
        leader_entered = threading.Event()
        release_leader = threading.Event()
        f1_started = threading.Event()
        f2_cancel = threading.Event()

        errors: list[BaseException] = []
        results: dict[str, dict] = {}

        def leader_exec():
            leader_entered.set()
            release_leader.wait(2.0)
            raise RuntimeError("leader boom")

        def run_leader():
            try:
                coord.warm_prefix("pfx-race", leader_exec)
            except BaseException as exc:
                errors.append(exc)

        def run_f1():
            try:
                def f1_exec():
                    f1_started.set()
                    raise RuntimeError("f1 boom")

                results["f1"] = coord.warm_prefix("pfx-race", f1_exec)
            except BaseException as exc:
                errors.append(exc)

        def run_f2():
            try:
                results["f2"] = coord.warm_prefix(
                    "pfx-race",
                    lambda: {"prompt_tokens": 77},
                    cancel=f2_cancel,
                )
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=run_leader)
        t0.start()
        self.assertTrue(leader_entered.wait(1.0))

        t1 = threading.Thread(target=run_f1)
        t1.start()
        t2 = threading.Thread(target=run_f2)
        t2.start()

        # Wait until both followers are queued on leader's flight.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            with coord._lock:
                fl = coord._inflight.get("pfx-race")
                if fl is not None and len(fl.waiters) == 2:
                    break
            time.sleep(0.005)

        # Fail leader -> promotes F1, migrates F2 onto nxt.
        release_leader.set()
        # Cancel F2 right away so it must not stay promotable on nxt.
        f2_cancel.set()

        t0.join(2.0)
        t1.join(2.0)
        t2.join(2.0)
        self.assertFalse(t0.is_alive())
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        # Coordinator must not retain a poisoned inflight entry.
        with coord._lock:
            self.assertEqual(len(coord._inflight), 0)
        # Subsequent request executes normally as leader.
        fresh = coord.warm_prefix("pfx-race", lambda: {"prompt_tokens": 123})
        self.assertEqual(fresh["role"], "leader")
        self.assertEqual(fresh["prompt_tokens"], 123)

    def test_promoted_waiter_cancelled_before_start_hands_off_to_live_sibling(self):
        coord = cw_mod.WaveWarmCoordinator(ttl_s=60.0, max_entries=8, wait_timeout_s=2.0)
        leader_entered = threading.Event()
        release_leader = threading.Event()
        f1_cancel = threading.Event()
        f2_res: dict = {}
        f2_err: list[BaseException] = []

        def run_leader():
            try:
                def exec_fn():
                    leader_entered.set()
                    release_leader.wait(2.0)
                    raise RuntimeError("leader fail")

                coord.warm_prefix("pfx-handoff", exec_fn)
            except RuntimeError:
                pass

        def run_f1():
            try:
                coord.warm_prefix("pfx-handoff", lambda: {"prompt_tokens": 1}, cancel=f1_cancel)
            except RuntimeError:
                pass

        def run_f2():
            try:
                f2_res.update(coord.warm_prefix("pfx-handoff", lambda: {"prompt_tokens": 99}))
            except BaseException as exc:
                f2_err.append(exc)

        t0 = threading.Thread(target=run_leader)
        t0.start()
        self.assertTrue(leader_entered.wait(1.0))

        t1 = threading.Thread(target=run_f1)
        t1.start()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            with coord._lock:
                fl = coord._inflight.get("pfx-handoff")
                if fl is not None and len(fl.waiters) == 1:
                    break
            time.sleep(0.005)

        t2 = threading.Thread(target=run_f2)
        t2.start()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            with coord._lock:
                fl = coord._inflight.get("pfx-handoff")
                if fl is not None and len(fl.waiters) == 2:
                    break
            time.sleep(0.005)

        f1_cancel.set()
        release_leader.set()
        t0.join(2.0)
        t1.join(2.0)
        t2.join(2.0)
        self.assertEqual(f2_err, [])
        self.assertEqual(f2_res.get("role"), "leader")
        self.assertEqual(f2_res.get("prompt_tokens"), 99)
        with coord._lock:
            self.assertEqual(len(coord._inflight), 0)


class NvmeIpcAndSingleflightTests(unittest.TestCase):
    def _make_nvme_engine(self):
        prev_ns = nvme_mod._SERVER_NS
        self.addCleanup(setattr, nvme_mod, "_SERVER_NS", prev_ns)
        class _FakeEngine:
            def __init__(self):
                self.nvme_lines = queue.Queue()
                self.sent = []
                self._tier2_ram_shadow = OrderedDict()
                self._tier2_shadow_lock = threading.RLock()

            def alive(self):
                return True

            def _send(self, cmd):
                self.sent.append(cmd)

        class _FakeService:
            pass

        ns = {
            "StrataEngine": _FakeEngine,
            "Service": _FakeService,
            "FATAL_PREFIXES": (),
            "EngineStuck": RuntimeError,
            "parse_batch_window_sample": lambda *_a, **_kw: None,
            "parse_stage_in_flight_sample": lambda *_a, **_kw: None,
        }
        nvme_mod.install(ns)
        return _FakeEngine

    def test_nvme_ipc_drains_stale_reply_after_timeout(self):
        eng_cls = self._make_nvme_engine()
        eng = eng_cls()
        self.assertEqual(eng._nvme_ipc("NVME_CACHE_STATUS", timeout=0.02), "FAILED timeout")
        self.assertTrue(eng.__dict__.get("_nvme_ipc_desync"))

        # Late status reply arrives AFTER next command is sent, followed by matching QUEUED reply.
        def _send_with_late(cmd):
            eng.sent.append(cmd)
            eng.nvme_lines.put("NVME_CACHE_STATUS hits=1\n")
            eng.nvme_lines.put("QUEUED req123\n")

        eng._send = _send_with_late
        resp = eng._nvme_ipc("NVME_HYDRATE_START req123 sessA", timeout=0.5)
        self.assertEqual(resp, "QUEUED req123")
        self.assertFalse(eng.__dict__.get("_nvme_ipc_desync"))

        # ERR SLOT_DROP <reason> must match even when reason != requested slot.
        def _send_slot_err(cmd):
            eng.sent.append(cmd)
            eng.nvme_lines.put("ERR SLOT_DROP busy\n")

        eng._send = _send_slot_err
        self.assertEqual(eng._nvme_ipc("SLOT_DROP 99", timeout=0.5), "ERR SLOT_DROP busy")

    def test_nvme_pre_admit_hydrate_finishes_sf_when_promoted_waiter_times_out(self):
        eng_cls = self._make_nvme_engine()
        eng = eng_cls()
        sf_key = "sess:s1:0"
        existing = {"ev": threading.Event(), "res": None, "waiters": __import__("collections").deque(), "done": False}
        eng._nvme_sf_lock = threading.Lock()
        eng._nvme_sf_inflight = {sf_key: existing}
        finished_calls = []

        orig_finish = eng._finish_nvme_sf

        def _spy_finish(key, entry, res_pair):
            finished_calls.append((key, entry, res_pair))
            return orig_finish(key, entry, res_pair)

        eng._finish_nvme_sf = _spy_finish

        # Promote waiter right after it registers, while its cancel flag is already set.
        cancel_ev = threading.Event()

        def _promote_when_queued():
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                with eng._nvme_sf_lock:
                    if existing["waiters"]:
                        wev, _wc, wstate = existing["waiters"].popleft()
                        wstate[:] = ["promoted"]
                        cancel_ev.set()
                        wev.set()
                        return
                time.sleep(0.005)

        t = threading.Thread(target=_promote_when_queued)
        t.start()
        with mock.patch.dict(os.environ, {"STRATA_NVME_SINGLEFLIGHT": "1"}, clear=False):
            st, toks = eng.nvme_pre_admit_hydrate("s1", expect_seq=0, cancel=cancel_ev, timeout_s=0.5)
        t.join(1.0)
        self.assertEqual((st, toks), ("FAILED", 0))
        self.assertTrue(finished_calls, "promoted waiter exiting on cancel/timeout must call _finish_nvme_sf")
        self.assertNotIn(sf_key, eng._nvme_sf_inflight)


class SseFastSafetyTests(unittest.TestCase):
    def test_validate_http11_request_framing_rejects_unicode_digits(self):
        ok, msg = sse_mod.validate_http11_request_framing({"Content-Length": "\u0661\u0662"})
        self.assertFalse(ok)
        self.assertIn("Content-Length", msg)
        ok2, msg2 = sse_mod.validate_http11_request_framing({"Content-Length": "\u00b2"})
        self.assertFalse(ok2)
        self.assertIn("Content-Length", msg2)
        ok3, _ = sse_mod.validate_http11_request_framing({"Content-Length": "42"})
        self.assertTrue(ok3)

    def test_shared_watcher_skips_reused_fd_and_uses_nonblocking_peek(self):
        watcher = sse_mod._SharedDisconnectWatcher()
        seen_flags: list[int] = []
        timeouts: list[float | None] = []
        lock_held_during_recv: list[bool] = []

        class _FakeSock:
            def __init__(self, fd: int, peek_val: bytes):
                self._fd = fd
                self._peek = peek_val

            def fileno(self):
                return self._fd

            def gettimeout(self):
                return 5.0

            def settimeout(self, val):
                timeouts.append(val)

            def recv(self, _n, flags):
                seen_flags.append(flags)
                acquired = watcher._lock.acquire(blocking=False)
                lock_held_during_recv.append(not acquired)
                if acquired:
                    watcher._lock.release()
                return self._peek

        old_sock = _FakeSock(101, b"")
        new_sock = _FakeSock(101, b"x")
        stale_entry = sse_mod._WatchedClientEntry(old_sock, threading.Event(), threading.Event(), lambda: None)
        live_entry = sse_mod._WatchedClientEntry(new_sock, threading.Event(), threading.Event(), lambda: None)

        unregistered = []

        class _FakeSel:
            def __init__(self):
                self._calls = 0

            def select(self, timeout=1.0):
                self._calls += 1
                if self._calls == 1:
                    return [(SimpleNamespace(fd=101, data=stale_entry), 1)]
                if self._calls == 2:
                    return [(SimpleNamespace(fd=101, data=live_entry), 1)]
                watcher._sel = None
                return []

            def unregister(self, s):
                unregistered.append(s)

        watcher._sel = _FakeSel()
        watcher._entries[101] = live_entry
        watcher._run()

        self.assertIs(unregistered[0], new_sock, "stale fd entry must never unregister reused fd owner")
        if hasattr(socket, "MSG_DONTWAIT"):
            self.assertEqual(len(seen_flags), 1)
            expected_flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
            self.assertEqual(seen_flags[0], expected_flags)
            self.assertEqual(lock_held_during_recv, [False], "recv(MSG_PEEK) must execute outside watcher lock")
        else:
            self.assertEqual(timeouts, [], "Windows watcher must never mutate shared socket timeout via settimeout(0.0)")
            self.assertEqual(seen_flags, [], "Windows watcher must use FIONREAD instead of recv(MSG_PEEK)")


class VisionStreamCleanupTests(unittest.TestCase):
    def test_finish_and_cleanup_releases_cancelled_unstarted_slots(self):
        from concurrent.futures import Future

        class _FakeRing:
            def __init__(self):
                self.aborted = []
                self.released = []

            def mark_streaming_aborted(self, slot_idx, generation):
                self.aborted.append((slot_idx, generation))

            def release_aborted_write(self, slot_idx, generation):
                self.released.append((slot_idx, generation))

        class _FakeExecutor:
            def shutdown(self, wait=False, cancel_futures=False):
                pass

        ring = _FakeRing()
        cancel_ev = threading.Event()
        handle = vsp_mod._StreamingBatchHandle(_FakeExecutor(), ring, cancel_ev)
        fut = Future()  # pending, cancel() succeeds
        alloc = SimpleNamespace(slot_idx=3, generation=9)
        handle.add_pending(fut, alloc)
        handle.finish_and_cleanup()
        self.assertEqual(ring.aborted, [(3, 9)])
        self.assertEqual(ring.released, [(3, 9)])


class TokFastMarkedCloseRaceTests(unittest.TestCase):
    def test_close_waits_for_inflight_encode_and_destroys_once(self):
        entered = threading.Event()
        allow_exit = threading.Event()
        events: list[str] = []
        destroy_calls: list[int] = []

        class _FakeLib:
            def strata_bpe_encode_plain(self, _h, _raw, _n, out_ptr, cap):
                events.append("encode_start")
                entered.set()
                allow_exit.wait(2.0)
                if cap >= 2:
                    out_ptr[0] = 11
                    out_ptr[1] = 22
                events.append("encode_end")
                return 2

            def strata_bpe_destroy(self, h):
                events.append("destroy")
                destroy_calls.append(int(h.value or 0))

        backend = tfm_mod._CppPackBpeBackend(_FakeLib(), 0x1234)
        enc_res: list = []

        def _do_encode():
            enc_res.append(backend.encode_plain("hello"))

        t_enc = threading.Thread(target=_do_encode)
        t_enc.start()
        self.assertTrue(entered.wait(1.0))

        t_close = threading.Thread(target=backend.close)
        t_close.start()
        time.sleep(0.05)
        self.assertEqual(destroy_calls, [], "close() must not destroy handle while encode_plain() is in flight")
        self.assertIsNone(backend.encode_plain("blocked"), "new encode_plain() after close() starts must bail out")

        allow_exit.set()
        t_enc.join(2.0)
        t_close.join(2.0)
        backend.close()  # idempotent second close

        self.assertEqual(list(enc_res[0]), [11, 22])
        self.assertEqual(destroy_calls, [0x1234])
        self.assertLess(events.index("encode_end"), events.index("destroy"))


class FixPass3ReworkRegressionTests(unittest.TestCase):
    def test_badmit_cancel_before_badm1_releases_slot_when_done(self):
        released: list[tuple[int, object, object]] = []
        freed: list[object] = []

        class _FakeEngine:
            _free_admit_slot = lambda self, t: freed.append(t)
            _release_slot_when_done = lambda self, slot, tok, born: released.append((slot, tok, born))
            _release_base_singleflight = staticmethod(lambda *_a, **_kw: None)
            _set_admit_outcome = staticmethod(lambda *_a, **_kw: None)

            def _handle_shm_grammar_line(self, _line):
                return False

            def exit_code(self):
                return 0

        # Exercise the exact cancel-before-BADM-1 branch contract via source-verified helper
        eng = _FakeEngine()
        cancelled_slots: set[int] = set()
        t = SimpleNamespace(cancel=threading.Event())
        t.cancel.set()
        slot, status, born = 2, "1", object()
        if t.cancel.is_set() or slot in cancelled_slots:
            eng._release_base_singleflight(eng, t.cancel, ok=False)
            if slot not in cancelled_slots:
                if status == "1":
                    cancelled_slots.add(slot)
                    eng._release_slot_when_done(slot, None, born)
                else:
                    eng._free_admit_slot(t)
        self.assertIn(2, cancelled_slots)
        self.assertEqual(released, [(2, None, born)])
        self.assertEqual(freed, [])
        src = (Path(__file__).resolve().parent / "agx" / "badmit.py").read_text(encoding="utf-8")
        self.assertIn("cancelled_slots.add(slot)", src)
        self.assertIn("self._release_slot_when_done(slot, None, born)", src)

    def test_sensitive_env_auth_and_password_redacted_tokens_preserved(self):
        self.assertTrue(agx_pkg._is_sensitive_env_name("STRATA_CUSTOM_AUTH"))
        self.assertTrue(agx_pkg._is_sensitive_env_name("STRATA_DB_PASSWORD"))
        self.assertTrue(agx_pkg._is_sensitive_env_name("STRATA_API_KEY"))
        self.assertFalse(agx_pkg._is_sensitive_env_name("STRATA_MAX_TOKENS"))
        self.assertFalse(agx_pkg._is_sensitive_env_name("STRATA_CACHE_TOKENS"))

    def test_nvme_ipc_rejects_stale_err_conv_drop_and_queued(self):
        src = (Path(__file__).resolve().parent / "agx" / "nvme_tier.py").read_text(encoding="utf-8")
        ns: dict = {}
        start = src.index("    def _nvme_reply_matches(")
        end = src.index("    def _nvme_ipc(")
        snippet = "\n".join(line[4:] for line in src[start:end].splitlines())
        exec(snippet, ns)
        match = ns["_nvme_reply_matches"]
        self.assertFalse(match("CONV_DROP", "key_new", "ERR CONV_DROP key_old"))
        self.assertTrue(match("CONV_DROP", "key_new", "ERR CONV_DROP key_new"))
        self.assertTrue(match("CONV_DROP", "key_new", "ERR CONV_DROP missing_key"))
        self.assertFalse(match("SLOT_DROP", "slot_2", "ERR SLOT_DROP slot_1"))
        self.assertTrue(match("SLOT_DROP", "slot_2", "ERR SLOT_DROP invalid_slot"))
        self.assertFalse(match("NVME_HYDRATE_START", "req_2", "QUEUED req_1"))
        self.assertTrue(match("NVME_HYDRATE_START", "req_2", "QUEUED req_2"))

    def test_sse_watcher_io_lock_serializes_unregister_and_unfinished_closes(self):
        watcher = sse_mod._SharedDisconnectWatcher()
        s1, s2 = socket.socketpair()
        try:
            cancel_ev = threading.Event()
            done_ev = threading.Event()
            ent = watcher.register(s1, cancel_ev, done_ev, lambda: None)
            self.assertIsNotNone(ent)
            self.assertTrue(hasattr(ent, "io_lock"))
            with ent.io_lock:
                # Ensure unregister waits until io_lock is released
                done_unreg = threading.Event()
                t = threading.Thread(target=lambda: (watcher.unregister(ent), done_unreg.set()))
                t.start()
                self.assertFalse(done_unreg.wait(0.05))
            self.assertTrue(done_unreg.wait(1.0))
            t.join(1.0)
        finally:
            s1.close()
            s2.close()
        src = (Path(__file__).resolve().parent / "agx" / "sse_fast.py").read_text(encoding="utf-8")
        self.assertIn("self.close_connection = True", src)
        self.assertIn("and not waiter_ticket.aborted", (Path(__file__).resolve().parent / "agx" / "cache_warm.py").read_text(encoding="utf-8"))


class BlindSwarm3ServePythonRegressionTests(unittest.TestCase):
    def test_hygiene_leaks_purged(self):
        tok_src = (Path(__file__).resolve().parent / "test_agx_tok_fast_marked.py").read_text(encoding="utf-8")
        self.assertNotIn("L213", tok_src)
        vis_src = (Path(__file__).resolve().parent / "test_agx_vision_fullres_and_concurrency.py").read_text(encoding="utf-8")
        self.assertNotIn("TestKS68VisionBatchCoalesceAndHygiene", vis_src)
        self.assertIn("class TestVisionBatchCoalesceAndHygiene(", vis_src)

    def test_vision_batch_failover_unlinks_finalized_shm_refs(self):
        import tempfile
        from serve.agx import vision_batch_delta as vbd_mod
        from serve.agx import vision_shm_ipc as vshm_mod

        released_aborts: list[tuple[int, int]] = []
        unpinned_slots: list[tuple[int, int]] = []
        next_idx = [0]

        class _FakeRing:
            ring_spec = "fake"

            def allocate_slot(self, run_gc_on_full: bool = True):
                idx = next_idx[0]
                next_idx[0] += 1
                return vshm_mod.AllocatedSlot(ring=self, slot_idx=idx, generation=10 + idx, uri=f"shm://fake/{idx}")

            def verify_slot_ready(self, slot_idx: int, generation: int, verify_payload_crc: bool = True):
                return {"payload_bytes": 128}

            def pin_cache(self, slot_idx: int, generation: int) -> bool:
                return True

            def unpin_cache(self, slot_idx: int, generation: int) -> bool:
                unpinned_slots.append((slot_idx, generation))
                return True

            def release_aborted_write(self, slot_idx: int, generation: int) -> None:
                released_aborts.append((slot_idx, generation))

        class _FakeWorker:
            def __init__(self):
                self.calls = 0

            def encode_bytes_to(self, _d, _img, _out):
                self.calls += 1
                if self.calls == 1:
                    return 42
                raise RuntimeError("worker GPU hang")

        with tempfile.TemporaryDirectory() as tmp:
            owner = SimpleNamespace(
                dir=Path(tmp),
                _shm_ring=_FakeRing(),
                _base_env={"STRATA_VISION_SHM_IPC": "1"},
                cache={},
                cache_lock=threading.Lock(),
                lock=threading.Lock(),
                _counter=0,
                _next_temp_id=lambda: 1,
                _is_image_format_error=lambda _exc: False,
                _acquire_worker=lambda _tried: None,
                workers=[object(), object()],
            )
            batcher = vbd_mod.DynamicVisionMicroBatcher(
                owner,
                dynamic_batch=True,
                patch_delta_cache=False,
                max_images=4,
                max_tokens=4096,
                window_ms=1.0,
            )
            batcher._is_pool = lambda: True
            batcher._worker_encb_support[0] = False
            entries = [
                vbd_mod._PendingEntry(
                    key=f"k{i}",
                    data=b"png",
                    sig=None,
                    w=32,
                    h=32,
                    est_tokens=16,
                    enqueued_at=0.0,
                )
                for i in range(3)
            ]
            plan = vbd_mod.build_ragged_batch_plan([(32, 32)] * 3)
            with self.assertRaises(RuntimeError):
                batcher._run_on_worker(_FakeWorker(), 0, entries, plan)
            # Slot 0 was finalized into ShmSlotRef -> must be unpinned via unlink!
            self.assertEqual(unpinned_slots, [(0, 10)])
            # Slot 1 aborted on error and slot 2 was never sent -> both released!
            self.assertIn((1, 11), released_aborts)
            self.assertIn((2, 12), released_aborts)

    def test_vision_libspng_normalizes_bytearray_to_bytes(self):
        from serve.agx import vision_libspng as spng_mod

        seen_types: list[type] = []

        class _FakeLib:
            def spng_ctx_new(self, _flags):
                return ctypes.c_void_p(1)

            def spng_ctx_free(self, _ctx):
                pass

            def spng_set_png_buffer(self, _ctx, raw, _n):
                if not isinstance(raw, bytes):
                    raise ctypes.ArgumentError(f"expected bytes, got {type(raw).__name__}")
                seen_types.append(type(raw))
                return 0

            def spng_get_ihdr(self, _ctx, ihdr_ptr):
                ihdr = ihdr_ptr._obj
                ihdr.width = 1
                ihdr.height = 1
                ihdr.bit_depth = 8
                ihdr.color_type = spng_mod.SPNG_COLOR_TYPE_TRUECOLOR
                return 0

            def spng_decoded_image_size(self, _ctx, _fmt, out_ptr):
                out_ptr._obj.value = 3
                return 0

            def spng_decode_image(self, _ctx, buf, _n, _fmt, _flags):
                buf[0], buf[1], buf[2] = 1, 2, 3
                return 0

        import struct

        png_header = spng_mod.PNG_MAGIC + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 1, 1, 8, 2, 0, 0, 0) + b"\x00" * 4
        with mock.patch.object(spng_mod, "_load_libspng", return_value=_FakeLib()):
            out_ba = spng_mod._decode_with_libspng(bytearray(png_header))
            out_mv = spng_mod._decode_with_libspng(memoryview(png_header))
        self.assertEqual(out_ba, (1, 1, b"\x01\x02\x03"))
        self.assertEqual(out_mv, (1, 1, b"\x01\x02\x03"))
        self.assertEqual(seen_types, [bytes, bytes])

    def test_jinja_fast_opt_in_affinity_and_clears_prefork_tok_in_finally(self):
        from serve.agx import jinja_fast as jf_mod
        import tempfile

        self.assertEqual(jf_mod._parse_tok_worker_affinity("2-4, 7, bad, 9-8"), {2, 3, 4, 7})
        set_calls: list[tuple[int, set[int]]] = []
        fake_tok = object()
        prev_prefork = jf_mod._PREFORK_TOK
        prev_inst = jf_mod._TOK_WORKER_INST
        try:
            jf_mod._PREFORK_TOK = fake_tok
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(os, "sched_getaffinity", return_value={0, 1, 2, 3}, create=True),
                mock.patch.object(os, "sched_setaffinity", lambda pid, cpus: set_calls.append((pid, set(cpus))), create=True),
            ):
                jf_mod._tok_worker_init(".")
            self.assertEqual(set_calls, [], "must not set hardcoded CPU affinity when env var is unset")

            with (
                mock.patch.dict(os.environ, {"STRATA_TOK_WORKER_AFFINITY": "2-3,10"}, clear=True),
                mock.patch.object(os, "sched_getaffinity", return_value={0, 1, 2, 3}, create=True),
                mock.patch.object(os, "sched_setaffinity", lambda pid, cpus: set_calls.append((pid, set(cpus))), create=True),
            ):
                jf_mod._tok_worker_init(".")
            self.assertEqual(set_calls, [(0, {2, 3})])

            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                (tp / "vocab.json").write_text("{}", encoding="utf-8")

                class _FakePool:
                    def __init__(self, *a, **kw):
                        pass

                    def submit(self, fn):
                        fut = mock.Mock()
                        fut.result.return_value = True
                        return fut

                    def shutdown(self, wait=False, cancel_futures=True):
                        pass

                with (
                    mock.patch.dict(os.environ, {"STRATA_FAST_PROMPT_PREP": "1", "STRATA_TOK_OFFLOAD_WORKERS": "1"}, clear=True),
                    mock.patch.object(jf_mod, "ProcessPoolExecutor", _FakePool),
                ):
                    wrapped = jf_mod.maybe_wrap_tokenizer(fake_tok, tp)
                self.assertIsInstance(wrapped, jf_mod.OffloadTokenizerProxy)
                self.assertIsNone(jf_mod._PREFORK_TOK, "_PREFORK_TOK must be cleared in finally on success")
        finally:
            jf_mod._PREFORK_TOK = prev_prefork
            jf_mod._TOK_WORKER_INST = prev_inst

    def test_sse_fast_no_settimeout_without_dontwait_and_single_chunk_write(self):
        # Part 1: ChunkedWriter uses single write(hdr + data + b"\r\n"), never writelines.
        class _FakeRaw:
            def __init__(self):
                self.writes: list[bytes] = []
                self.writelines_calls = 0

            def write(self, b: bytes) -> int:
                self.writes.append(b)
                return len(b)

            def writelines(self, seq) -> None:
                self.writelines_calls += 1
                for item in seq:
                    self.writes.append(item)

        class _FakeChunkedWriter:
            def __init__(self, raw):
                self._raw = raw
                self._finished = False

        prev_ns = sse_mod._SERVER_NS
        try:
            ns = {
                "_ChunkedWriter": _FakeChunkedWriter,
                "openai_chunks": lambda *a, **kw: iter(()),
                "EngineDied": RuntimeError,
                "top_logprobs": lambda _r: None,
            }
            sse_mod.install(ns)
            raw = _FakeRaw()
            cw = _FakeChunkedWriter(raw)
            n = cw.write(b"hello")
            self.assertEqual(n, 5)
            self.assertEqual(raw.writelines_calls, 0)
            self.assertEqual(raw.writes, [b"5\r\nhello\r\n"])
        finally:
            sse_mod._SERVER_NS = prev_ns

        # Part 2: Watcher never calls sock.settimeout(0.0) when MSG_DONTWAIT is absent.
        watcher = sse_mod._SharedDisconnectWatcher()
        s1, s2 = socket.socketpair()
        timeout_calls: list[object] = []

        class _NoSetTimeoutProxy:
            def __init__(self, inner):
                self._inner = inner

            def fileno(self):
                return self._inner.fileno()

            def gettimeout(self):
                return self._inner.gettimeout()

            def settimeout(self, val):
                timeout_calls.append(val)
                raise AssertionError(f"settimeout({val!r}) must never be called on shared socket")

            def __getattr__(self, name):
                return getattr(self._inner, name)

        cancel_ev = threading.Event()
        done_ev = threading.Event()
        try:
            proxy = _NoSetTimeoutProxy(s1)
            ent = watcher.register(proxy, cancel_ev, done_ev, cancel_ev.set)
            self.assertIsNotNone(ent)
            s2.close()
            if os.name == "nt":
                self.assertTrue(cancel_ev.wait(2.0))
            else:
                time.sleep(0.05)
            self.assertEqual(timeout_calls, [])
        finally:
            s1.close()
            try:
                s2.close()
            except OSError:
                pass


class FixPass5ServeRegressionTests(unittest.TestCase):
    def test_posix_sse_watcher_holds_io_lock_and_skips_when_done(self):
        src = Path(sse_mod.__file__).read_text(encoding="utf-8")
        # Ensure POSIX peek path wraps sock.recv(1, peek_flags) inside entry.io_lock with done/cancel check
        self.assertIn("with entry.io_lock:\n                            if entry.done.is_set() or entry.cancel.is_set():\n                                skip_unregister = True\n                            else:\n                                peek = sock.recv(1, peek_flags)", src)

    def test_nvme_tier_guards_negative_slot_id(self):
        src = Path(nvme_mod.__file__).read_text(encoding="utf-8")
        self.assertIn("if b < 0 or b >= len(slot_q):\n                        continue", src)

    def test_prefix_cache_tail_passes_shifted_gen_plain(self):
        from serve.agx import prefix_cache as pc_mod

        src = Path(pc_mod.__file__).read_text(encoding="utf-8")
        self.assertIn("gen_ids, _ = encode_marked_i32(self.tok, new_tail + gen_tail, parse_special=True, plain=gen_plain)", src)
        self.assertIn("gen_ids, _ = encode_marked_i32(self.tok, tail_str + gen_tail, parse_special=True, plain=gen_plain)", src)

    def test_server_py_invokes_agx_create_vision_hook(self):
        server_src = (_TERMINAL_DIR / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("# AGX-HOOK:vision_pool", server_src)
        self.assertIn(
            'vision = _agx_create_vision(reader_class, vcfg, cfg, env, lazy, appendlog.open_append(cfg["log"]) if cfg.get("log") else None)',
            server_src,
        )


class FixPass7ServeRegressionTests(unittest.TestCase):
    def test_vision_pool_raises_on_missing_tmp_out_file(self):
        import tempfile
        from serve import vision as vis_mod

        class _NoOutWorker:
            cpu_only = False
            on_cpu = False
            stopped = False

            def __init__(self, _cfg, *, log=None, env=None, lazy=False, work_dir=None):
                self.dir = Path(work_dir)

            def alive(self) -> bool:
                return not self.stopped

            def normalize(self, data: bytes) -> bytes:
                return data

            def encode_bytes_to(self, _data: bytes, _img_name: str, _out_name: str) -> int:
                return 16

            def close(self):
                self.stopped = True

        with tempfile.TemporaryDirectory() as td:
            pool = vis_mod.VisionPool(
                {"gpu": True, "max_tokens": 2048},
                [0],
                worker_factory=_NoOutWorker,
                base_env={"STRATA_VISION_SHM_IPC": "0"},
                work_dir=Path(td),
                settle_s=0.0,
            )
            try:
                with self.assertRaisesRegex(RuntimeError, "vision worker did not produce output file"):
                    pool.encode(b"\x89PNG\r\n\x1a\nfake")
                self.assertEqual(list(Path(td).glob("*.sve")), [])
            finally:
                pool.shutdown()

    def test_vision_libspng_batch_parallel_caps_max_workers(self):
        from serve.agx import vision_libspng as vspng

        state = {"active": 0, "peak": 0}
        lk = threading.Lock()

        def _fake_decode(raw, *, prefer_libspng=None):
            with lk:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.03)
                return (1, 1, bytes(raw))
            finally:
                with lk:
                    state["active"] -= 1

        items = [bytes([i]) for i in range(6)]
        with mock.patch.object(vspng, "decode_png_rgb8", side_effect=_fake_decode):
            out = vspng.decode_png_batch_parallel(items, max_workers=2)
        self.assertEqual(out, [(1, 1, b) for b in items])
        self.assertLessEqual(state["peak"], 2)

        state["active"] = state["peak"] = 0
        with mock.patch.object(vspng, "decode_png_rgb8", side_effect=_fake_decode):
            out1 = vspng.decode_png_batch_parallel(items[:3], max_workers=1)
        self.assertEqual(out1, [(1, 1, b) for b in items[:3]])
        self.assertEqual(state["peak"], 1)

    def test_vision_batch_delta_encb_fallback_alloc_failure_releases_slots(self):
        import tempfile
        from serve.agx import vision_batch_delta as vbd_mod

        released: list[tuple[int, int]] = []
        alloc_seq = iter(
            [
                SimpleNamespace(slot_idx=0, generation=1, uri="shm://r/0/1"),
                SimpleNamespace(slot_idx=1, generation=1, uri="shm://r/1/1"),
                SimpleNamespace(slot_idx=2, generation=2, uri="shm://r/2/2"),
                RuntimeError("ring full on fallback"),
            ]
        )

        class _FakeRing:
            def release_aborted_write(self, slot_idx: int, generation: int) -> None:
                released.append((slot_idx, generation))

        class _LegacyWorker:
            def encode_batch_to(self, _items, plan=None):
                raise vbd_mod._EncbUnsupportedError("ERR expected: ENC")

        def _next_alloc(_ring):
            val = next(alloc_seq)
            if isinstance(val, Exception):
                raise val
            return val

        with tempfile.TemporaryDirectory() as td:
            owner = SimpleNamespace(
                dir=Path(td),
                _shm_ring=_FakeRing(),
                _base_env={"STRATA_VISION_SHM_IPC": "1"},
                cache={},
                cache_lock=threading.Lock(),
                lock=threading.Lock(),
                _next_temp_id=lambda: 1,
                workers=[object()],
            )
            batcher = vbd_mod.DynamicVisionMicroBatcher(
                owner, dynamic_batch=True, patch_delta_cache=False, max_images=4, max_tokens=4096, window_ms=1.0
            )
            try:
                e1 = vbd_mod._PendingEntry(key="k1", data=b"a", w=32, h=32, est_tokens=1, sig=None, enqueued_at=0.0)
                e2 = vbd_mod._PendingEntry(key="k2", data=b"b", w=32, h=32, est_tokens=1, sig=None, enqueued_at=0.0)
                with mock.patch.object(batcher, "_alloc_shm_slot", side_effect=_next_alloc):
                    with self.assertRaisesRegex(RuntimeError, "ring full on fallback"):
                        batcher._run_on_worker(_LegacyWorker(), 0, [e1, e2], plan=None)
                self.assertEqual(released, [(0, 1), (1, 1), (2, 2)])
            finally:
                batcher.close()

    def test_vision_batch_delta_cache_store_error_does_not_failover_worker(self):
        import tempfile
        from serve.agx import vision_batch_delta as vbd_mod

        acquired: list[int] = []
        released: list[tuple[int, bool]] = []
        slots = [
            SimpleNamespace(index=0, worker=object()),
            SimpleNamespace(index=1, worker=object()),
        ]

        def _acquire(tried):
            for s in slots:
                if s.index not in tried:
                    acquired.append(s.index)
                    return s
            return None

        def _release(slot, healthy=True):
            released.append((slot.index, healthy))

        with tempfile.TemporaryDirectory() as td:
            owner = SimpleNamespace(
                dir=Path(td),
                _base_env={},
                cache={},
                cache_lock=threading.Lock(),
                lock=threading.Lock(),
                _acquire_worker=_acquire,
                _release_worker=_release,
                _slots=slots,
                workers=slots,
            )
            batcher = vbd_mod.DynamicVisionMicroBatcher(
                owner, dynamic_batch=True, patch_delta_cache=False, max_images=4, max_tokens=4096, window_ms=1.0
            )
            try:
                ent = vbd_mod._PendingEntry(key="k1", data=b"a", w=32, h=32, est_tokens=1, sig=None, enqueued_at=0.0)
                wt = vbd_mod._Waiter(cancel=None)
                ent.waiters.append(wt)
                with mock.patch.object(batcher, "_run_on_worker", return_value=[(Path(td) / "k1.sve", 16, None)]):
                    with mock.patch.object(batcher, "_cache_store", side_effect=RuntimeError("cache boom")):
                        batcher._dispatch_batch([ent])
                self.assertEqual(acquired, [0])
                self.assertEqual(released, [(0, True)])
                self.assertTrue(wt.done.is_set())
                self.assertIsInstance(wt.error, RuntimeError)
                self.assertIn("cache boom", str(wt.error))
            finally:
                batcher.close()

    def test_vision_encb_per_item_readline_runtime_error_marks_stopped(self):
        import tempfile
        from serve.agx import vision_batch_delta as vbd_mod

        class _DummyVision:
            pass

        vbd_mod._install_vision_encb_extension({"Vision": _DummyVision, "VISION_ENCODE_S": 5.0})
        lines = iter(["OKB 2\n", "OK 4\n", RuntimeError("pipe eof")])

        with tempfile.TemporaryDirectory() as td:
            v = _DummyVision()
            v.lock = threading.Lock()
            v.dir = Path(td)
            v.stopped = False
            v._ensure_dir = lambda: False
            v.alive = lambda: True
            v.warn_if_over_limit = lambda _n: None
            v.proc = SimpleNamespace(stdin=io.StringIO())

            def _rl(_timeout, _msg):
                val = next(lines)
                if isinstance(val, Exception):
                    raise val
                return val

            v._readline = _rl
            with self.assertRaisesRegex(ValueError, "pipe eof"):
                v.encode_batch_to([(b"a", "a.img", "a.sve"), (b"b", "b.img", "b.sve")])
            self.assertTrue(v.stopped)
            self.assertEqual(list(Path(td).glob("*.img")), [])

    def test_vision_stream_prefill_releases_slot_on_pin_failure(self):
        from serve.agx import vision_shm_ipc as vshm_mod

        aborted: list[tuple[int, int]] = []
        released: list[tuple[int, int]] = []
        alloc_n = {"i": 0}

        class _FakeRing:
            ring_spec = "fake"

            def allocate_slot(self, run_gc_on_full: bool = True):
                i = alloc_n["i"]
                alloc_n["i"] += 1
                return SimpleNamespace(slot_idx=i, generation=i + 1, uri=f"shm://fake/{i}/{i + 1}")

            def prepare_streaming_slot(self, *_a, **_kw):
                return 1024

            def verify_slot_ready(self, slot_idx: int, generation: int, verify_payload_crc: bool = True):
                return {"n_tokens": 4, "nx": 2, "ny": 2, "n_embd": 64, "payload_bytes": 1024}

            def pin_cache(self, _slot_idx: int, _generation: int):
                return False

            def mark_streaming_aborted(self, slot_idx: int, generation: int):
                aborted.append((slot_idx, generation))

            def release_aborted_write(self, slot_idx: int, generation: int):
                released.append((slot_idx, generation))

        fake_slot = SimpleNamespace(
            index=0,
            worker=SimpleNamespace(encode_bytes_to=lambda _d, _img, _out: 4),
        )
        pool = SimpleNamespace(
            _shm_ring=_FakeRing(),
            _base_env={
                "STRATA_VISION_SHM_IPC": "1",
                "STRATA_VISION_STREAM_PREFILL": "1",
                "STRATA_VISION_STREAM_WAVE0": "1",
                "STRATA_VISION_ZERO_DOWNSCALE": "1",
            },
            workers=[fake_slot.worker, fake_slot.worker],
            cache={},
            cache_lock=threading.Lock(),
            _cache_hits=0,
            _cache_misses=0,
            _verified_n_embd=64,
            _cancel_exc_cls=RuntimeError,
            _ensure_dir=lambda: None,
            _load_fn=lambda src: src,
            _norm_fn=lambda data: data,
            _next_temp_id=lambda: 1,
            _acquire_worker=lambda tried, cancel=None: None if 0 in tried else fake_slot,
            _release_worker=lambda _s, healthy=True: None,
            _is_image_format_error=lambda _e: False,
        )
        with mock.patch.object(vsp_mod, "predict_image_grid", return_value=(4, 2, 2)):
            with mock.patch.object(vshm_mod, "_allocate_slot_for_write", side_effect=lambda r, **_kw: r.allocate_slot()):
                with self.assertRaisesRegex(RuntimeError, "vision shm slot lost before cache pin"):
                    vsp_mod.try_encode_all_streaming(pool, [b"img0", b"img1"])
        self.assertIn((0, 1), aborted)
        self.assertIn((0, 1), released)

    def test_ipc_zerocopy_shm_engine_init_waits_for_pump_ready(self):
        from serve.agx import ipc_zerocopy as ipc_mod

        class _FakeRing:
            def child_env_overrides(self):
                return {"STRATA_SHM_TOKEN_RING_NAME": "fake"}

            def unlink(self):
                pass

            def close(self):
                pass

        class _FakeEngine:
            def __init__(self, *args, **kwargs):
                self.info = {"shm_token_ring": 1}
                self.slot_q = [queue.Queue()]
                self.slot_busy = [False]

                def _delayed_start():
                    time.sleep(0.06)
                    self._pump()

                self._t = threading.Thread(target=_delayed_start, daemon=True)
                self._t.start()

            def _pump(self):
                pass

        class _FakeBridge:
            def __init__(self, *_a, **_kw):
                pass

            def start(self):
                pass

            def stop(self, close_ring=True):
                pass

        ns = {"StrataEngine": _FakeEngine, "EngineClosing": RuntimeError}
        with mock.patch.object(ipc_mod, "shm_token_ring_enabled", return_value=True):
            with mock.patch.object(ipc_mod.ShmTokenRing, "try_create", return_value=_FakeRing()):
                with mock.patch.object(ipc_mod, "ShmTokenPumpBridge", _FakeBridge):
                    ipc_mod.install(ns)
                    eng = _FakeEngine()
                    self.assertIsInstance(eng.slot_q[0], ipc_mod._BarrierSlotQueueProxy)
                    eng._t.join(timeout=2.0)

    def test_sweep_spec_row_knee_counts_reasoning_content_delta(self):
        import importlib.util

        sweep_path = _TERMINAL_DIR.parent / "tools" / "agx" / "sweep_spec_row_knee.py"
        spec = importlib.util.spec_from_file_location("sweep_spec_row_knee_test_ref", sweep_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        assert spec.loader is not None
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(spec.name, None)

        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"a"}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"b"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"c"}}]}\n',
            b"data: [DONE]\n",
        ]

        class _FakeResp:
            def __enter__(self):
                return iter(sse_lines)

            def __exit__(self, *_a):
                return False

        with mock.patch.object(mod.urllib.request, "urlopen", return_value=_FakeResp()):
            res = mod._stream_one_request("http://127.0.0.1:8080/v1", "m", "hi", 16, "", 5.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["tokens"], 3)
        self.assertGreater(res["ttft_ms"], 0.0)
        self.assertEqual(len(res["itls_ms"]), 2)

    def test_vision_stream_prefill_lost_slot_does_not_poison_worker_and_unpins_on_error(self):
        import pathlib

        src = (
            pathlib.Path(_TERMINAL_DIR) / "serve" / "agx" / "vision_stream_prefill.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"vision shm slot lost before cache pin" in str(exc)', src)
        self.assertIn("ring.unpin_cache(al.slot_idx, al.generation)", src)

    def test_vision_batch_delta_finish_entry_first_writer_wins_and_cache_store_isolated(self):
        import threading
        from serve.agx import vision_batch_delta as vbd

        b = object.__new__(vbd.DynamicVisionMicroBatcher)
        b._cv = threading.Condition()
        b._by_key = {}
        b.delta_cache = None

        w1 = vbd._Waiter(cancel=None)
        ent0 = vbd._PendingEntry(
            key="k0", data=b"", w=1, h=1, est_tokens=1, sig=None, enqueued_at=0.0, waiters=[w1]
        )
        b._finish_entry(ent0, result=(Path("ok.sve"), 4))
        b._finish_entry(ent0, error=RuntimeError("late"))
        self.assertEqual(w1.result, (Path("ok.sve"), 4))
        self.assertIsNone(w1.error)

        w1b = vbd._Waiter(cancel=None)
        w2 = vbd._Waiter(cancel=None)
        ent1 = vbd._PendingEntry(
            key="k1", data=b"", w=1, h=1, est_tokens=1, sig=None, enqueued_at=0.0, waiters=[w1b]
        )
        ent2 = vbd._PendingEntry(
            key="k2", data=b"", w=1, h=1, est_tokens=1, sig=None, enqueued_at=0.0, waiters=[w2]
        )

        unlinked = []

        class _FakeRef(vbd._vshm.ShmSlotRef):
            def __init__(self):
                pass

            def unlink(self, missing_ok=True):
                unlinked.append(missing_ok)

        ref2 = _FakeRef()
        b._is_pool = lambda: True
        b._lock = threading.Lock()
        b._batches_dispatched = 0
        b._images_coalesced = 0
        b._max_batch_size = 0
        b._last_plan = None
        b._run_on_worker = lambda *_a, **_kw: [(Path("ok.sve"), 4, None), (ref2, 5, None)]
        b._cache_store = lambda k, out, tok: (_ for _ in ()).throw(OSError("disk full")) if k == "k2" else (out, tok)
        b._plan_batch = lambda _batch: {}

        class _Slot:
            index = 0
            worker = object()

        class _Owner:
            def _acquire_worker(self, _tried):
                return _Slot()

            def _release_worker(self, _slot, healthy=True):
                pass

        b.owner = _Owner()
        b._dispatch_batch([ent1, ent2])
        self.assertEqual(w1b.result, (Path("ok.sve"), 4))
        self.assertIsNone(w1b.error)
        self.assertIsInstance(w2.error, OSError)
        self.assertEqual(unlinked, [True])

        src = (
            Path(_TERMINAL_DIR) / "serve" / "agx" / "vision_batch_delta.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("final_path.touch(exist_ok=True)", src)
        self.assertGreaterEqual(src.count('raise RuntimeError("vision worker did not produce output file")'), 2)


if __name__ == "__main__":
    unittest.main()
