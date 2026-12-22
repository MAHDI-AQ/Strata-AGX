"""CPU-only unit tests for idle-lease cohort steal, AdmissionPrepGuard, fast slot metadata,
and headerless HashV2 prehydrate overlap (no GPU, no lab paths)."""
from __future__ import annotations

import array
import collections
import io
import json
import os
import queue
import re
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve.server as server  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.nvme_reaper import (  # noqa: E402
    normalize_nvme_key,
    session_path,
    tokens_prefix64_hash64,
)
from serve.server import (  # noqa: E402
    AdmissionPrepGuard,
    MockEngine,
    Service,
    SessionLeaseRegistry,
    StrataEngine,
    serve,
)
from serve.session_router import (  # noqa: E402
    ResponseLineageStore,
    clear_router_caches,
    record_turn_lineage,
    resolve_and_acquire_session,
)
from serve.test_nvme_persist_reaper_router import (  # noqa: E402
    ByteTokenizer,
    TestNvmePersistAndPreAdmit,
)


class _CaptureStdin:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.flushes = 0
        self.buffer = self

    def write(self, data) -> None:
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.chunks.append(bytes(data))

    def flush(self) -> None:
        self.flushes += 1

    @property
    def text_headers(self) -> list[str]:
        raw = b"".join(self.chunks)
        return [
            m.decode("utf-8", errors="replace")
            for m in re.findall(rb"(?:BADMIT|BGBD|BGENB|BGEND|BGEN|GEN) [^\r\n]+", raw)
        ]


def _make_batch_engine(batch: int = 4) -> StrataEngine:
    eng = StrataEngine.__new__(StrataEngine)
    eng.batch = batch
    eng.TURN_ID = 151644
    eng.SLOT_PREFIX_MIN = 16
    eng.slot_busy = [False] * batch
    eng.slot_held = [[] for _ in range(batch)]
    eng.slot_held_crc = [None] * batch
    eng.slot_held_meta = [None] * batch
    eng.slot_used = [0.0] * batch
    eng.slot_group = [0] * batch
    eng.slot_groups = 1
    eng.slot_order = list(range(batch))
    eng.slot_gs = 0
    eng.mtp_piped = False
    eng.slot_cv = threading.Condition()
    eng._ctl_seq = 0
    eng._pre_admit = 0
    eng.waiting = 0
    eng.admitting = 0
    eng.par_counters = {"queued": 0, "queue_wait_s": 0.0}
    eng.wait_lens = []
    eng.arrivals = collections.deque(maxlen=64)
    eng.ctl_epoch = 0
    eng.ctl = threading.Lock()
    eng._ctl_fifo_q = collections.deque()
    eng._ctl_owner = None
    eng._admit_tickets = []
    eng.slot_claims = set()
    eng.slot_releasing = set()
    eng._orphan_seen = {}
    eng.slot_q = [queue.Queue() for _ in range(batch)]
    eng.slot_live = [None] * batch
    eng.slot_since = [0.0] * batch
    eng.slot_active_sid = [None] * batch
    eng.lines = queue.Queue()
    eng.nvme_lines = queue.Queue()
    eng.proc = SimpleNamespace(stdin=_CaptureStdin(), poll=lambda: None)
    eng.wlock = threading.Lock()
    eng.gen = 1
    eng.ended = False
    eng.starting = False
    eng.closing = False
    eng.log = None
    eng.info = {"slot_cache": 1, "slot_read": 1}
    eng.env = {}
    eng.args = ["--batch", str(batch)]
    eng.split_engine = False
    eng.unloaded = False
    eng.can_stop = True
    eng.can_hold = False
    eng.can_hold_batch = False
    eng.max_context = 131072
    eng.progress = None
    eng.progress_ms = 0
    eng.reused = 0
    eng.last_err = None
    eng.silent_note = None
    eng.last = {}
    eng.alive = lambda: not eng.ended
    eng.exit_code = lambda: 0
    eng.session_leases = SessionLeaseRegistry(default_ttl=600.0)
    return eng


def _exhaust_gen(gen):
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


class TestBadmitIdleLeaseStealAndWireHook(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)
        server._refresh_env_settings()

    def test_flag_off_preserves_strict_lease_no_steal_in_cohort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_batch_engine(batch=4)
            eng.session_leases = SessionLeaseRegistry(default_ttl=600.0, cache_dir=tmp)
            for b in range(4):
                eng._set_slot_held(b, [151644, 10 + b, 20 + b])
                eng.session_leases.acquire(f"idle-{b}", slot=b, held_count=3, token_ids=[151644, 10 + b, 20 + b])

            os.environ.update(
                {
                    "STRATA_BATCH_ADMIT": "1",
                    "STRATA_BATCH_ADMIT_WAKE": "1",
                    "STRATA_STRICT_SESSION_LEASE": "1",
                    "STRATA_BADMIT_STEAL_IDLE_LEASE": "0",
                }
            )
            server._refresh_env_settings()

            t1 = server.AdmitTicket([4, 0.0, True, [151644, 1, 2, 3], threading.Event(), None],
                                    threading.Event(), [151644, 1, 2, 3], 4, "", "new-a", 8, 1)
            t2 = server.AdmitTicket([4, 0.0, True, [151644, 4, 5, 6], threading.Event(), None],
                                    threading.Event(), [151644, 4, 5, 6], 4, "", "new-b", 8, 1)
            eng._admit_tickets = [t1, t2]
            admitted = _exhaust_gen(eng._admit_cohort(t1, 1, eng.lines))
            self.assertFalse(admitted)
            self.assertEqual(t1.outcome, "serial")
            self.assertEqual(t2.outcome, "serial")
            for b in range(4):
                tier, _ = eng.session_leases.get_session_tier(f"idle-{b}")
                self.assertEqual(tier, "vram")

    def test_two_pass_protects_active_affinity_steals_oldest_idle_to_ram_and_emits_base_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_batch_engine(batch=4)
            eng.session_leases = SessionLeaseRegistry(default_ttl=600.0, cache_dir=tmp)
            now = time.time()
            ages = {0: now - 50.0, 1: now - 120.0, 2: now - 500.0, 3: now - 350.0}
            for b in range(4):
                toks = [151644, 100 + b, 200 + b, 300 + b]
                eng._set_slot_held(b, toks)
                sid = "returning-s1" if b == 1 else f"idle-{b}"
                lease = eng.session_leases.acquire(sid, slot=b, held_count=len(toks), token_ids=toks)
                lease["last_accessed"] = ages[b]

            base_key = "ab" * 32
            base_tokens = [151644] + [500 + i for i in range(64)]
            base_crc = zlib.crc32(array.array("i", base_tokens).tobytes()) & 0xFFFFFFFF

            c_new_a = threading.Event()
            c_new_a._strata_session_id = "new-clone-a"
            c_new_a._strata_nvme_key = normalize_nvme_key("new-clone-a")
            c_new_a._strata_base_key = base_key
            c_new_a._strata_base_len = len(base_tokens)
            c_new_a._strata_base_crc32 = base_crc
            c_new_a._strata_nvme_hydrated_tokens = len(base_tokens)
            p_new_a = base_tokens + [901, 902]

            c_ret = threading.Event()
            c_ret._strata_session_id = "returning-s1"
            c_ret._strata_nvme_key = normalize_nvme_key("returning-s1")
            p_ret = [151644, 101, 201, 301, 777, 778]

            c_new_b = threading.Event()
            c_new_b._strata_session_id = "new-cold-b"
            c_new_b._strata_nvme_key = normalize_nvme_key("new-cold-b")
            # Intentionally shares first 4 tokens with slot 0 to prove cross-session slot_held is NOT hijacked!
            p_new_b = [151644, 100, 200, 300, 888]

            # Put new-clone-a BEFORE returning-s1 to prove Pass 1 claims returning-s1's slot 1 before Pass 2 steals!
            t_a = server.AdmitTicket([len(p_new_a), 0.0, True, p_new_a, c_new_a, None],
                                     c_new_a, p_new_a, len(p_new_a), "", "new-clone-a", 16, 1)
            t_ret = server.AdmitTicket([len(p_ret), 0.0, True, p_ret, c_ret, None],
                                       c_ret, p_ret, len(p_ret), "", "returning-s1", 16, 1)
            t_b = server.AdmitTicket([len(p_new_b), 0.0, True, p_new_b, c_new_b, None],
                                     c_new_b, p_new_b, len(p_new_b), "", "new-cold-b", 16, 1)
            eng._admit_tickets = [t_a, t_ret, t_b]

            # Queue BADM outcomes for slots 1 (returning), 2 (oldest stolen), 3 (second-oldest stolen)
            for s in (1, 2, 3):
                eng.lines.put(f"DONE 2 1 1.0 0.0 stop 0")
                eng.lines.put(f"BADM {s} 1")

            os.environ.update(
                {
                    "STRATA_BATCH_ADMIT": "1",
                    "STRATA_BATCH_ADMIT_WAKE": "1",
                    "STRATA_BATCH_ADMIT_WINDOW_MS": "0",
                    "STRATA_STRICT_SESSION_LEASE": "1",
                    "STRATA_BADMIT_STEAL_IDLE_LEASE": "1",
                    "STRATA_NVME_PERSIST": "1",
                    "STRATA_BASE_CLONE_DIRECT": "1",
                }
            )
            server._refresh_env_settings()

            admitted = _exhaust_gen(eng._admit_cohort(t_a, 1, eng.lines))
            self.assertTrue(admitted)
            self.assertEqual(t_ret.slot, 1)
            self.assertEqual(t_ret.pfx, 4)
            self.assertEqual(t_a.slot, 2)  # Oldest idle lease (-500s)
            self.assertEqual(t_a.pfx, len(base_tokens))
            self.assertEqual(t_b.slot, 3)  # Second-oldest idle lease (-350s)
            self.assertEqual(t_b.pfx, 0)   # Stolen slot must NOT inherit foreign session's VRAM pfx!

            # Displaced idle-2 and idle-3 demoted to Tier-2 RAM; newer idle-0 stays in Tier-1 VRAM!
            self.assertEqual(eng.session_leases.get_session_tier("idle-2")[0], "ram")
            self.assertEqual(eng.session_leases.get_session_tier("idle-3")[0], "ram")
            self.assertEqual(eng.session_leases.get_session_tier("idle-0")[0], "vram")
            self.assertEqual(eng.session_leases.get_session_tier("returning-s1")[0], "vram")

            headers = eng.proc.stdin.text_headers
            bgbd_a = [h for h in headers if h.startswith("BGBD 2 ")][0]
            bgbd_b = [h for h in headers if h.startswith("BGBD 3 ")][0]
            self.assertIn(f"base_key={base_key}", bgbd_a)
            self.assertNotIn("base_key=", bgbd_b)

            # When STRATA_BASE_CLONE_DIRECT=0, base_key= must be omitted (byte-identical wire path)
            with mock.patch.dict(os.environ, {"STRATA_BASE_CLONE_DIRECT": "0"}):
                opts_off = eng._nvme_ipc_opts(c_new_a, is_badmit=True, include_base_save=False)
                self.assertNotIn("base_key=", opts_off)

    def test_busy_slots_never_stolen_and_overlong_delta_skips_without_demoting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_batch_engine(batch=2)
            eng.session_leases = SessionLeaseRegistry(default_ttl=600.0, cache_dir=tmp)
            for b in range(2):
                eng.session_leases.acquire(f"idle-{b}", slot=b, held_count=4, token_ids=[1, 2, 3, 4])

            os.environ.update(
                {
                    "STRATA_BATCH_ADMIT": "1",
                    "STRATA_BATCH_ADMIT_WAKE": "1",
                    "STRATA_BATCH_ADMIT_WINDOW_MS": "0",
                    "STRATA_BATCH_ADMIT_MAX_DELTA": "256",
                    "STRATA_STRICT_SESSION_LEASE": "1",
                    "STRATA_BADMIT_STEAL_IDLE_LEASE": "1",
                }
            )
            server._refresh_env_settings()

            # Case 1: slot 0 is busy -> only 1 slot free, cohort (<2) aborts WITHOUT demoting idle-1!
            eng.slot_busy[0] = True
            t1 = server.AdmitTicket([8, 0.0, True, [10] * 8, threading.Event(), None],
                                    threading.Event(), [10] * 8, 8, "", "s-a", 8, 1)
            t2 = server.AdmitTicket([8, 0.0, True, [20] * 8, threading.Event(), None],
                                    threading.Event(), [20] * 8, 8, "", "s-b", 8, 1)
            eng._admit_tickets = [t1, t2]
            self.assertFalse(_exhaust_gen(eng._admit_cohort(t1, 1, eng.lines)))
            self.assertEqual(eng.session_leases.get_session_tier("idle-1")[0], "vram")

            # Case 2: both slots !slot_busy, but t_long exceeds BATCH_ADMIT_MAX_DELTA after pick_slot -> no demote!
            eng.slot_busy[0] = False
            overlong = [99] * 300
            t_short = server.AdmitTicket([8, 0.0, True, [10] * 8, threading.Event(), None],
                                         threading.Event(), [10] * 8, 8, "", "s-short", 8, 1)
            t_long = server.AdmitTicket([8, 0.0, True, overlong, threading.Event(), None],
                                        threading.Event(), overlong, 8, "", "s-long", 8, 1)
            eng._admit_tickets = [t_short, t_long]
            self.assertFalse(_exhaust_gen(eng._admit_cohort(t_short, 1, eng.lines)))
            self.assertEqual(t_long.outcome, "serial")
            self.assertEqual(eng.session_leases.get_session_tier("idle-0")[0], "vram")
            self.assertEqual(eng.session_leases.get_session_tier("idle-1")[0], "vram")

    def test_per_slot_err_drains_all_badm_and_clears_reused_cancel_ticket(self) -> None:
        eng = _make_batch_engine(batch=3)
        os.environ.update(
            {
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_WINDOW_MS": "0",
                "STRATA_BADMIT_STEAL_IDLE_LEASE": "1",
                "STRATA_NVME_PERSIST": "1",
                "STRATA_BASE_CLONE_DIRECT": "1",
            }
        )
        server._refresh_env_settings()

        c0, c1, c2 = threading.Event(), threading.Event(), threading.Event()
        c1._strata_base_key = "cd" * 32
        c1._strata_base_len = 0
        c1._strata_nvme_hydrated_tokens = 0

        t0 = server.AdmitTicket([4, 0.0, True, [1, 2, 3, 4], c0, None], c0, [1, 2, 3, 4], 4, "", "s0", 8, 1)
        t1 = server.AdmitTicket([4, 0.0, True, [5, 6, 7, 8], c1, None], c1, [5, 6, 7, 8], 4, "", "s1", 8, 1)
        t2 = server.AdmitTicket([4, 0.0, True, [9, 10, 11, 12], c2, None], c2, [9, 10, 11, 12], 4, "", "s2", 8, 1)
        eng._admit_tickets = [t0, t1, t2]

        # Slot 0 succeeds; Slot 1 hits ERR BGEND_MISMATCH + BADM 1 0 -> cold retry -> BADM 1 1; Slot 2 hits ERR BADMIT_SLOT + BADM 2 0
        eng.lines.put("DONE 4 1 1.0 0.0 stop 0")
        eng.lines.put("BADM 0 1")
        eng.lines.put("ERR BGEND_MISMATCH 1")
        eng.lines.put("BADM 1 0")
        eng.lines.put("ERR BADMIT_SLOT 2 bad max_new")
        eng.lines.put("BADM 2 0")
        eng.lines.put("DONE 4 1 1.0 0.0 stop 0")
        eng.lines.put("BADM 1 1")

        self.assertTrue(_exhaust_gen(eng._admit_cohort(t0, 1, eng.lines)))
        self.assertEqual(t0.outcome, "cohort")
        self.assertEqual(t1.outcome, "cohort")
        self.assertEqual(t2.outcome, "serial")
        self.assertFalse(eng.slot_busy[2])
        self.assertNotIn(2, eng.slot_claims)
        self.assertTrue(eng.lines.empty())

        # Reusing c0 on a later leg of _take_control must clear any stale _strata_admit_ticket
        c0._strata_admit_ticket = t0
        eng.arrivals.clear()
        self.assertTrue(_exhaust_gen(eng._take_control(c0, 4, new=True, prompt=[1, 2, 3, 4])))
        self.assertIsNone(getattr(c0, "_strata_admit_ticket", None))
        eng._release_control()


class TestAdmissionPrepGuardAndPrepWindow(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)
        server._refresh_env_settings()

    def test_c1_lone_turn_with_prep_guard_takes_zero_wait_fast_path(self) -> None:
        eng = _make_batch_engine(batch=4)
        svc = Service.__new__(Service)
        svc.engine = eng

        os.environ.update(
            {
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "80",
            }
        )
        server._refresh_env_settings()

        cancel = threading.Event()
        cohort_calls: list = []

        def spy_cohort(*args, **kwargs):
            if False:
                yield
            cohort_calls.append(1)
            return False

        eng._admit_cohort = spy_cohort  # type: ignore[method-assign]
        t0 = time.monotonic()
        guard = svc.begin_admission_prep(cancel)
        try:
            self.assertEqual(eng._pre_admit, 1)
            with svc.admit_preparing(cancel):
                self.assertEqual(eng._pre_admit, 1)  # No double-increment
            # Still 1 across post-prepare resolve / base_prefix / _pre_admit_nvme!
            self.assertEqual(eng._pre_admit, 1)
            ok = _exhaust_gen(eng._take_control(cancel, 32, new=True, prompt=[1, 2, 3, 4]))
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertTrue(ok)
            self.assertEqual(eng._pre_admit, 0)
            self.assertEqual(cohort_calls, [])
            self.assertLess(elapsed_ms, 20.0)  # Zero-wait fast path, never waits 80 ms!
            eng._release_control()
        finally:
            guard.release()
        self.assertEqual(eng._pre_admit, 0)

    def test_prep_guard_coalesces_peer_past_base_window_and_wakes_immediately_when_ready(self) -> None:
        eng = _make_batch_engine(batch=4)
        svc = Service.__new__(Service)
        svc.engine = eng

        os.environ.update(
            {
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_WINDOW_MS": "8",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "120",
            }
        )
        server._refresh_env_settings()

        eng.lines.put("DONE 4 1 1.0 0.0 stop 0")
        eng.lines.put("BADM 0 1")
        eng.lines.put("DONE 4 1 1.0 0.0 stop 0")
        eng.lines.put("BADM 1 1")

        c1, c2 = threading.Event(), threading.Event()
        g1 = svc.begin_admission_prep(c1)
        g2 = svc.begin_admission_prep(c2)
        self.assertEqual(eng._pre_admit, 2)

        outcomes: dict[str, tuple[bool, float]] = {}

        def run_peer1() -> None:
            s = time.monotonic()
            ok = _exhaust_gen(eng._take_control(c1, 4, new=True, prompt=[10, 11, 12, 13]))
            outcomes["p1"] = (ok, (time.monotonic() - s) * 1000.0)

        def run_peer2() -> None:
            # Simulate 25ms spent in post-prepare session resolve / _pre_admit_nvme (> 8ms base window, < 120ms prep cap)
            time.sleep(0.025)
            s = time.monotonic()
            ok = _exhaust_gen(eng._take_control(c2, 4, new=True, prompt=[20, 21, 22, 23]))
            outcomes["p2"] = (ok, (time.monotonic() - s) * 1000.0)

        try:
            th1 = threading.Thread(target=run_peer1, daemon=True)
            th2 = threading.Thread(target=run_peer2, daemon=True)
            th1.start()
            th2.start()
            th1.join(timeout=2.0)
            th2.join(timeout=2.0)
        finally:
            g1.release()
            g2.release()

        self.assertEqual(eng._pre_admit, 0)
        self.assertTrue(outcomes["p1"][0])
        self.assertTrue(outcomes["p2"][0])
        # Both admitted in ONE BADMIT 2 cohort, and woke right around ~25ms instead of waiting out 120ms!
        self.assertLess(outcomes["p1"][1], 90.0)
        badmit_cmds = [h for h in eng.proc.stdin.text_headers if h.startswith("BADMIT ")]
        self.assertEqual(len(badmit_cmds), 1)
        self.assertTrue(badmit_cmds[0].startswith("BADMIT 2 "))

    def test_prep_guard_exception_and_cancel_cleanup_idempotent(self) -> None:
        eng = _make_batch_engine(batch=2)
        svc = Service.__new__(Service)
        svc.engine = eng
        os.environ.update(
            {
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "80",
            }
        )
        server._refresh_env_settings()

        # 1) Exception inside _pre_admit_nvme during generate_batched cleans up guard
        c_err = threading.Event()
        svc.begin_admission_prep(c_err)
        self.assertEqual(eng._pre_admit, 1)
        with mock.patch.object(eng, "_pre_admit_nvme", side_effect=RuntimeError("nvme boom")):
            with self.assertRaises(RuntimeError):
                _exhaust_gen(eng.generate_batched([1, 2, 3], 4, {}, c_err))
        self.assertEqual(eng._pre_admit, 0)

        # 2) Pre-cancelled request cleans up guard and returns False without leaking ctl or _pre_admit
        c_can = threading.Event()
        c_can.set()
        g_can = svc.begin_admission_prep(c_can)
        self.assertEqual(eng._pre_admit, 1)
        ok = _exhaust_gen(eng._take_control(c_can, 4, new=True, prompt=[1, 2, 3, 4]))
        self.assertFalse(ok)
        self.assertEqual(eng._pre_admit, 0)
        self.assertFalse(g_can.release())  # Idempotent second release
        self.assertEqual(eng._pre_admit, 0)

    def test_sse_broken_pipe_across_all_three_routes_never_leaks_pre_admit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            eng = _make_batch_engine(batch=4)
            eng.max_context = 32768
            eng.tok = tok
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            env_cfg = {
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_WINDOW_MS": "12",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "80",
            }
            with mock.patch.dict(os.environ, env_cfg):
                server._refresh_env_settings()
                HandlerCls = server.make_handler(svc)
                orig_sse = HandlerCls._sse

                def broken_sse(handler_self):
                    # Verify prep_guard IS active when entering _sse()!
                    self.assertGreaterEqual(eng._pre_admit, 1)
                    raise BrokenPipeError("simulated client disconnect during _sse header write")

                HandlerCls._sse = broken_sse
                from http.server import ThreadingHTTPServer
                httpd = ThreadingHTTPServer(("127.0.0.1", 0), HandlerCls)
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    routes_and_bodies = [
                        (
                            "/v1/chat/completions",
                            {"model": "qwen-test", "stream": True, "max_tokens": 16,
                             "messages": [{"role": "user", "content": "hi openai"}]},
                        ),
                        (
                            "/v1/responses",
                            {"model": "qwen-test", "stream": True, "max_output_tokens": 16,
                             "input": "hi responses"},
                        ),
                        (
                            "/v1/messages",
                            {"model": "qwen-test", "stream": True, "max_tokens": 16,
                             "messages": [{"role": "user", "content": "hi anthropic"}]},
                        ),
                    ]
                    for route, payload in routes_and_bodies:
                        req = urllib.request.Request(
                            base + route,
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        try:
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                resp.read()
                        except Exception:
                            pass
                        # Wait briefly for server handler thread finally block to complete
                        deadline = time.monotonic() + 1.0
                        while eng._pre_admit != 0 and time.monotonic() < deadline:
                            time.sleep(0.005)
                        self.assertEqual(eng._pre_admit, 0, f"_pre_admit leaked on {route}!")

                    # Confirm c=1 lone turn STILL takes 0ms fast path afterward!
                    eng.arrivals.clear()
                    c_after = threading.Event()
                    g_after = svc.begin_admission_prep(c_after)
                    t0 = time.monotonic()
                    try:
                        self.assertTrue(_exhaust_gen(eng._take_control(c_after, 8, new=True, prompt=[1, 2, 3])))
                        self.assertLess((time.monotonic() - t0) * 1000.0, 20.0)
                        eng._release_control()
                    finally:
                        g_after.release()
                    self.assertEqual(eng._pre_admit, 0)
                finally:
                    HandlerCls._sse = orig_sse
                    httpd.shutdown()
                    httpd.server_close()
                    svc.lineage_store.close()

    def test_leased_slots_last_accessed_acquires_registry_lock_in_pick_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_batch_engine(batch=2)
            reg = SessionLeaseRegistry(default_ttl=600.0, cache_dir=tmp)
            l0 = reg.acquire("s0", slot=0, held_count=4, token_ids=[1, 2, 3, 4])
            l1 = reg.acquire("s1", slot=1, held_count=4, token_ids=[5, 6, 7, 8])
            l0["last_accessed"] = 500.0
            l1["last_accessed"] = 100.0

            lock_enters = 0
            real_lock = reg.lock

            class _SpyLock:
                def __enter__(self_inner):
                    nonlocal lock_enters
                    lock_enters += 1
                    return real_lock.__enter__()

                def __exit__(self_inner, exc_type, exc, tb):
                    return real_lock.__exit__(exc_type, exc, tb)

            reg.lock = _SpyLock()  # type: ignore[assignment]
            eng.session_leases = reg

            snap = reg.get_leased_slots_last_accessed()
            self.assertEqual(snap, {0: 500.0, 1: 100.0})
            self.assertEqual(lock_enters, 1)

            with mock.patch.dict(
                os.environ,
                {"STRATA_STRICT_SESSION_LEASE": "1", "STRATA_BADMIT_STEAL_IDLE_LEASE": "1"},
            ):
                server._refresh_env_settings()
                before = lock_enters
                chosen_slot = eng.pick_slot([9, 9, 9], session_id="new-s", allow_lease_steal=True, allow_nvme_promote=False)
                self.assertEqual(chosen_slot, 1)
                self.assertGreaterEqual(lock_enters - before, 3)  # cleanup_expired + get_leased_slots + get_leased_slots_last_accessed


class TestSlotHeldFastMetaAndHashV2Prehydrate(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)
        server._refresh_env_settings()
        clear_router_caches()

    def test_slot_held_fast_meta_parity_and_constant_time_uncached_len(self) -> None:
        eng = _make_batch_engine(batch=8)
        turn_id = eng.TURN_ID

        # Build 65,536-token history with an assistant turn boundary near the tail
        prefix_core = [turn_id] + [(i * 7 + 3) % 50000 for i in range(65000)]
        asst_turn_start = len(prefix_core)
        asst_with_think = [turn_id, 777, 888, 999, 1001, 1002]
        held_0 = prefix_core + asst_with_think

        with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "1"}):
            server._refresh_env_settings()
            eng._set_slot_held(0, prefix_core)
            meta0 = eng.slot_held_meta[0]
            self.assertIsNotNone(meta0)
            assert meta0 is not None
            self.assertEqual(meta0[0], len(prefix_core))
            self.assertEqual(meta0[1], tokens_prefix64_hash64(prefix_core))
            self.assertEqual(meta0[3], 0)

            # Incremental append updates last_turn_idx to asst_turn_start in O(delta)
            eng._set_slot_held(0, held_0, prev_len=meta0[0], prev_crc=meta0[2])
            meta1 = eng.slot_held_meta[0]
            assert meta1 is not None
            self.assertEqual(meta1[0], len(held_0))
            self.assertEqual(meta1[1], meta0[1])
            self.assertEqual(meta1[2], zlib.crc32(array.array("i", held_0).tobytes()) & 0xFFFFFFFF)
            self.assertEqual(meta1[3], asst_turn_start)

            # Populate remaining 7 slots with distinct 65K histories
            for b in range(1, 8):
                other = [turn_id, 40000 + b] + [(i * 13 + b) % 50000 for i in range(65534)]
                eng._set_slot_held(b, other)

        # Verify exact parity between flag=0 and flag=1 across 4 prompt shapes:
        p_full_ext = held_0 + [turn_id, 42, 43, 44]
        p_think_rewound = prefix_core + [turn_id, 777, 1002, turn_id, 55, 56]  # <think>-stripped rewind to asst_turn_start
        p_miss = [turn_id, 99999] + [123] * 500
        p_short = [turn_id, 1, 2]

        for candidate_prompt in (p_full_ext, p_think_rewound, p_miss, p_short):
            with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "0"}):
                ref = eng._estimate_uncached_len(candidate_prompt)
            with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "1"}):
                fast = eng._estimate_uncached_len(candidate_prompt)
            self.assertEqual(fast, ref)

        # Direct mutation fallback + clear invalidation
        eng.slot_held[2] = [turn_id, 9, 8, turn_id, 7]
        with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "1"}):
            self.assertEqual(eng._estimate_uncached_len([turn_id, 9, 8, turn_id, 7, 6]), 1)
            t0 = time.perf_counter()
            for _ in range(100):
                eng._estimate_uncached_len(p_think_rewound)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 80.0)
            eng._set_slot_held(0, [])
            self.assertIsNone(eng.slot_held_meta[0])

    def test_headerless_hash_v2_fires_prehydrate_overlap_and_preserves_tool_lineage(self) -> None:
        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            tools_openai = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_cfg",
                        "description": "Read configuration file",
                        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
                    },
                }
            ]
            tool_reply = (
                "Checking config.</think>\n"
                "<tool_call>\n<function=read_cfg>\n<parameter=name>\napp.toml\n</parameter>\n</function>\n</tool_call>"
            )
            eng = MockEngine(tok, [tool_reply, "All good.</think>\nConfig verified.", "All good.</think>\nDone."])
            eng.batch = 2
            eng.nvme_lines = queue.Queue()
            eng.env = {
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_PREHYDRATE_OVERLAP": "1",
                "STRATA_NVME_HYDRATE_PUSH": "1",
            }

            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            events_order: list[str] = []
            orig_prepare = svc.prepare

            def spy_prepare(*args, **kwargs):
                events_order.append("svc_prepare")
                return orig_prepare(*args, **kwargs)

            svc.prepare = spy_prepare  # type: ignore[method-assign]

            def fake_maybe_spec(cancel, session_id, session_key, reaper=None):
                if session_key:
                    events_order.append(f"prehydrate:{session_key[:8]}")

            eng.nvme_maybe_speculative_hydrate = fake_maybe_spec  # type: ignore[attr-defined]

            env_cfg = {
                "STRATA_SESSION_HASH_V2": "1",
                "STRATA_UNIFIED_SESSION_LEASE": "1",
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_PREHYDRATE_OVERLAP": "1",
                "STRATA_HASH_V2_PREHYDRATE": "1",
            }
            with mock.patch.dict(os.environ, env_cfg):
                server._refresh_env_settings()
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    # Turn 1 (headerless, tool call with JSON string arguments!)
                    req1_body = {
                        "model": "qwen-test",
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": "Sys " + ("x" * 600)},
                            {"role": "user", "content": "Inspect app.toml"},
                        ],
                        "tools": tools_openai,
                        "max_tokens": 128,
                    }
                    r1 = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(req1_body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r1, timeout=10) as resp1:
                        self.assertEqual(resp1.status, 200)
                        out1 = json.loads(resp1.read().decode("utf-8"))
                    asst_wire = out1["choices"][0]["message"]
                    self.assertIsInstance(asst_wire["tool_calls"][0]["function"]["arguments"], str)
                    svc.lineage_store.flush(timeout=2.0)

                    # Turn 2 (headerless, <think>-stripped wire assistant + tool output):
                    # Must resolve HashV2 alias BEFORE svc.prepare() so prehydrate fires BEFORE svc_prepare!
                    events_order.clear()
                    asst_wire_stripped = {k: v for k, v in asst_wire.items() if k != "reasoning_content"}
                    req2_body = {
                        "model": "qwen-test",
                        "stream": False,
                        "messages": req1_body["messages"]
                        + [
                            asst_wire_stripped,
                            {"role": "tool", "tool_call_id": asst_wire["tool_calls"][0]["id"], "content": "port = 8080"},
                        ],
                        "tools": tools_openai,
                        "max_tokens": 128,
                    }
                    r2 = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(req2_body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r2, timeout=10) as resp2:
                        self.assertEqual(resp2.status, 200)

                    self.assertGreaterEqual(len(events_order), 2)
                    self.assertTrue(events_order[0].startswith("prehydrate:"))
                    self.assertEqual(events_order[1], "svc_prepare")

                    # Also verify prompt_tokens=ids O(tail) slice path in resolve_and_acquire_session
                    clear_router_caches()
                    msgs2, tpl_tools2, kw2 = openai_to_messages(req2_body)
                    full_ids2 = orig_prepare(msgs2, tpl_tools2, kw2, 128)[0]
                    with mock.patch("serve.session_router._encode_messages_no_gen_prompt") as m_enc_hist:
                        sres_reused = resolve_and_acquire_session(
                            svc,
                            {},
                            req2_body,
                            "openai",
                            messages=msgs2,
                            tools=tpl_tools2,
                            kwargs=kw2,
                            lineage_store=svc.lineage_store,
                            allow_hash_v2=True,
                            prompt_tokens=full_ids2,
                        )
                        self.assertEqual(sres_reused.source, "hash_v2_alias")
                        self.assertEqual(m_enc_hist.call_count, 0)

                    # Best-effort post-response lease & lineage hooks must never break HTTP 200 on injected errors
                    with mock.patch("serve.server.maybe_acquire_session_lease", side_effect=RuntimeError("lease err")), \
                         mock.patch("serve.server._record_turn_lineage", side_effect=RuntimeError("lineage err")):
                        r3 = urllib.request.Request(
                            base + "/v1/chat/completions",
                            data=json.dumps(req1_body).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(r3, timeout=10) as resp3:
                            self.assertEqual(resp3.status, 200)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    svc.lineage_store.close()

    def test_headerless_hash_v2_cold_restart_prompt_encoder_reuse_and_all_routes_prep_guard(self) -> None:
        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            eng = MockEngine(tok, ["First reply.", "Second reply.", "Resp reply.", "Anth reply."])
            eng.batch = 2
            eng.nvme_lines = queue.Queue()
            eng.env = {
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_PREHYDRATE_OVERLAP": "1",
                "STRATA_NVME_HYDRATE_PUSH": "1",
            }
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            msgs_t1 = [
                {"role": "system", "content": "System root " + ("a" * 600)},
                {"role": "user", "content": "Question one " + ("b" * 600)},
            ]
            msgs_t2 = msgs_t1 + [
                {"role": "assistant", "content": "First reply."},
                {"role": "user", "content": "Follow-up delta"},
            ]
            ids_t1 = svc.encode_prompt(msgs_t1, None, {})

            env_cfg = {
                "STRATA_SESSION_HASH_V2": "1",
                "STRATA_UNIFIED_SESSION_LEASE": "1",
                "STRATA_NVME_PERSIST": "1",
                "STRATA_NVME_PREHYDRATE_OVERLAP": "1",
                "STRATA_HASH_V2_PREHYDRATE": "1",
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "80",
            }
            with mock.patch.dict(os.environ, env_cfg):
                server._refresh_env_settings()
                # Register Turn 1 lineage in SQLite, write mock NVMe v2 checkpoint, then clear RAM router caches!
                sres1 = resolve_and_acquire_session(
                    svc, {}, {"messages": msgs_t1}, "openai",
                    messages=msgs_t1, tools=None, kwargs={},
                    lineage_store=svc.lineage_store, allow_hash_v2=True,
                )
                record_turn_lineage(
                    svc, {}, sres1,
                    messages=msgs_t1, tools=None, kwargs={},
                    prompt_tokens=ids_t1,
                    generated_tokens=tok.encode("First reply."),
                    assistant_message={"role": "assistant", "content": "First reply."},
                    lineage_store=svc.lineage_store,
                )
                svc.lineage_store.flush(timeout=2.0)
                full_t1_ids = svc.encode_prompt(msgs_t2[:3], None, {"add_generation_prompt": False}, store=False)
                TestNvmePersistAndPreAdmit._write_mock_strsess_v2(
                    session_path(tmp, sres1.session_key), full_t1_ids
                )

                # Simulate cold process restart: wipe in-memory router caches AND fresh PromptEncoder
                clear_router_caches()
                if svc.prompts is not None:
                    svc.prompts = type(svc.prompts)(tok, keep=8)

                encode_lengths: list[int] = []
                orig_tok_encode = tok.encode

                def counting_encode(text: str, *a, **kw):
                    encode_lengths.append(len(text))
                    return orig_tok_encode(text, *a, **kw)

                tok.encode = counting_encode  # type: ignore[method-assign]

                # Step 1: Pre-prepare HashV2 resolution hits SQLite alias and stores prefix in svc.prompts
                sres2 = resolve_and_acquire_session(
                    svc, {}, {"messages": msgs_t2}, "openai",
                    messages=msgs_t2, tools=None, kwargs={},
                    lineage_store=svc.lineage_store, allow_hash_v2=True,
                )
                self.assertEqual(sres2.source, "hash_v2_alias")
                self.assertEqual(sres2.session_key, sres1.session_key)
                encode_lengths.clear()

                # Step 2: Subsequent svc.prepare() reuses PromptEncoder prefix and only encodes the short Turn-2 tail!
                ids_t2, _, _ = svc.prepare(msgs_t2, None, {}, 64)
                self.assertGreater(len(ids_t2), 1200)
                self.assertTrue(all(ln < 200 for ln in encode_lengths), f"Expected tail-only encode, got {encode_lengths}")

                # Step 3: Verify /v1/responses and /v1/messages complete cleanly with _pre_admit == 0
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    r_resp = urllib.request.Request(
                        base + "/v1/responses",
                        data=json.dumps({"model": "qwen-test", "input": "Hello responses", "max_output_tokens": 32}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r_resp, timeout=10) as res_r:
                        self.assertEqual(res_r.status, 200)

                    r_anth = urllib.request.Request(
                        base + "/v1/messages",
                        data=json.dumps({"model": "qwen-test", "max_tokens": 32, "messages": [{"role": "user", "content": "Hello anthropic"}]}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r_anth, timeout=10) as res_a:
                        self.assertEqual(res_a.status, 200)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    svc.lineage_store.close()

    def test_openai_hash_v2_with_prehydrate_off_populates_sid_and_nvme_key_across_turns(self) -> None:
        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            eng = MockEngine(tok, ["Turn one answer.", "Turn two answer."])
            eng.batch = 2
            captured_cancels: list[dict[str, object]] = []
            orig_gen = eng.generate

            def spy_generate(ids, max_new, sampling, cancel, *args, **kwargs):
                captured_cancels.append(
                    {
                        "sid": getattr(cancel, "_strata_session_id", None),
                        "nvme_key": getattr(cancel, "_strata_nvme_key", None),
                        "expected_seq": getattr(cancel, "_strata_expected_seq", None),
                        "expected_crc32": getattr(cancel, "_strata_expected_crc32", None),
                        "is_turn1": getattr(cancel, "_strata_is_turn1", None),
                    }
                )
                yield from orig_gen(ids, max_new, sampling, cancel, *args, **kwargs)

            eng.generate = spy_generate  # type: ignore[method-assign]
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            env_cfg = {
                "STRATA_SESSION_HASH_V2": "1",
                "STRATA_UNIFIED_SESSION_LEASE": "1",
                "STRATA_NVME_PERSIST": "1",
                "STRATA_HASH_V2_PREHYDRATE": "0",
            }
            with mock.patch.dict(os.environ, env_cfg):
                server._refresh_env_settings()
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    t1_msgs = [
                        {"role": "system", "content": "You are concise."},
                        {"role": "user", "content": "Hello turn 1"},
                    ]
                    r1 = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps({"model": "qwen-test", "stream": False, "messages": t1_msgs, "max_tokens": 32}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r1, timeout=10) as resp1:
                        self.assertEqual(resp1.status, 200)
                        out1 = json.loads(resp1.read().decode("utf-8"))
                    svc.lineage_store.flush(timeout=2.0)

                    self.assertEqual(len(captured_cancels), 1)
                    c1 = captured_cancels[0]
                    self.assertTrue(isinstance(c1["sid"], str) and str(c1["sid"]).startswith("v2-"))
                    self.assertTrue(isinstance(c1["nvme_key"], str) and len(str(c1["nvme_key"])) == 64)
                    self.assertTrue(bool(c1["is_turn1"]))

                    t2_msgs = t1_msgs + [
                        out1["choices"][0]["message"],
                        {"role": "user", "content": "Hello turn 2"},
                    ]
                    r2 = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps({"model": "qwen-test", "stream": False, "messages": t2_msgs, "max_tokens": 32}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r2, timeout=10) as resp2:
                        self.assertEqual(resp2.status, 200)

                    self.assertEqual(len(captured_cancels), 2)
                    c2 = captured_cancels[1]
                    self.assertEqual(c2["sid"], c1["sid"])
                    self.assertEqual(c2["nvme_key"], c1["nvme_key"])
                    self.assertGreater(int(c2["expected_seq"] or 0), 0)
                    self.assertNotEqual(int(c2["expected_crc32"] or 0), 0)
                    self.assertFalse(bool(c2["is_turn1"]))
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    svc.lineage_store.close()

    def test_cohort_admit_done_propagates_cached_tokens_to_leader_and_followers_without_overwrite(self) -> None:
        eng = _make_batch_engine(batch=4)
        os.environ.update(
            {
                "STRATA_BATCH_ADMIT": "1",
                "STRATA_BATCH_ADMIT_WAKE": "1",
                "STRATA_BATCH_ADMIT_WINDOW_MS": "50",
                "STRATA_BATCH_ADMIT_PREP_WINDOW_MS": "80",
                "STRATA_BATCH_ADMIT_MAX_DELTA": "131072",
                "STRATA_BINARY_IPC": "1",
                "STRATA_PARALLEL_SOLO": "0",
            }
        )
        server._refresh_env_settings()

        # Distinct reused token counts per slot; the last BADM intentionally differs from slot 0
        # so any leader self.last clobber would fail immediately.
        reused_by_slot = {0: 65541, 1: 65541, 2: 16389, 3: 32768}
        prompt_len = 65600
        admitted_event = threading.Event()
        cohort_sizes: list[int] = []
        orig_send_batch = eng._send_batch_admit

        def fake_send_batch(records):
            cohort_sizes.append(len(records))
            orig_send_batch(records)
            for slot, _head, _ids in records:
                reused = reused_by_slot[slot]
                read_n = prompt_len - reused
                eng.lines.put(
                    f"DONE 0 {prompt_len} 95.5 0.0 length 0 0 {reused} 0 0 0 0 0.0 {read_n}"
                )
                eng.lines.put(f"BADM {slot} 1")
                eng.slot_q[slot].put(f"BT {slot} 65")
                eng.slot_q[slot].put(f"BDONE {slot} 1 stop 12.0 0 0 0 0")
            admitted_event.set()

        eng._send_batch_admit = fake_send_batch  # type: ignore[method-assign]

        barrier = threading.Barrier(4)
        results: dict[int, dict] = {}
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            cancel = threading.Event()
            guard = AdmissionPrepGuard(eng)
            guard.enter()
            setattr(cancel, "_strata_prep_guard", guard)
            try:
                prompt = [100 + idx] + [7] * (prompt_len - 1)
                barrier.wait(timeout=5.0)
                tokens = [t for t in eng.generate(prompt, 8, {}, cancel) if t is not None]
                self.assertEqual(tokens, [65])
                results[idx] = {"slot": getattr(cancel, "_strata_slot", None), "last": dict(eng.last)}
            except BaseException as exc:
                errors.append(exc)
            finally:
                guard.release()

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(4)]
        try:
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
                self.assertFalse(th.is_alive(), f"Cohort worker hung; errors={errors}")
        finally:
            eng.ended = True
            with eng.slot_cv:
                eng.slot_cv.notify_all()
        self.assertEqual(cohort_sizes, [4])

        self.assertEqual(errors, [])
        self.assertTrue(admitted_event.is_set())
        self.assertEqual(len(results), 4)
        seen_slots = {results[i]["slot"] for i in range(4)}
        self.assertEqual(seen_slots, {0, 1, 2, 3})
        for i in range(4):
            slot = results[i]["slot"]
            last = results[i]["last"]
            self.assertEqual(last.get("reused"), reused_by_slot[slot])
            self.assertEqual(last.get("prompt_tokens"), prompt_len)
            self.assertEqual(last.get("prompt_read"), prompt_len - reused_by_slot[slot])
            self.assertEqual(last.get("finish"), "stop")

    def test_openai_streaming_include_usage_records_turn_lineage_and_hits_hash_v2_on_turn2(self) -> None:
        clear_router_caches()
        with tempfile.TemporaryDirectory() as tmp:
            tok = ByteTokenizer()
            tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
            eng = MockEngine(tok, ["First thought</think>Streamed turn one reply.", "Second thought</think>Streamed turn two reply."])
            eng.batch = 2
            captured_cancels: list[dict[str, object]] = []
            orig_gen = eng.generate

            def spy_generate(ids, max_new, sampling, cancel, *args, **kwargs):
                captured_cancels.append(
                    {
                        "sid": getattr(cancel, "_strata_session_id", None),
                        "nvme_key": getattr(cancel, "_strata_nvme_key", None),
                        "expected_seq": getattr(cancel, "_strata_expected_seq", None),
                        "expected_crc32": getattr(cancel, "_strata_expected_crc32", None),
                        "is_turn1": getattr(cancel, "_strata_is_turn1", None),
                    }
                )
                yield from orig_gen(ids, max_new, sampling, cancel, *args, **kwargs)

            eng.generate = spy_generate  # type: ignore[method-assign]
            svc = Service(eng, tok, tpl, model_name="qwen-test")
            svc.nvme_reaper.root_dir = tmp
            svc.lineage_store = ResponseLineageStore(root_dir=tmp)

            env_cfg = {
                "STRATA_SESSION_HASH_V2": "1",
                "STRATA_UNIFIED_SESSION_LEASE": "1",
                "STRATA_NVME_PERSIST": "1",
                "STRATA_HASH_V2_PREHYDRATE": "1",
            }
            with mock.patch.dict(os.environ, env_cfg):
                server._refresh_env_settings()
                httpd = serve(svc, port=0)
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                try:
                    t1_msgs = [
                        {"role": "system", "content": "You are concise."},
                        {"role": "user", "content": "Hello streaming include_usage turn 1"},
                    ]
                    r1 = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "qwen-test",
                                "stream": True,
                                "stream_options": {"include_usage": True},
                                "messages": t1_msgs,
                                "max_tokens": 64,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    sse_chunks = []
                    assembled = []
                    with urllib.request.urlopen(r1, timeout=10) as resp1:
                        self.assertEqual(resp1.status, 200)
                        raw_sse = resp1.read().decode("utf-8")
                    for line in raw_sse.splitlines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            obj = json.loads(line[6:])
                            sse_chunks.append(obj)
                            choices = obj.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                if delta.get("content"):
                                    assembled.append(delta["content"])
                    # Verify split_usage still emitted trailing choices=[] usage chunk
                    self.assertTrue(any(c.get("choices") == [] and c.get("usage") is not None for c in sse_chunks))
                    self.assertEqual("".join(assembled), "Streamed turn one reply.")
                    svc.lineage_store.flush(timeout=2.0)

                    self.assertEqual(len(captured_cancels), 1)
                    c1 = captured_cancels[0]
                    self.assertTrue(isinstance(c1["sid"], str) and str(c1["sid"]).startswith("v2-"))
                    self.assertTrue(bool(c1["is_turn1"]))

                    t2_msgs = t1_msgs + [
                        {"role": "assistant", "content": "".join(assembled)},
                        {"role": "user", "content": "Hello streaming include_usage turn 2"},
                    ]
                    r2 = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "qwen-test",
                                "stream": True,
                                "stream_options": {"include_usage": True},
                                "messages": t2_msgs,
                                "max_tokens": 64,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r2, timeout=10) as resp2:
                        self.assertEqual(resp2.status, 200)
                        _ = resp2.read()

                    self.assertEqual(len(captured_cancels), 2)
                    c2 = captured_cancels[1]
                    self.assertEqual(c2["sid"], c1["sid"])
                    self.assertEqual(c2["nvme_key"], c1["nvme_key"])
                    self.assertGreater(int(c2["expected_seq"] or 0), 0)
                    self.assertNotEqual(int(c2["expected_crc32"] or 0), 0)
                    self.assertFalse(bool(c2["is_turn1"]))
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    svc.lineage_store.close()


if __name__ == "__main__":
    unittest.main()

