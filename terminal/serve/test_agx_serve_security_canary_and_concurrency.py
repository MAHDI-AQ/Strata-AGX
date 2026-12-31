# -*- coding: utf-8 -*-
"""Targeted regression & concurrency stress tests for serving security, canary, badmit, cache, router & vision fixes."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
import http.client
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
import urllib.error
import urllib.request
import zlib

_TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

from serve import frontend, server  # noqa: E402
from serve.agx import (  # noqa: E402
    badmit,
    cache_warm,
    chbl_router,
    frontend_parser_patch,
    gil_perf,
    gpustack_chbl_asgi,
    ipc_zerocopy,
    jinja_fast,
    nvme_tier,
    prefix_cache,
    sse_fast,
    vision_batch_delta,
    vision_libspng,
    vision_shm_ipc,
    vram_canary_idle,
)


def _run_asgi(mw, method: str, path: str, headers: dict[str, str], body: dict | None = None):
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "path": path,
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()],
        "state": {},
    }
    sent_body = False
    captured = {"status": 0, "headers": {}, "body": bytearray()}

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start":
            captured["status"] = msg["status"]
            captured["headers"] = {
                k.decode("latin-1").lower(): v.decode("latin-1") for k, v in (msg.get("headers") or ())
            }
        elif msg["type"] == "http.response.body":
            captured["body"].extend(msg.get("body") or b"")

    asyncio.run(mw(scope, receive, send))
    parsed = json.loads(captured["body"].decode("utf-8")) if captured["body"] else {}
    return captured["status"], captured["headers"], parsed


class TestVramCanaryRealEventParsing(unittest.TestCase):
    def test_default_service_runner_parses_real_frontend_event_tuples(self) -> None:
        ev_cls = frontend.Event

        class _SvcWithRealEvents:
            def __init__(self, text_out: str) -> None:
                self.status_lock = threading.Lock()
                self.draining = False
                self.admission_reserved = 0
                self.active_cancels = set()
                self.engine = type("_E", (), {"gen": 7, "ended": False, "closing": False})()
                self.started_at = 1
                self._text_out = text_out

            def prepare(self, messages, tools, kw, max_tokens, force=None, req=None, cancel=None):
                return [1, 2, 3], False, max_tokens

            def _run(self, ids, thinking, tools, max_tokens, sampling, cancel):
                yield ("event", ev_cls(kind="reasoning", text="check "))
                yield ("event", ev_cls(kind="content", text=self._text_out))
                yield ("done", {"finish": "stop"})

        svc = _SvcWithRealEvents("1, 1, 2, 3, 5, 8, 13, 21 CHECKSUM-42")
        out = vram_canary_idle._default_service_runner(
            svc, prompt="test", max_tokens=16, seed=42, cancel=threading.Event()
        )
        self.assertEqual(out["content"], "1, 1, 2, 3, 5, 8, 13, 21 CHECKSUM-42")
        self.assertEqual(out["reasoning_content"], "check ")
        self.assertEqual(out["finish_reason"], "stop")

        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "canary.json"
            mon = vram_canary_idle.IdleGoldenCanaryMonitor(
                svc, interval_s=10.0, report_path=str(rep), min_idle_s=0.0
            )
            r0 = mon.run_once(force_idle_check=True)
            self.assertTrue(r0.executed and r0.passed and r0.baseline_captured)
            self.assertNotEqual(
                r0.sha256, vram_canary_idle.canonical_mini_cold_drop_digest("", "", "stop")
            )

            # Corrupt output must actually trigger mismatch (would have been blind if hashing "")
            svc._text_out = "1, 1, 2, 3, 5, 8, 13, 99 CHECKSUM-42"
            r1 = mon.run_once(force_idle_check=True)
            self.assertTrue(r1.executed and not r1.passed)
            self.assertTrue(rep.exists())


class TestPrefixCacheLinearStrip(unittest.TestCase):
    def test_strip_cache_control_deep_nesting_is_linear_not_exponential(self) -> None:
        # 40 levels of nesting would take 2^40 ops under the old 2-pass algorithm.
        leaf: dict = {"text": "hello", "cache_control": {"type": "ephemeral"}}
        root = leaf
        for i in range(40):
            root = {f"lvl_{i}": root, "keep": i}

        t0 = time.monotonic()
        cleaned = prefix_cache._strip_cache_control(root)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.15)
        cur = cleaned
        for i in range(39, -1, -1):
            self.assertEqual(cur["keep"], i)
            cur = cur[f"lvl_{i}"]
        self.assertEqual(cur, {"text": "hello"})

        # Unchanged structure preserves identity (0 copies)
        unchanged = {"a": [{"b": 1}, {"c": [2, 3]}]}
        self.assertIs(prefix_cache._strip_cache_control(unchanged), unchanged)

        # Extreme depth > cap returns without RecursionError
        deep = {"x": 1}
        for _ in range(120):
            deep = {"n": deep}
        res = prefix_cache._strip_cache_control(deep)
        self.assertIsInstance(res, dict)

        # Tuples: strip nested cache_control, preserve tuple type & zero mutation of caller input
        orig_inner = {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}
        tup_in = (orig_inner, {"keep": True})
        tup_out = prefix_cache._strip_cache_control(tup_in)
        self.assertIsInstance(tup_out, tuple)
        self.assertEqual(tup_out, ({"type": "text", "text": "sys"}, {"keep": True}))
        self.assertIn("cache_control", orig_inner)
        unchanged_tup = ({"a": 1}, ("b", 2))
        self.assertIs(prefix_cache._strip_cache_control(unchanged_tup), unchanged_tup)

        # Branching cycles & 40-level diamond DAG must terminate in O(N) (< 0.1s), never 2^40 / 2^64!
        cyc: dict = {"cache_control": {"type": "ephemeral"}, "k": 1}
        cyc["a"] = cyc
        cyc["b"] = cyc
        t_cyc = time.monotonic()
        cyc_out = prefix_cache._strip_cache_control(cyc)
        self.assertLess(time.monotonic() - t_cyc, 0.1)
        self.assertNotIn("cache_control", cyc_out)
        self.assertIn("cache_control", cyc)

        lcyc: list = [{"cache_control": {"type": "ephemeral"}, "v": 1}]
        lcyc.append(lcyc)
        lcyc_out = prefix_cache._strip_cache_control(lcyc)
        self.assertEqual(lcyc_out[0], {"v": 1})

        dag: object = {"text": "shared", "cache_control": {"type": "ephemeral"}}
        for _ in range(40):
            dag = [dag, dag]
        t_dag = time.monotonic()
        dag_out = prefix_cache._strip_cache_control(dag)
        self.assertLess(time.monotonic() - t_dag, 0.1)
        cur_d = dag_out
        for _ in range(40):
            cur_d = cur_d[0]
        self.assertEqual(cur_d, {"text": "shared"})


class TestBadmitEnvAndPromoteUnlock(unittest.TestCase):
    def test_env_first_ignores_empty_and_refresh_isolates_malformed_flag(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_PP4_GROUP_BALANCE": "   ",
                "STRATA_PP4_GROUP_BALANCE": "1",
                "STRATA_BATCH_ADMIT_WINDOW_MS": "not-an-int",
                "STRATA_FAST_BINARY_PREFIX": "1",
                "STRATA_CONTIG_SNAPSHOT_CLONE": "1",
            },
            clear=False,
        ):
            self.assertEqual(badmit._env_first("STRATA_QWEN4_PP4_GROUP_BALANCE", "STRATA_PP4_GROUP_BALANCE"), "1")
            ns: dict = {}
            old_ns = badmit._SERVER_NS
            try:
                badmit._SERVER_NS = ns
                badmit._refresh_env_settings()
                self.assertEqual(ns["BATCH_ADMIT_WINDOW_MS"], 12)
                self.assertTrue(ns["FAST_BINARY_PREFIX"])
                self.assertTrue(ns["CONTIG_SNAPSHOT_CLONE"])
                self.assertTrue(ns["QWEN4_PP4_GROUP_BALANCE"])
            finally:
                badmit._SERVER_NS = old_ns

    def test_pick_slot_unlocks_slot_cv_around_promote_from_nvme_and_reserves_slot_atomically(self) -> None:
        entered_promote = threading.Event()
        release_promote = threading.Event()
        concurrent_acquired = threading.Event()
        other_picked: list[int | None] = []

        class _FakeLeases:
            def cleanup_expired(self) -> bool:
                return False

            def get_slot(self, sid: str):
                return None

            def get_session_tier(self, sid: str):
                return ("nvme", {}) if sid in ("nvme-sess", "nvme-sess-err") else ("not_cached", None)

            def get_leased_slots(self):
                return {}

            def promote_from_nvme(self, sid: str, slot: int, eng) -> bool:
                entered_promote.set()
                release_promote.wait(timeout=5.0)
                if sid == "nvme-sess-err":
                    raise RuntimeError("nvme io failed")
                return True

        class _FakeEng:
            def __init__(self) -> None:
                self.batch = 2
                self.slot_order = [0, 1]
                self.slot_busy = [False, False]
                self.slot_claims: set[int] = set()
                self.slot_held = [[], []]
                self.slot_used = [0.0, 0.0]
                self.slot_groups = 1
                self.slot_group = [0, 0]
                self.slot_cv = threading.Condition()
                self.session_leases = _FakeLeases()
                self.gen = 1

            def _bump_sched_cache_epoch(self, wake: bool = True) -> None:
                pass

            def _slot_agree(self, b: int, prompt: list[int], memo=None) -> int:
                return 0

            def _slot_prefix(self, b: int, prompt: list[int], agreed=None) -> int:
                return 0

            def drafter_in_slot_zero(self) -> bool:
                return False

            SIDE_REQUEST_MIN = 256

            def _pre_admit_inflight_count(self) -> int:
                return 0

            def _inflight_tok_count(self) -> int:
                return 0

            def _vision_inflight_count(self) -> int:
                return 0

        _FakeEng.pick_slot = server.StrataEngine.pick_slot
        eng = _FakeEng()
        picked_main: list[int | None] = []

        def _worker():
            with eng.slot_cv:
                slot = eng.pick_slot([1, 2, 3], session_id="nvme-sess")
                picked_main.append(slot)
                if slot is not None:
                    eng.slot_busy[slot] = True
                    eng.slot_claims.add(slot)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        self.assertTrue(entered_promote.wait(timeout=2.0))

        # While promote_from_nvme is blocked, another thread MUST acquire slot_cv immediately
        # and MUST NOT be handed slot 0 (which is atomically reserved!).
        with eng.slot_cv:
            concurrent_acquired.set()
            self.assertTrue(eng.slot_busy[0])
            self.assertIn(0, eng.slot_claims)
            other_slot = eng.pick_slot([9, 9], session_id="other-sess")
            other_picked.append(other_slot)
        self.assertTrue(concurrent_acquired.is_set())
        self.assertEqual(other_picked, [1])

        release_promote.set()
        th.join(timeout=2.0)
        self.assertEqual(picked_main, [0])
        self.assertTrue(eng.slot_busy[0])

        # Verify rollback on promote_from_nvme exception (0 leaked slots!)
        eng.slot_busy = [False, False]
        eng.slot_claims.clear()
        entered_promote.clear()
        release_promote.set()
        with eng.slot_cv:
            with self.assertRaises(RuntimeError):
                eng.pick_slot([1, 2], session_id="nvme-sess-err")
            self.assertFalse(eng.slot_busy[0])
            self.assertNotIn(0, eng.slot_claims)

        # Verify engine restart (gen bump + new slot_busy/slot_claims + concurrent claim on gen 2)
        # during unlocked promote_from_nvme NEVER clobbers the new generation's live slot!
        entered_restart = threading.Event()
        release_restart = threading.Event()

        def _promote_for_restart(sid: str, slot: int, e) -> bool:
            entered_restart.set()
            release_restart.wait(timeout=5.0)
            return True

        eng.session_leases.promote_from_nvme = _promote_for_restart
        eng.gen = 1
        eng.slot_busy = [False, False]
        eng.slot_claims = set()
        old_busy = eng.slot_busy
        old_claims = eng.slot_claims
        restart_res: list[int | None] = []

        def _worker_restart():
            with eng.slot_cv:
                restart_res.append(eng.pick_slot([1, 2, 3], session_id="nvme-sess"))

        th_r = threading.Thread(target=_worker_restart, daemon=True)
        th_r.start()
        self.assertTrue(entered_restart.wait(timeout=2.0))

        # Simulate real StrataEngine.restart() under slot_cv + Thread B claiming slot 0 on gen 2!
        with eng.slot_cv:
            eng.gen = 2
            eng.slot_busy = [False, False]
            eng.slot_claims = set()
            eng.slot_busy[0] = True
            eng.slot_claims.add(0)
        release_restart.set()
        th_r.join(timeout=2.0)

        self.assertEqual(restart_res, [None])
        # Old gen reservation rolled back cleanly, new gen live slot 0 untouched!
        self.assertFalse(old_busy[0])
        self.assertNotIn(0, old_claims)
        self.assertTrue(eng.slot_busy[0])
        self.assertIn(0, eng.slot_claims)

        # Verify cancel set during unlocked promote_from_nvme returns None, rolls back, and wakes waiters!
        entered_cancel = threading.Event()
        release_cancel = threading.Event()

        def _promote_for_cancel(sid: str, slot: int, e) -> bool:
            entered_cancel.set()
            release_cancel.wait(timeout=5.0)
            return True

        eng.session_leases.promote_from_nvme = _promote_for_cancel
        eng.gen = 3
        eng.slot_busy = [False, False]
        eng.slot_claims = set()
        cancel_ev = threading.Event()
        cancel_res: list[int | None] = []

        def _worker_cancel():
            with eng.slot_cv:
                cancel_res.append(eng.pick_slot([1, 2, 3], session_id="nvme-sess", cancel=cancel_ev))

        th_c = threading.Thread(target=_worker_cancel, daemon=True)
        th_c.start()
        self.assertTrue(entered_cancel.wait(timeout=2.0))
        cancel_ev.set()
        release_cancel.set()
        th_c.join(timeout=2.0)
        self.assertEqual(cancel_res, [None])
        self.assertEqual(eng.slot_busy, [False, False])
        self.assertEqual(eng.slot_claims, set())

    def test_badmit_stale_cand_cancel_toctou_does_not_crash_or_leak_slot(self) -> None:
        # Exercise real `_try_batch_admit_cohort` when a ticket in `cand` is cancelled and removed
        # from `_admit_tickets` right after the waiting `slot_cv` block exits and before the claim
        # `with self.slot_cv:` re-acquires the lock.
        import queue as _queue

        c1, c2 = threading.Event(), threading.Event()
        t1 = badmit.AdmitTicket((1, 0.0, 10, c1), c1, [1, 2, 3], 3, "", "s-live", 16, 1)
        t2 = badmit.AdmitTicket((1, 0.1, 10, c2), c2, [4, 5, 6], 3, "", "s-cancel", 16, 1)

        class _HookedCondition:
            """Intercepts the 2nd `with self.slot_cv:` entry (claim phase) to simulate concurrent cancel."""

            def __init__(self, eng_ref) -> None:
                self._cond = threading.Condition()
                self._eng = eng_ref
                self._entries = 0

            def __enter__(self):
                self._cond.__enter__()
                self._entries += 1
                if self._entries == 2:
                    # Simulate concurrent cancel removing `t2` during the unlock gap!
                    t2.cancel.set()
                    if t2 in self._eng._admit_tickets:
                        self._eng._admit_tickets.remove(t2)
                return self

            def __exit__(self, *a):
                return self._cond.__exit__(*a)

            def wait(self, timeout=None):
                return self._cond.wait(timeout=timeout)

            def notify_all(self):
                return self._cond.notify_all()

            def _is_owned(self):
                return self._cond._is_owned()

            def _release_save(self):
                return self._cond._release_save()

            def _acquire_restore(self, st):
                return self._cond._acquire_restore(st)

        class _FakeBadmitEng:
            def __init__(self) -> None:
                self.batch = 2
                self.slot_order = [0, 1]
                self.slot_busy = [False, False]
                self.slot_claims: set[int] = set()
                self.slot_held = [[], []]
                self.slot_used = [0.0, 0.0]
                self.slot_groups = 1
                self.slot_group = [0, 0]
                self.slot_live = [None, None]
                self.slot_q = [_queue.Queue(), _queue.Queue()]
                self.slot_cv = _HookedCondition(self)
                self._admit_tickets = [t1, t2]
                self.waiting = 0
                self.wait_lens = []
                self.arrivals = []
                self.gen = 1
                self.info = {}
                self.session_leases = None

            def _active_decode_slots(self) -> int:
                return 0

            def _estimate_uncached_len(self, prompt, session_id=None) -> int:
                return len(prompt)

            def _engine_nvme_flag(self, name: str, default: str = "0") -> bool:
                return False

            def _slot_agree(self, b: int, prompt: list[int], memo=None) -> int:
                return 0

            def _slot_prefix(self, b: int, prompt: list[int], agreed=None) -> int:
                return 0

            def drafter_in_slot_zero(self) -> bool:
                return False

            SIDE_REQUEST_MIN = 256

            def _pre_admit_inflight_count(self) -> int:
                return 0

            def _inflight_tok_count(self) -> int:
                return 0

            def _vision_inflight_count(self) -> int:
                return 0

            def _set_admit_outcome(self, ticket, outcome: str) -> None:
                ticket.outcome = outcome
                ticket.ready_ev.set()

            def _schedule_and_wake_next_locked(self) -> None:
                pass

        _FakeBadmitEng.pick_slot = server.StrataEngine.pick_slot
        _FakeBadmitEng._admit_cohort = server.StrataEngine._admit_cohort
        eng = _FakeBadmitEng()
        with mock.patch.dict(os.environ, {"STRATA_BATCH_ADMIT": "1", "STRATA_BATCH_ADMIT_WINDOW_MS": "0"}, clear=False):
            # Must NOT raise ValueError: list.remove(x) and must leave 0 leaked slots!
            gen = eng._admit_cohort(t1, 1, _queue.Queue())
            res = None
            try:
                while True:
                    next(gen)
            except StopIteration as si:
                res = si.value
        self.assertFalse(res)
        self.assertEqual(eng.slot_busy, [False, False])
        self.assertEqual(len(eng.slot_claims), 0)
        self.assertEqual(t1.outcome, "serial")


class TestOrjsonHandlerParityAndNvmeHealthAuth(unittest.TestCase):
    def _make_fake_svc(self, *, api_key: str = "", telemetry_key: str = ""):
        eng = type("_Eng", (), {})()
        eng._tier2_ram_shadow = OrderedDict([("shadow-key-live", {"tokens": [1, 2, 3]})])
        eng._tier2_shadow_lock = threading.RLock()
        eng.get_packed_conveyor_stats = lambda: {"enabled": True, "batches": 3}

        class _Svc:
            model = "qwen4-test"
            family = "qwen4"
            api_keys = {}
            images = None
            allowed_hosts = ["*"]
            any_host = True
            cors_origins = ["*"]
            trusted_origins = []
            host_names = []
            api_monitor = True
            anthropic_think_unasked = False
            mcp = None
            started_at = 1
            draining = True
            admission_reserved = 4

            def __init__(self) -> None:
                self.api_key = api_key
                self.telemetry_key = telemetry_key
                self.status_lock = threading.Lock()
                self.active_cancels = set()
                self.engine = eng
                self.session_leases = nvme_tier.SessionLeaseRegistry(
                    default_ttl=42.0, cache_dir=tempfile.gettempdir(), max_leases=16
                )
                self.session_leases.compat_key = "ck-auth-test"
                self.session_leases.acquire("sess-1", slot=0, held_count=100, session_key="sess-1")
                self.records: list[dict] = []
                self.request_trace = threading.local()

            def reported_ctx(self):
                return 262144

            def has_vision(self):
                return False

            def is_thermal_draining(self):
                return True

            def loaded(self):
                return True

            def _bounded_pretty_json(self, obj):
                return json.dumps(obj, indent=2), False

            def begin_request(self, path, req):
                rec = {"id": "rec123456", "path": path, "req": req, "_clock": time.perf_counter()}
                self.records.append(rec)
                return rec

            def load(self):
                pass

            def with_shared(self, req, _kind):
                return req

            def end_request(self, rec, state="error", error=None):
                if rec is not None:
                    rec["state"] = state

            def reserve_inference(self):
                return True

            def release_inference(self):
                pass

            def drop_embeddings(self):
                pass

        return _Svc()

    def test_orjson_handler_preserves_cors_anthropic_error_charset_and_monitor(self) -> None:
        svc = self._make_fake_svc()
        with mock.patch.dict(os.environ, {"STRATA_ORJSON_HTTP": "1"}, clear=False):
            httpd = server.Server(("127.0.0.1", 0), server.make_handler(svc))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                conn.request(
                    "POST",
                    "/v1/messages",
                    body=b'{"messages": "not-a-list"}',
                    headers={"Content-Type": "application/json", "Origin": "http://localhost:3000"},
                )
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                conn.close()
                self.assertEqual(resp.status, 400)
                self.assertIn("charset=utf-8", hdrs.get("content-type", "").lower())
                self.assertEqual(hdrs.get("access-control-allow-origin"), "*")
                self.assertEqual(hdrs.get("request-id"), "req_rec123456")
                body = json.loads(raw)
                self.assertEqual(body.get("type"), "error")
                self.assertEqual(body.get("request_id"), "req_rec123456")
                self.assertIsInstance(body.get("error"), dict)
                self.assertEqual(len(svc.records), 1)
                self.assertEqual(svc.records[0].get("http_status"), 400)
                self.assertIn("response", svc.records[0])
                self.assertIsInstance(svc.records[0].get("error"), dict)
            finally:
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=2.0)

    def test_nvme_health_preserves_fields_reads_tier2_ram_shadow_and_gates_digest_on_auth(self) -> None:
        svc = self._make_fake_svc(api_key="secret-api-key")
        self.assertEqual(svc.session_leases.default_ttl, 42.0)

        # Concurrency stress on _tier2_ram_shadow + build_health_cache_digest
        stop_ev = threading.Event()
        errors: list[Exception] = []

        def _mutator():
            i = 0
            while not stop_ev.is_set():
                with svc.engine._tier2_shadow_lock:
                    svc.engine._tier2_ram_shadow[f"dyn-{i % 16}"] = {"tokens": [i]}
                    if len(svc.engine._tier2_ram_shadow) > 20:
                        svc.engine._tier2_ram_shadow.popitem(last=False)
                i += 1

        mut_th = threading.Thread(target=_mutator, daemon=True)
        mut_th.start()
        try:
            for _ in range(50):
                dig = server.build_health_cache_digest(svc)
                l2_b = nvme_tier.bloom256_from_hex(dig["cache_tier_digests"]["l2"])
                self.assertIsNotNone(l2_b)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop_ev.set()
            mut_th.join(timeout=2.0)
        self.assertEqual(errors, [])

        # Confirm real `_tier2_ram_shadow` key is in L2 Bloom
        with svc.engine._tier2_shadow_lock:
            svc.engine._tier2_ram_shadow["shadow-key-live"] = {"tokens": [1, 2, 3]}
        dig_now = server.build_health_cache_digest(svc)
        l2_bloom = nvme_tier.bloom256_from_hex(dig_now["cache_tier_digests"]["l2"])
        self.assertTrue(nvme_tier.bloom256_contains(l2_bloom, "shadow-key-live"))

        # Confirm LRU cap and touch() MRU refresh on SessionLeaseRegistry.leases
        reg_lru = nvme_tier.SessionLeaseRegistry(
            default_ttl=60.0, cache_dir=tempfile.gettempdir(), max_leases=16
        )
        for i in range(16):
            reg_lru.acquire(f"lru-{i}", slot=0, held_count=10, session_key=f"lru-{i}")
        # lru-0 is oldest (in RAM after slot-0 displacement); touch() moves it to MRU so lru-1 is evicted instead!
        reg_lru.touch("lru-0")
        reg_lru.acquire("lru-16", slot=0, held_count=10, session_key="lru-16")
        self.assertLessEqual(len(reg_lru.leases), 16)
        self.assertIn("lru-0", reg_lru.leases)
        self.assertNotIn("lru-1", reg_lru.leases)

        # Concurrent lazy init of _tier2_shadow_state must return the exact same (shadow, lock) pair
        fresh_eng = type("_FreshEng", (), {})()
        pairs: list[tuple[object, object]] = []
        pair_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def _init_worker():
            barrier.wait(timeout=2.0)
            st = server.StrataEngine._tier2_shadow_state(fresh_eng)
            with pair_lock:
                pairs.append(st)

        ths = [threading.Thread(target=_init_worker, daemon=True) for _ in range(6)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(timeout=2.0)
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(p[0] is pairs[0][0] and p[1] is pairs[0][1] for p in pairs))

        with mock.patch.dict(os.environ, {"STRATA_HEALTH_CACHE_DIGEST": "1"}, clear=False):
            httpd = server.Server(("127.0.0.1", 0), server.make_handler(svc))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # Unauthenticated /health stays 200 with draining/thermal_drain/inflight/packed_conveyor,
                # but MUST NOT leak cache_digest / evicted_keys / compat_key!
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as r_unauth:
                    b_unauth = json.loads(r_unauth.read().decode("utf-8"))
                self.assertEqual(b_unauth["status"], "ok")
                self.assertTrue(b_unauth["draining"])
                self.assertTrue(b_unauth["thermal_drain"])
                self.assertEqual(b_unauth["inflight"], 4)
                self.assertEqual(b_unauth["packed_conveyor"], {"enabled": True, "batches": 3})
                self.assertNotIn("cache_digest", b_unauth)
                self.assertNotIn("evicted_keys", b_unauth)
                self.assertNotIn("compat_key", b_unauth)

                # Authenticated /health receives full Bloom cache_digest!
                req_auth = urllib.request.Request(
                    f"http://127.0.0.1:{port}/health",
                    headers={"Authorization": "Bearer secret-api-key"},
                )
                with urllib.request.urlopen(req_auth, timeout=5.0) as r_auth:
                    b_auth = json.loads(r_auth.read().decode("utf-8"))
                self.assertEqual(len(b_auth["cache_digest"]), 512)
                self.assertEqual(b_auth["compat_key"], "ck-auth-test")
                self.assertTrue(b_auth["draining"])
                self.assertEqual(b_auth["inflight"], 4)
            finally:
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=2.0)


class TestAsgiHeaderStrippingAndRouterAsync(unittest.TestCase):
    def test_asgi_strips_spoofed_routing_headers_and_enforces_default_deny_auth(self) -> None:
        router = chbl_router.CHBLRouter(
            [
                chbl_router.RouterBackend(
                    node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=3.0
                )
            ]
        )
        seen_headers: list[list[tuple[str, str]]] = []

        async def _app(scope, receive, send):
            _ = await receive()
            seen_headers.append([(k.decode("latin-1").lower(), v.decode("latin-1")) for k, v in scope["headers"]])
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})

        # Default middleware without api_key or auth_fn denies /v1/router/status and /v1/cache/warm
        mw_default = gpustack_chbl_asgi.CHBLASGIMiddleware(_app, router)
        st_s, _, _ = _run_asgi(mw_default, "GET", "/v1/router/status", {})
        st_w, _, _ = _run_asgi(mw_default, "POST", "/v1/cache/warm", {}, {"prompt": "hi"})
        self.assertEqual(st_s, 401)
        self.assertEqual(st_w, 401)

        # Spoofed x-strata-target-url and x-strata-routed-node MUST be stripped before downstream app sees headers!
        st_inf, _, _ = _run_asgi(
            mw_default,
            "POST",
            "/v1/chat/completions",
            {
                "x-strata-target-url": "http://169.254.169.254/latest",
                "x-strata-routed-node": "spoofed-node",
                "x-custom-keep": "yes",
            },
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_inf, 200)
        hdr_list = seen_headers[-1]
        target_urls = [v for k, v in hdr_list if k == "x-strata-target-url"]
        routed_nodes = [v for k, v in hdr_list if k == "x-strata-routed-node"]
        self.assertEqual(target_urls, ["http://127.0.0.1:8096"])
        self.assertEqual(routed_nodes, ["ada-24"])
        self.assertIn(("x-custom-keep", "yes"), hdr_list)

        # Spoofed routing headers MUST also be stripped on non-routed passthrough paths (e.g. GET /v1/models)!
        st_pass, _, _ = _run_asgi(
            mw_default,
            "GET",
            "/v1/models",
            {
                "X-Strata-Target-Url": "http://169.254.169.254/latest",
                "x-strata-routed-node": "spoofed-node",
                "x-strata-failover-from": "spoofed-origin",
                "x-custom-pass": "ok",
            },
        )
        self.assertEqual(st_pass, 200)
        pass_hdrs = seen_headers[-1]
        pass_keys = {k for k, _ in pass_hdrs}
        self.assertNotIn("x-strata-target-url", pass_keys)
        self.assertNotIn("x-strata-routed-node", pass_keys)
        self.assertNotIn("x-strata-failover-from", pass_keys)
        self.assertIn(("x-custom-pass", "ok"), pass_hdrs)

    def test_chbl_router_acquire_async_uses_prefix_digest_and_bounds_warm_prefixes(self) -> None:
        router = chbl_router.CHBLRouter(
            [
                chbl_router.RouterBackend(
                    node_id="ada-24", url="http://127.0.0.1:8096", slots=24, prefill_speed_factor=3.0
                ),
                chbl_router.RouterBackend(
                    node_id="ampere-12", url="http://127.0.0.1:8098", slots=12, prefill_speed_factor=1.0
                ),
            ]
        )
        body = {"messages": [{"role": "system", "content": "shared-async-digest-prefix"}, {"role": "user", "content": "go"}]}
        sk = chbl_router.extract_sticky_routing_key({}, body)
        self.assertTrue(sk.prefix_sha256)

        b_l2 = nvme_tier.bloom256_to_hex(nvme_tier.bloom256_build([sk.prefix_sha256]))
        b_zero = nvme_tier.bloom256_to_hex(bytes(nvme_tier.BLOOM256_BYTES))
        router.update_backend_cache_snapshot(
            "ampere-12",
            {
                "cache_digest": b_l2,
                "cache_tier_digests": {"l1": b_zero, "l2": b_l2, "l3": b_zero},
                "evicted_keys": [],
                "cache_epoch": 5,
            },
        )

        async def _run_concurrent():
            async def _one(idx: int):
                async with await router.acquire_async(
                    headers={"x-session-id": f"new-async-sess-{idx}"},
                    body=body,
                    estimated_tokens=32768,
                ) as lease:
                    return lease.backend.node_id, lease.decision.reason

            return await asyncio.gather(*(_one(i) for i in range(6)))

        results = asyncio.run(_run_concurrent())
        for node_id, reason in results:
            self.assertEqual(node_id, "ampere-12")
            self.assertEqual(reason, "cache_digest_l2")

        # Verify warm_prefixes bound
        backend = router.get_backend("ada-24")
        now = time.monotonic()
        for i in range(chbl_router._MAX_WARM_PREFIXES_PER_BACKEND + 50):
            chbl_router._record_warm_prefix(backend, f"pfx-{i}", now + i * 0.001, ttl_s=600.0)
        self.assertLessEqual(len(backend.warm_prefixes), chbl_router._MAX_WARM_PREFIXES_PER_BACKEND)


class TestMiscServeFixes(unittest.TestCase):
    def test_cache_warm_uses_engine_gen_and_rejects_nonfinite_ttl(self) -> None:
        class _Svc:
            model = "qwen4"
            started_at = 1

            def __init__(self) -> None:
                self.engine = type("_E", (), {"gen": 3})()
                self.calls = 0

            def warm_prefix(self, **_kw):
                self.calls += 1
                return {"prompt_tokens": 128}

        svc = _Svc()
        r1 = cache_warm.execute_service_warm(svc, {"prompt": "hello"})
        r2 = cache_warm.execute_service_warm(svc, {"prompt": "hello"})
        self.assertEqual(svc.calls, 1)
        self.assertTrue(r2["cache_hit"])

        # Engine restart bumps engine.gen -> invalidates cached warm entry!
        svc.engine.gen = 4
        r3 = cache_warm.execute_service_warm(svc, {"prompt": "hello"})
        self.assertEqual(svc.calls, 2)
        self.assertFalse(r3["cache_hit"])

        for bad_ttl in (float("nan"), float("inf"), -5.0):
            with self.assertRaises(ValueError):
                cache_warm.execute_service_warm(svc, {"prompt": "hello", "ttl_s": bad_ttl})

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_CACHE_WARM_WAIT_TIMEOUT_S", None)
            cache_warm._refresh_env_settings({"env": {"STRATA_CACHE_WARM_WAIT_TIMEOUT_S": "25"}})
            self.assertEqual(os.environ.get("STRATA_CACHE_WARM_WAIT_TIMEOUT_S"), "25")

    def test_slot_held_meta_and_crc_require_object_identity_not_just_length(self) -> None:
        eng = type("_Eng", (), {"batch": 2, "TURN_ID": -1, "slot_held": [[], []]})()
        eng._ensure_slot_held_crc = lambda s: server.StrataEngine._ensure_slot_held_crc(eng, s)
        eng._ensure_slot_held_meta = lambda s: server.StrataEngine._ensure_slot_held_meta(eng, s)
        eng._ensure_slot_held_arr = lambda s: server.StrataEngine._ensure_slot_held_arr(eng, s)
        eng._get_slot_held_mv = lambda s, h: server.StrataEngine._get_slot_held_mv(eng, s, h)
        eng._get_slot_held_meta = lambda s, h: server.StrataEngine._get_slot_held_meta(eng, s, h)
        eng._get_slot_held_crc = lambda s, h: server.StrataEngine._get_slot_held_crc(eng, s, h)

        toks_a = [10, 20, 30, 40]
        toks_b = [99, 88, 77, 66]  # same length as toks_a, different contents & object!
        with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "1"}, clear=False):
            meta_a = eng._get_slot_held_meta(0, toks_a)
            meta_b = eng._get_slot_held_meta(0, toks_b)
            self.assertNotEqual(meta_a[2], meta_b[2])
        with mock.patch.dict(os.environ, {"STRATA_SLOT_HELD_FAST_META": "0"}, clear=False):
            eng.slot_held_crc = [None, None]
            crc_a = eng._get_slot_held_crc(0, toks_a)
            crc_b = eng._get_slot_held_crc(0, toks_b)
            self.assertNotEqual(crc_a, crc_b)

    def test_sse_fast_install_is_idempotent(self) -> None:
        old_ns = sse_fast._SERVER_NS
        try:
            ns = {
                "make_handler": lambda svc: type("_H", (), {}),
                "openai_chunks": lambda *a, **kw: iter(()),
                "EngineDied": RuntimeError,
                "top_logprobs": lambda req: None,
            }
            sse_fast.install(ns)
            first_mh = ns["make_handler"]
            sse_fast.install(ns)
            self.assertIs(ns["make_handler"], first_mh)
        finally:
            sse_fast._SERVER_NS = old_ns

    def test_env_to_user_handles_earlier_unclosed_tag_and_bounded_endpos(self) -> None:
        old = frontend.ENV_TO_USER
        try:
            frontend.ENV_TO_USER = True
            sys_txt = "prefix\n<env>\nwd: /tmp\n</env>\ntrailing " + ("x" * 2048)
            out = frontend._env_to_user(
                [{"role": "system", "content": sys_txt}, {"role": "user", "content": "hi"}]
            )
            self.assertNotIn("<env>", out[0]["content"])
            self.assertIn("wd: /tmp", out[1]["content"])
        finally:
            frontend.ENV_TO_USER = old

    def test_odd_unescaped_quotes_ignores_english_apostrophes(self) -> None:
        self.assertFalse(frontend_parser_patch._odd_unescaped_quotes("Don't emit it's user's tag"))
        self.assertTrue(frontend_parser_patch._odd_unescaped_quotes("Write 'unclosed"))
        self.assertTrue(frontend_parser_patch._odd_unescaped_quotes('Write "unclosed'))

    def test_jinja_fast_offload_proxy_close(self) -> None:
        closed = {"called": False}

        class _FakePool:
            def shutdown(self, wait=False, cancel_futures=False):
                closed["called"] = True

        proxy = jinja_fast.OffloadTokenizerProxy(object(), _FakePool())
        proxy.close()
        self.assertTrue(closed["called"])
        self.assertIsNone(proxy._pool)

    def test_png_decompression_bomb_cap(self) -> None:
        def _chunk(ctype: bytes, payload: bytes) -> bytes:
            return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)

        # 1. Oversized IHDR dimensions (50000 x 50000) rejected immediately
        ihdr_big = struct.pack(">IIBBBBB", 50000, 50000, 8, 2, 0, 0, 0)
        bomb_dims = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr_big) + _chunk(b"IDAT", zlib.compress(b"\x00")) + _chunk(b"IEND", b"")
        with self.assertRaises(ValueError):
            vision_libspng.decode_png_rgb8(bomb_dims, prefer_libspng=False)
        with self.assertRaises(ValueError):
            vision_batch_delta._decode_png_stdlib(bomb_dims)

        # 2. Small dimensions (2x2) with oversized compressed IDAT payload rejected by bounded zlib decompressor
        ihdr_small = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
        oversized_idat = zlib.compress(b"\x00" * 100_000)
        bomb_zlib = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr_small) + _chunk(b"IDAT", oversized_idat) + _chunk(b"IEND", b"")
        with self.assertRaises(ValueError):
            vision_batch_delta._decode_png_stdlib(bomb_zlib)

        # 3. Excessive single side (50000 x 100 < 89M pixels) rejected BEFORE Pillow im.load() on default LIBSPNG=0 path
        ihdr_wide = struct.pack(">IIBBBBB", 50000, 100, 8, 2, 0, 0, 0)
        bomb_wide = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr_wide) + _chunk(b"IDAT", zlib.compress(b"\x00")) + _chunk(b"IEND", b"")
        with mock.patch.dict(os.environ, {"STRATA_VISION_LIBSPNG": "0"}, clear=False):
            with self.assertRaises(ValueError):
                vision_batch_delta.decode_lossless_rgb_native(bomb_wide, prefer_stdlib=False)

    def test_shm_token_ring_close_wakes_blocked_waiter_even_after_closed_flag_set(self) -> None:
        # Directly verify the close() -> _wake_consumer(force=True, wake_all=True) contract:
        # previously _wake_consumer() returned early whenever self._closed was True!
        buf = bytearray(ipc_zerocopy.shm_ring_region_bytes(16))
        ring = object.__new__(ipc_zerocopy.ShmTokenRing)
        ring._mm = None
        ring._shm_fd = -1
        ring._capacity = 16
        ring._mask = 15
        ring._backend = "test"
        ring._name_box = [""]
        ring._owns_shm_fd = False
        ring._event_fd = 999
        ring._owns_event_fd = False
        ring._as_producer = False
        ring._closed = False
        ring._mv = memoryview(buf)
        ring._mv_u64 = ring._mv[: ipc_zerocopy.SHM_HEADER_BYTES].cast("Q")
        ring._mv_u32 = ring._mv[: ipc_zerocopy.SHM_HEADER_BYTES].cast("I")
        ring._ring_mv = ring._mv[ipc_zerocopy.SHM_HEADER_BYTES :]
        ring._cached_head = 0
        ring._cached_tail = 0
        ring._next_seq = 0
        ring._barrier_lock = threading.Lock()
        ring._wait_lock = threading.Lock()
        ring._wait_cv = threading.Condition(ring._wait_lock)
        ring._active_waiters = 0
        ring._futex_addr = None
        ring._futex_ref = None
        woken = threading.Event()
        entered_poll = threading.Event()
        writes: list[bytes] = []

        class _FakePoll:
            def poll(self, timeout_ms: float):
                entered_poll.set()
                woken.wait(timeout=5.0)
                return [(999, 1)]

        ring._poll = _FakePoll()

        def _fake_write(fd: int, data: bytes) -> int:
            writes.append(data)
            woken.set()
            return len(data)

        def _fake_read(fd: int, n: int) -> bytes:
            return b"\x01\x00\x00\x00\x00\x00\x00\x00"

        wait_out: list[bool] = []
        with mock.patch.object(os, "write", side_effect=_fake_write), mock.patch.object(os, "read", side_effect=_fake_read):
            th = threading.Thread(target=lambda: wait_out.append(ring.wait_for_data(spin_iters=0, timeout_ms=5000.0)), daemon=True)
            th.start()
            self.assertTrue(entered_poll.wait(timeout=2.0))
            t0 = time.monotonic()
            ring.close()
            elapsed = time.monotonic() - t0
            th.join(timeout=2.0)

        self.assertLess(elapsed, 0.5)
        self.assertGreaterEqual(len(writes), 1)
        self.assertEqual(wait_out, [False])
        self.assertEqual(ring._active_waiters, 0)

    def test_vram_canary_install_is_idempotent(self) -> None:
        old_ns = vram_canary_idle._SERVER_NS
        try:
            class _FakeSvc:
                def __init__(self) -> None:
                    self.inited = True

                def begin_drain(self) -> int:
                    return 0

                def close(self) -> None:
                    pass

            ns = {"Service": _FakeSvc}
            vram_canary_idle.install(ns)
            first_init = _FakeSvc.__init__
            first_drain = _FakeSvc.begin_drain
            first_close = _FakeSvc.close
            vram_canary_idle.install(ns)
            self.assertIs(_FakeSvc.__init__, first_init)
            self.assertIs(_FakeSvc.begin_drain, first_drain)
            self.assertIs(_FakeSvc.close, first_close)
        finally:
            vram_canary_idle._SERVER_NS = old_ns

    def test_vision_shm_evict_checks_generation(self) -> None:
        class _FakeRing:
            def __init__(self) -> None:
                self.unlinked = 0
                self.ring_spec = "file:/tmp/fake.shm"

            def slot_state(self, idx: int):
                return {"generation": 99, "owner_leases": 0, "readers_active": 0, "state": vision_shm_ipc.SLOT_READY}

        ring = _FakeRing()
        ref = vision_shm_ipc.ShmSlotRef(ring, slot_idx=0, generation=1, key="k1", payload_bytes=64, n_tokens=4)
        ref.unlink = lambda missing_ok=True: setattr(ring, "unlinked", ring.unlinked + 1)
        cache = {"k1": (ref, 4)}
        freed = vision_shm_ipc._evict_one_idle_shm_locked(cache, set())
        self.assertFalse(freed)
        self.assertEqual(ring.unlinked, 0)
        self.assertNotIn("k1", cache)


class TestServeConcurrencyAndSecurityRegressions(unittest.TestCase):
    """Targeted regressions for badmit cancel/NVMe atomicity, BSTOP gen guard, ShmTokenRing close, and ASGI auth/paths."""

    def test_generate_batched_cancel_before_and_during_pick_slot_never_clobbers_live_slot(self) -> None:
        # Blocker #1: checking cancel before pick_slot + resetting slot=None before return
        # so `finally:` NEVER wipes or frees Thread B's live slot S!
        import queue as _queue

        class _FakeGenEng:
            OWN_SLOT_WAIT_S = 0.0
            SIDE_REQUEST_MIN = 256

            def __init__(self) -> None:
                self.batch = 2
                self.gen = 1
                self.slot_cv = threading.Condition()
                self.slot_busy = [False, False]
                self.slot_claims: set[int] = set()
                self.slot_held = [[], []]
                self.slot_used = [0.0, 0.0]
                self.slot_live = [None, None]
                self.slot_q = [_queue.Queue(), _queue.Queue()]
                self.lines = _queue.Queue()
                self.admitting = 0
                self.waiting = 1
                self.info = {}
                self.slot_read = False
                self.last = None
                self.batch_eos_ids = set()
                self.session_leases = None
                self.pick_calls = 0
                self.cleared_grammar: list[int] = []
                self.released_ctl = 0
                self._pick_side_effect = None

            def alive(self) -> bool:
                return True

            def _pre_admit_nvme(self, ids, cancel) -> None:
                pass

            def _engine_nvme_flag(self, name: str, default: str = "0") -> bool:
                return False

            def _stats_lock(self):
                return threading.Lock()

            def sampling_keys(self, *a, **kw) -> str:
                return ""

            def _estimate_uncached_len(self, prompt, session_id=None) -> int:
                return len(prompt)

            def pen_from_key(self, orig_len, cur_len) -> str:
                return ""

            def _take_control(self, cancel, plen, **kw):
                if False:
                    yield
                return True

            def _release_control(self) -> None:
                self.released_ctl += 1

            def _release_preslot(self, cancel) -> None:
                pass

            def _release_base_singleflight(self, *a, **kw) -> None:
                pass

            def clear_slot_grammar_ctrl(self, slot: int) -> None:
                self.cleared_grammar.append(slot)

            def _set_slot_held(self, slot: int, vals) -> None:
                self.slot_held[slot] = list(vals)

            def _schedule_and_wake_next_locked(self) -> None:
                pass

            def pick_slot(self, prompt, **kw):
                self.pick_calls += 1
                if self._pick_side_effect is not None:
                    return self._pick_side_effect(prompt, **kw)
                return 0

        _FakeGenEng.generate_batched = server.StrataEngine.generate_batched

        # Case A: cancel already set BEFORE pick_slot -> pick_slot must NOT even be invoked!
        eng_a = _FakeGenEng()
        cancel_a = threading.Event()
        cancel_a.set()
        with mock.patch.dict(os.environ, {"STRATA_BATCH_ADMIT": "1"}, clear=False), mock.patch.dict(
            badmit._SERVER_NS, {"BATCH_ADMIT": True}, clear=False
        ):
            list(eng_a.generate_batched([1, 2, 3], 4, {}, cancel_a))
        self.assertEqual(eng_a.pick_calls, 0)
        self.assertEqual(eng_a.cleared_grammar, [])
        self.assertEqual(eng_a.released_ctl, 1)

        # Case B: pick_slot returns slot 0 while cancel flips True before slot_busy[0]=True;
        # Thread B already owns live slot 0 -> Thread A's `finally:` MUST leave slot 0 untouched!
        eng_b = _FakeGenEng()
        cancel_b = threading.Event()
        thread_b_marker = object()

        def _pick_and_cancel_with_live_owner(_prompt, **_kw):
            # Simulate cancel firing right as pick_slot returns 0 AND Thread B owning slot 0!
            cancel_b.set()
            eng_b.slot_busy[0] = True
            eng_b.slot_claims.add(0)
            eng_b.slot_live[0] = thread_b_marker
            eng_b.slot_held[0] = [101, 102, 103]
            return 0

        eng_b._pick_side_effect = _pick_and_cancel_with_live_owner
        with mock.patch.dict(os.environ, {"STRATA_BATCH_ADMIT": "1"}, clear=False), mock.patch.dict(
            badmit._SERVER_NS, {"BATCH_ADMIT": True}, clear=False
        ):
            list(eng_b.generate_batched([1, 2, 3], 4, {}, cancel_b))
        self.assertEqual(eng_b.pick_calls, 1)
        self.assertEqual(eng_b.cleared_grammar, [])
        self.assertTrue(eng_b.slot_busy[0])
        self.assertIn(0, eng_b.slot_claims)
        self.assertIs(eng_b.slot_live[0], thread_b_marker)
        self.assertEqual(eng_b.slot_held[0], [101, 102, 103])

    def test_nvme_promote_forwards_cancel_stages_unlocked_and_commits_only_under_slot_cv(self) -> None:
        # Blocker #2: forward `cancel` into promote_from_nvme -> nvme_pre_admit_hydrate,
        # stage without mutating engine/leases while slot_cv is unlocked, and commit ONLY
        # after re-acquiring slot_cv with gen==orig_gen and not cancel.is_set().
        reg = nvme_tier.SessionLeaseRegistry(default_ttl=60.0, cache_dir=tempfile.gettempdir(), max_leases=16)
        now = time.time()
        reg.leases["sess-p"] = {
            "tier": "nvme",
            "slot": None,
            "expires_at": now + 3600.0,
            "last_accessed": now,
            "held_count": 512,
            "session_key": "sess-p-key",
            "token_ids": [],
        }

        seen_cancels: list[object] = []
        observed_unlocked_state: list[tuple[bool, str | None, int | None]] = []

        class _FakePersistEng:
            SIDE_REQUEST_MIN = 256

            def __init__(self, leases) -> None:
                self.batch = 2
                self.slot_order = [0, 1]
                self.slot_busy = [False, False]
                self.slot_claims: set[int] = set()
                self.slot_held = [[], []]
                self.slot_used = [0.0, 0.0]
                self.slot_groups = 1
                self.slot_group = [0, 0]
                self.slot_cv = threading.Condition()
                self.session_leases = leases
                self.gen = 1
                self._on_hydrate = None

            def _set_slot_held(self, slot: int, vals) -> None:
                self.slot_held[slot] = list(vals)

            def _bump_sched_cache_epoch(self, wake: bool = True) -> None:
                pass

            def _slot_agree(self, b: int, prompt: list[int], memo=None) -> int:
                return 0

            def _slot_prefix(self, b: int, prompt: list[int], agreed=None) -> int:
                return 0

            def drafter_in_slot_zero(self) -> bool:
                return False

            def _pre_admit_inflight_count(self) -> int:
                return 0

            def _inflight_tok_count(self) -> int:
                return 0

            def _vision_inflight_count(self) -> int:
                return 0

            def nvme_pre_admit_hydrate(self, skey: str, *, cancel=None):
                seen_cancels.append(cancel)
                # Confirm slot_cv is unlocked and lease is NOT mutated to vram yet!
                lease_now = self.session_leases.get_lease("sess-p")
                observed_unlocked_state.append(
                    (self.slot_cv._is_owned(), lease_now.get("tier") if lease_now else None, lease_now.get("slot") if lease_now else None)
                )
                if self._on_hydrate is not None:
                    self._on_hydrate()
                return ("READY", 512)

        _FakePersistEng.pick_slot = server.StrataEngine.pick_slot
        eng = _FakePersistEng(reg)

        # Subcase 2A: STRATA_NVME_PERSIST=1 — cancel fires right after hydrate succeeds (before re-acquiring slot_cv)
        cancel_ev = threading.Event()
        eng._on_hydrate = lambda: cancel_ev.set()
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}, clear=False):
            with eng.slot_cv:
                res_cancel = eng.pick_slot([1, 2, 3], session_id="sess-p", cancel=cancel_ev)
        self.assertIsNone(res_cancel)
        self.assertIs(seen_cancels[-1], cancel_ev)
        self.assertEqual(observed_unlocked_state[-1], (False, "nvme", None))
        # ZERO leaked tier=vram lease on rollback!
        self.assertEqual(reg.get_lease("sess-p")["tier"], "nvme")
        self.assertIsNone(reg.get_lease("sess-p")["slot"])

        # Subcase 2B: STRATA_NVME_PERSIST=1 — engine.gen bumps right after hydrate succeeds
        eng.gen = 10
        eng._on_hydrate = lambda: setattr(eng, "gen", 11)
        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "1"}, clear=False):
            with eng.slot_cv:
                res_gen = eng.pick_slot([1, 2, 3], session_id="sess-p", cancel=threading.Event())
        self.assertIsNone(res_gen)
        self.assertEqual(reg.get_lease("sess-p")["tier"], "nvme")
        self.assertIsNone(reg.get_lease("sess-p")["slot"])

        # Subcase 2C: STRATA_NVME_PERSIST=0 (streamer path) — gen bumps after checkpoint read ->
        # engine.slot_held, engine.slot_used, and session_leases MUST remain untouched!
        reg2 = nvme_tier.SessionLeaseRegistry(default_ttl=60.0, cache_dir=tempfile.gettempdir(), max_leases=16)
        reg2.leases["sess-s"] = {
            "tier": "nvme",
            "slot": None,
            "expires_at": now + 3600.0,
            "last_accessed": now,
            "held_count": 4,
            "session_key": "sess-s",
            "token_ids": [],
        }
        eng2 = _FakePersistEng(reg2)
        eng2.gen = 20
        eng2.slot_held = [[999], [888]]
        eng2.slot_used = [12.5, 99.0]

        class _FakeStreamer:
            def __init__(self, bump_gen: bool) -> None:
                self.bump_gen = bump_gen

            def has_session(self, sid: str) -> bool:
                return sid == "sess-s"

            def read_session_checkpoint(self, sid: str):
                # While unlocked, nothing mutated yet
                assert not eng2.slot_cv._is_owned()
                if self.bump_gen:
                    eng2.gen = 21
                return {"metadata": {"num_tokens": 3}, "token_ids": [7, 8, 9]}

        with mock.patch.dict(os.environ, {"STRATA_NVME_PERSIST": "0", "STRATA_CACHE_COMPAT_NS": "0"}, clear=False):
            with mock.patch.dict(sys.modules, {"serve.nvme_session_streamer": _FakeStreamer(bump_gen=True)}):
                with mock.patch("serve.nvme_session_streamer", _FakeStreamer(bump_gen=True), create=True):
                    with eng2.slot_cv:
                        res_s_abort = eng2.pick_slot([1, 2, 3], session_id="sess-s", cancel=threading.Event())
            self.assertIsNone(res_s_abort)
            self.assertEqual(eng2.slot_held[0], [999])
            self.assertEqual(eng2.slot_used[0], 12.5)
            self.assertEqual(reg2.get_lease("sess-s")["tier"], "nvme")
            self.assertIsNone(reg2.get_lease("sess-s")["slot"])

            # Now succeed cleanly (no gen bump, no cancel) -> commits slot_held, slot_used, and tier=vram under slot_cv!
            eng2.gen = 22
            with mock.patch.dict(sys.modules, {"serve.nvme_session_streamer": _FakeStreamer(bump_gen=False)}):
                with mock.patch("serve.nvme_session_streamer", _FakeStreamer(bump_gen=False), create=True):
                    with eng2.slot_cv:
                        res_s_ok = eng2.pick_slot([1, 2, 3], session_id="sess-s", cancel=threading.Event())
            self.assertEqual(res_s_ok, 0)
            self.assertEqual(eng2.slot_held[0], [7, 8, 9])
            self.assertGreater(eng2.slot_used[0], 12.5)
            self.assertEqual(reg2.get_lease("sess-s")["tier"], "vram")
            self.assertEqual(reg2.get_lease("sess-s")["slot"], 0)

    def test_release_slot_when_done_dying_gen_never_clobbers_restarted_slot_held(self) -> None:
        # Blocker #3: dying BSTOP wait thread from gen 1 must NOT call self._set_slot_held
        # on gen 2's live slot_held!
        import queue as _queue

        old_q = _queue.Queue()
        old_busy = [True]
        old_held = [[1, 2, 3]]
        old_releasing: set[int] = set()
        old_claims: set[int] = {0}
        set_held_calls: list[tuple[int, list[int]]] = []
        done_ev = threading.Event()

        class _FakeBstopEng:
            QUARANTINE_S = 5.0

            def __init__(self) -> None:
                self.gen = 1
                self.slot_cv = threading.Condition()
                self.slot_q = [old_q]
                self.slot_busy = old_busy
                self.slot_held = old_held
                self.slot_releasing = old_releasing
                self.slot_claims = old_claims

            def _send(self, cmd: str) -> None:
                pass

            def alive(self) -> bool:
                return True

            def _end_out_of_step(self, born: int, reason: str) -> None:
                pass

            def _set_slot_held(self, slot: int, vals) -> None:
                set_held_calls.append((slot, list(vals)))
                self.slot_held[slot] = list(vals)

        _FakeBstopEng._release_slot_when_done = server.StrataEngine._release_slot_when_done
        eng = _FakeBstopEng()
        eng._release_slot_when_done(0, stream=[10, 20, 30], born=1)

        # Simulate engine restart to gen=2 with brand-new slot tables & active request on slot 0!
        new_held = [[777, 888, 999]]
        new_busy = [True]
        with eng.slot_cv:
            eng.gen = 2
            eng.slot_held = new_held
            eng.slot_busy = new_busy
            eng.slot_releasing = set()
            eng.slot_claims = {0}

        # Complete gen 1's BSTOP wait thread by delivering BDONE on old_q
        old_q.put("BDONE 0 1 stop")
        deadline = time.monotonic() + 2.0
        while old_busy[0] and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertFalse(old_busy[0])
        self.assertNotIn(0, old_releasing)
        self.assertEqual(old_held[0], [10, 20])
        # New generation's live slot_held & slot_busy MUST be completely untouched!
        self.assertEqual(set_held_calls, [])
        self.assertEqual(eng.slot_held[0], [777, 888, 999])
        self.assertTrue(eng.slot_busy[0])
        done_ev.set()

    def test_non_ascii_authorization_returns_401_not_500_in_asgi_and_nvme_health(self) -> None:
        # Blocker #4: non-ASCII Authorization bytes >= 0x80 must return 401 (never 500 TypeError)
        router = chbl_router.CHBLRouter(
            [chbl_router.RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24)]
        )

        async def _app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})

        mw = gpustack_chbl_asgi.CHBLASGIMiddleware(_app, router, api_key="secret-ascii-key")
        non_ascii_hdr = "Bearer \xff\xfe\x80caf\xe9"
        st_s, _, body_s = _run_asgi(mw, "GET", "/v1/router/status", {"Authorization": non_ascii_hdr})
        st_w, _, body_w = _run_asgi(mw, "POST", "/v1/cache/warm", {"Authorization": non_ascii_hdr}, {"prompt": "hi"})
        self.assertEqual(st_s, 401)
        self.assertEqual(st_w, 401)
        self.assertEqual(body_s["error"]["type"], "authentication_error")
        self.assertEqual(body_w["error"]["type"], "authentication_error")

        # Valid ASCII key still succeeds
        st_ok, _, _ = _run_asgi(mw, "GET", "/v1/router/status", {"Authorization": "Bearer secret-ascii-key"})
        self.assertEqual(st_ok, 200)

        # Test nvme_tier fallback `hmac.compare_digest` path (when key_matches is absent from server_ns)
        class _BaseHandler:
            def __init__(self, headers):
                self.headers = headers
                self.path = "/health"
                self.sent = None

            def _json(self, code, payload):
                self.sent = (code, payload)

            def do_GET(self):
                self.sent = (200, {"base": True})

        class _DummyEngine:
            def _pump(self):
                pass

            def close(self):
                pass

        class _DummyService:
            def __init__(self):
                pass

        ns = {
            "StrataEngine": _DummyEngine,
            "Service": _DummyService,
            "EngineDied": RuntimeError,
            "EngineStuck": RuntimeError,
            "FATAL_PREFIXES": (),
            "parse_batch_window_sample": lambda *_a: None,
            "parse_stage_in_flight_sample": lambda *_a: None,
            "make_handler": lambda svc: _BaseHandler,
            "V1_V1_ALIASES": {},
            # Deliberately omit `key_matches` so nvme_tier's fallback hmac.compare_digest runs!
        }
        old_ns = nvme_tier._SERVER_NS
        try:
            nvme_tier.install(ns)
            svc = TestOrjsonHandlerParityAndNvmeHealthAuth()._make_fake_svc(api_key="secret-ascii-key")
            HandlerCls = ns["make_handler"](svc)
            with mock.patch.dict(os.environ, {"STRATA_HEALTH_CACHE_DIGEST": "1"}, clear=False):
                # Non-ASCII Authorization must NOT raise TypeError (500); returns unauth 200 without digest
                h_bad = HandlerCls({"Authorization": non_ascii_hdr})
                h_bad.do_GET()
                self.assertEqual(h_bad.sent[0], 200)
                self.assertNotIn("cache_digest", h_bad.sent[1])

                # Matching key succeeds and includes cache_digest
                h_ok = HandlerCls({"Authorization": "Bearer secret-ascii-key"})
                h_ok.do_GET()
                self.assertEqual(h_ok.sent[0], 200)
                self.assertIn("cache_digest", h_ok.sent[1])
        finally:
            nvme_tier._SERVER_NS = old_ns

    def test_shm_token_ring_wake_vs_close_race_and_defers_unmap_while_waiter_active(self) -> None:
        # Blocker #5: never release _mv_u32/_mm while _active_waiters > 0, and synchronize
        # _wake_consumer() with close() so concurrent wake + close never raises!
        def _make_test_ring():
            buf = bytearray(ipc_zerocopy.shm_ring_region_bytes(16))
            ring = object.__new__(ipc_zerocopy.ShmTokenRing)

            class _FakeMM:
                def __init__(self) -> None:
                    self.closed = False

                def close(self) -> None:
                    self.closed = True

            ring._mm = _FakeMM()
            ring._shm_fd = -1
            ring._capacity = 16
            ring._mask = 15
            ring._backend = "test"
            ring._name_box = [""]
            ring._owns_shm_fd = False
            ring._event_fd = 999
            ring._owns_event_fd = False
            ring._as_producer = False
            ring._closed = False
            ring._mv = memoryview(buf)
            ring._mv_u64 = ring._mv[: ipc_zerocopy.SHM_HEADER_BYTES].cast("Q")
            ring._mv_u32 = ring._mv[: ipc_zerocopy.SHM_HEADER_BYTES].cast("I")
            ring._ring_mv = ring._mv[ipc_zerocopy.SHM_HEADER_BYTES :]
            ring._cached_head = 0
            ring._cached_tail = 0
            ring._next_seq = 0
            ring._barrier_lock = threading.Lock()
            ring._wait_lock = threading.Lock()
            ring._wait_cv = threading.Condition(ring._wait_lock)
            ring._active_waiters = 0
            ring._futex_addr = None
            ring._futex_ref = None
            return ring

        # Part A: waiter stays blocked past close() timeout -> _mv_u32 and _mm MUST stay alive
        # until waiter exits, then deferred teardown releases both cleanly!
        ring = _make_test_ring()
        ring._CLOSE_WAIT_TIMEOUT_S = 0.06
        fake_mm = ring._mm
        entered_poll = threading.Event()
        release_poll = threading.Event()

        class _StuckPoll:
            def poll(self, timeout_ms: float):
                entered_poll.set()
                release_poll.wait(timeout=5.0)
                return []

        ring._poll = _StuckPoll()
        wait_errs: list[BaseException] = []

        def _waiter():
            try:
                ring.wait_for_data(spin_iters=0, timeout_ms=5000.0)
            except BaseException as exc:  # noqa: BLE001
                wait_errs.append(exc)

        with mock.patch.object(os, "write", return_value=8):
            wt = threading.Thread(target=_waiter, daemon=True)
            wt.start()
            self.assertTrue(entered_poll.wait(timeout=2.0))
            ring.close()
            # Waiter is STILL active -> _mv_u32 and _mm MUST NOT be released yet!
            self.assertEqual(ring._active_waiters, 1)
            self.assertIsNotNone(ring._mv_u32)
            self.assertFalse(fake_mm.closed)
            # Release waiter -> exits cleanly without ValueError & triggers deferred teardown!
            release_poll.set()
            wt.join(timeout=2.0)

        self.assertEqual(wait_errs, [])
        self.assertEqual(ring._active_waiters, 0)
        self.assertIsNone(ring._mv_u32)
        self.assertIsNone(ring._mm)
        self.assertTrue(fake_mm.closed)

        # Part B: concurrent _wake_consumer() hammering against close() -> ZERO exceptions!
        ring2 = _make_test_ring()
        ring2._poll = None
        wake_errs: list[BaseException] = []
        stop_wake = threading.Event()

        def _waker():
            try:
                while not stop_wake.is_set():
                    ring2._wake_consumer()
                    ring2._wake_consumer(force=True, wake_all=True)
            except BaseException as exc:  # noqa: BLE001
                wake_errs.append(exc)

        with mock.patch.object(os, "write", return_value=8):
            wakers = [threading.Thread(target=_waker, daemon=True) for _ in range(4)]
            for th in wakers:
                th.start()
            time.sleep(0.02)
            ring2.close()
            time.sleep(0.02)
            stop_wake.set()
            for th in wakers:
                th.join(timeout=2.0)
        self.assertEqual(wake_errs, [])

    def test_asgi_canonicalizes_control_paths_so_variants_cannot_bypass_auth(self) -> None:
        # Blocker #6: //v1/router/status, /v1/./router/status, /v1/foo/../router/status,
        # percent-encoded variants, and warm_paths variants MUST hit _authorize_control() (401)
        # and NEVER fall through to downstream app!
        router = chbl_router.CHBLRouter(
            [chbl_router.RouterBackend(node_id="ada-24", url="http://127.0.0.1:8096", slots=24)]
        )
        downstream_hits: list[str] = []

        async def _downstream_app(scope, receive, send):
            downstream_hits.append(str(scope.get("path")))
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"fell_through":true}', "more_body": False})

        mw = gpustack_chbl_asgi.CHBLASGIMiddleware(_downstream_app, router, api_key="top-secret")

        for raw_status_path in (
            "//v1/router/status",
            "///v1//router///status/",
            "/v1/./router/status",
            "/v1/foo/../router/status",
            "/v1/%72outer/status",
            "/%2fv1/router/status",
            "/v1/router/%2e/status",
        ):
            st, _, _ = _run_asgi(mw, "GET", raw_status_path, {})
            self.assertEqual(st, 401, f"unauthenticated {raw_status_path} must return 401")

        for raw_warm_path in (
            "//v1/cache/warm",
            "/v1/./cache/warm",
            "/v1/x/../cache/warm/",
            "/v1/%63ache/warm",
        ):
            st, _, _ = _run_asgi(mw, "POST", raw_warm_path, {}, {"prompt": "hi"})
            self.assertEqual(st, 401, f"unauthenticated {raw_warm_path} must return 401")

        # ZERO fallthroughs to downstream app!
        self.assertEqual(downstream_hits, [])

        # Authenticated canonicalized control paths succeed (200)
        for auth_path in ("//v1/router/status", "/v1/./router/status"):
            st_ok, _, body_ok = _run_asgi(mw, "GET", auth_path, {"Authorization": "Bearer top-secret"})
            self.assertEqual(st_ok, 200)
            self.assertIn("nodes", body_ok)


if __name__ == "__main__":
    unittest.main()
