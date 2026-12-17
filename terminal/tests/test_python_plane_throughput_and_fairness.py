"""Unit tests for Layer-1 Python serving-plane throughput, latency, and fairness fixes:

1. Anti-starvation promotion & aged interleaving under HRRN_LREM and MERKLE_CACHE / HRRN_AFFINITY
2. TCP_NODELAY (disable_nagle_algorithm) on HTTP/SSE server sockets (STRATA_HTTP_TCP_NODELAY)
3. Linear O(N) streamed OpenAI tool-call argument assembly parity
4. orjson + _strata_burst_pending flush coalescing on /v1/responses and /v1/messages SSE
5. Opt-in SSE `: keepalive\\n\\n` comment heartbeat during queue wait and long cold prefill (STRATA_SSE_KEEPALIVE_S)
6. session_router single-hash per-request memoization and lock-free JSON serialization in ResponseLineageStore

No GPU, no engine binary, no live service restart required.
"""
from __future__ import annotations

import collections
import copy
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL_ROOT = Path(__file__).resolve().parents[1]
if str(TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMINAL_ROOT))

import serve.server as server  # noqa: E402
import serve.session_router as session_router  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402


def _make_admit_engine(batch: int = 16) -> StrataEngine:
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = batch
    e.slot_busy = [False] * batch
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
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    e.env = {}
    e.args = []
    return e


def _parse_sse_json_events(raw: bytes) -> list[tuple[str | None, dict]]:
    events: list[tuple[str | None, dict]] = []
    cur_event: str | None = None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            events.append((cur_event, json.loads(payload)))
            cur_event = None
    return events


class SlowPrefillMockEngine(MockEngine):
    """MockEngine that pauses before its first yielded token to simulate a long cold prefill."""

    def __init__(self, tok, text: str, prefill_delay_s: float = 0.40, **kw):
        super().__init__(tok, text, **kw)
        self._prefill_delay_s = prefill_delay_s

    def generate(self, ids, max_tokens, sampling=None, cancel=None, embeddings=None):
        deadline = time.monotonic() + self._prefill_delay_s
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                return
            time.sleep(0.02)
        yield from super().generate(ids, max_tokens, sampling=sampling, cancel=cancel, embeddings=embeddings)


class SchedulerAntiStarvationTest(unittest.TestCase):
    """Fix 1: Ensure aged 512K cold turns are never starved by warm l_rem < 2048 bursts."""

    def test_merkle_cache_hrrn_promotes_aged_512k_cold_above_continuous_warm_burst(self):
        e = _make_admit_engine()
        now = time.monotonic()
        rq_cold = threading.Event()
        e_cold_512k = [524288, now - 35.0, True, None, rq_cold, None]

        # Fresh warm turns with l_rem = 256 (< 2048) that previously won bucket 0 forever.
        warm_entries = []
        for i in range(8):
            rq_w = threading.Event()
            setattr(rq_w, "_strata_merkle_cached_tokens", 65280)
            warm_entries.append([65536, now - (0.05 + i * 0.01), True, None, rq_w, None])

        e.wait_lens = warm_entries + [e_cold_512k]

        with mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0), mock.patch.dict(
            os.environ,
            {
                "STRATA_MERKLE_CACHE": "1",
                "STRATA_QWEN4_SCHED_HRRN_LREM": "0",
                "STRATA_ADMIT_INTERLEAVE_AGED": "0",
            },
            clear=False,
        ):
            picked = e._admit_next()
            self.assertIs(picked, e_cold_512k)

    def test_hrrn_lrem_promotes_aged_512k_cold_above_tier_hit_warm_flood(self):
        e = _make_admit_engine()
        now = time.monotonic()
        # 512K cold turn waited 32s (> ADMIT_MAX_WAIT_S=30s).
        # Fresh warm turn (l_rem=256, prompt=65536 -> tier_hit=True) waited 0.10s.
        # Under raw HRRN without aging rescue: warm prio = ((100+15)/15)*1.25 = 9.58 >> cold prio = 3.14.
        e_cold_512k = [524288, now - 32.0, True, [1] * 512, threading.Event(), None]
        e_warm_hit = [256, now - 0.10, True, [1] * 4096, threading.Event(), None]
        e.wait_lens = [e_warm_hit, e_cold_512k]

        with mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0), mock.patch.dict(
            os.environ,
            {
                "STRATA_QWEN4_SCHED_HRRN_LREM": "1",
                "STRATA_MERKLE_CACHE": "1",
                "STRATA_ADMIT_INTERLEAVE_AGED": "0",
            },
            clear=False,
        ):
            picked = e._admit_next()
            self.assertIs(picked, e_cold_512k)

        # Before aging past ADMIT_MAX_WAIT_S, warm tier-hit still wins normally.
        e_cold_fresh = [524288, now - 5.0, True, [1] * 512, threading.Event(), None]
        e.wait_lens = [e_warm_hit, e_cold_fresh]
        with mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0), mock.patch.dict(
            os.environ,
            {"STRATA_QWEN4_SCHED_HRRN_LREM": "1", "STRATA_MERKLE_CACHE": "1"},
            clear=False,
        ):
            self.assertIs(e._admit_next(), e_warm_hit)

    def test_interleave_aged_alternates_cold_and_warm_under_hrrn_lrem_and_merkle(self):
        for env_flags in (
            {"STRATA_QWEN4_SCHED_HRRN_LREM": "1", "STRATA_MERKLE_CACHE": "1", "STRATA_ADMIT_INTERLEAVE_AGED": "1"},
            {"STRATA_QWEN4_SCHED_HRRN_LREM": "0", "STRATA_MERKLE_CACHE": "1", "STRATA_ADMIT_INTERLEAVE_AGED": "1"},
        ):
            with self.subTest(env=env_flags):
                e = _make_admit_engine()
                order: list[str] = []
                errors: list[BaseException] = []
                order_lock = threading.Lock()
                cancels: list[threading.Event] = []

                threads: list[threading.Thread] = []

                def take(name: str, plen: int, eng=e, ord_list=order, err_list=errors, ord_lock=order_lock):
                    c = threading.Event()
                    cancels.append(c)

                    def go():
                        try:
                            gen = eng._take_control(c, plen, new=True)
                            while True:
                                next(gen)
                        except StopIteration as stop:
                            if stop.value:
                                with ord_lock:
                                    ord_list.append(name)
                                time.sleep(0.03)
                                eng.ctl.release()
                        except BaseException as exc:
                            with ord_lock:
                                err_list.append(exc)

                    t = threading.Thread(target=go, daemon=True)
                    threads.append(t)
                    t.start()

                def until(cond, timeout_s: float = 5.0):
                    end = time.monotonic() + timeout_s
                    while time.monotonic() < end and not cond():
                        time.sleep(0.01)
                    self.assertEqual(errors, [])
                    self.assertTrue(cond(), f"cond failed: waiting={e.waiting} wait_lens={len(e.wait_lens)} order={order} errors={errors}")

                try:
                    with mock.patch.object(server, "ADMIT_SHORT_FIRST", 2048), mock.patch.object(
                        server, "ADMIT_MAX_WAIT_S", 0.20
                    ), mock.patch.dict(os.environ, env_flags, clear=False):
                        self.assertTrue(e.ctl.acquire(timeout=1.0))
                        take("cold_1", 131072)
                        time.sleep(0.02)
                        take("cold_2", 131072)
                        time.sleep(0.02)
                        take("cold_3", 131072)
                        until(lambda: e.waiting == 3)
                        time.sleep(0.28)
                        take("warm_1", 256)
                        time.sleep(0.02)
                        take("warm_2", 256)
                        until(lambda: e.waiting == 5)
                        e.ctl.release()
                        until(lambda: len(order) == 5, timeout_s=10.0)
                finally:
                    for c in cancels:
                        c.set()
                    for t in threads:
                        t.join(timeout=2.0)

                self.assertEqual(order, ["cold_1", "warm_1", "cold_2", "warm_2", "cold_3"])


class TcpNoDelayTest(unittest.TestCase):
    """Fix 2: Verify TCP_NODELAY (disable_nagle_algorithm) on Handler and Server sockets."""

    def test_handler_disable_nagle_algorithm_default_on_and_opt_out(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_HTTP_TCP_NODELAY", None)
            H_default = server.make_handler(svc)
            self.assertTrue(H_default.disable_nagle_algorithm)

        with mock.patch.dict(os.environ, {"STRATA_HTTP_TCP_NODELAY": "0"}, clear=False):
            H_off = server.make_handler(svc)
            self.assertFalse(H_off.disable_nagle_algorithm)

    def test_live_http_socket_sets_tcp_nodelay(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))
        observed: list[int] = []

        with mock.patch.dict(os.environ, {"STRATA_HTTP_TCP_NODELAY": "1"}, clear=False):
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            orig_finish = httpd.finish_request

            def spy_finish(request, client_address):
                observed.append(request.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
                return orig_finish(request, client_address)

            httpd.finish_request = spy_finish
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            self.addCleanup(conn.close)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)

        self.assertTrue(observed, "expected at least one accepted TCP socket")
        self.assertTrue(all(v != 0 for v in observed), f"TCP_NODELAY not set on server sockets: {observed}")

    def test_handler_setup_tolerates_non_tcp_socket_oserror(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))
        H = server.make_handler(svc)
        h = H.__new__(H)

        class FakeNonTcpSocket:
            def setsockopt(self, *args):
                raise OSError("Operation not supported")

            def settimeout(self, t):
                pass

            def makefile(self, mode, bufsize=-1):
                return mock.MagicMock()

        h.request = FakeNonTcpSocket()
        h.rfile = None
        h.wfile = None
        h.setup()
        # Class attribute stays True after setup() completes.
        self.assertTrue(h.disable_nagle_algorithm)


class LinearToolArgAssemblyTest(unittest.TestCase):
    """Fix 3: Verify O(N) streamed OpenAI tool-call argument assembly parity and cleanliness."""

    def test_large_streamed_tool_call_arguments_assemble_cleanly_in_linear_time(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))
        svc.lineage_store = mock.MagicMock()

        n_chunks = 2500
        pieces_0 = [f"line_{i:04d}=value_{i:04d};" for i in range(n_chunks)]
        expected_args_0 = json.dumps({"content": "".join(pieces_0)})
        # Split expected_args_0 into 2500 streamed deltas
        step = max(1, len(expected_args_0) // n_chunks)
        arg_deltas_0 = [expected_args_0[i : i + step] for i in range(0, len(expected_args_0), step)]
        expected_args_1 = json.dumps({"path": "a/b/c.py"})

        def fake_openai_chunks(*args, **kwargs):
            yield {
                "id": "chatcmpl-tool",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "qwen-test",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{"index": 0, "id": "call_0", "type": "function", "function": {"name": "write_", "arguments": ""}}],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield {
                "id": "chatcmpl-tool",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "qwen-test",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"name": "file", "arguments": ""}}],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            for frag in arg_deltas_0:
                yield {
                    "id": "chatcmpl-tool",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "qwen-test",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": frag}}],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            yield {
                "id": "chatcmpl-tool",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "qwen-test",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": 1, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": expected_args_1}}],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield {
                "id": "chatcmpl-tool",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "qwen-test",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        captured_asst: list[dict] = []

        def spy_record_turn_lineage(*args, **kwargs):
            captured_asst.append(kwargs["assistant_message"])

        fake_sres = session_router.SessionResolution(
            session_id="sess-tool",
            session_key="skey-tool",
            source="explicit",
        )

        with mock.patch.object(server, "openai_chunks", side_effect=fake_openai_chunks), mock.patch.object(
            server, "_record_turn_lineage", side_effect=spy_record_turn_lineage
        ), mock.patch.object(
            server, "_resolve_and_acquire_session", return_value=fake_sres
        ), mock.patch.dict(
            os.environ, {"STRATA_UNIFIED_SESSION_LEASE": "1"}, clear=False
        ):
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            t0 = time.perf_counter()
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
            self.addCleanup(conn.close)
            body = {"stream": True, "messages": [{"role": "user", "content": "write big file"}]}
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "X-Session-Id": "sess-tool"})
            resp = conn.getresponse()
            raw = resp.read()
            elapsed_s = time.perf_counter() - t0
            self.assertEqual(resp.status, 200)
            self.assertIn(b"data: [DONE]", raw)

        self.assertEqual(len(captured_asst), 1)
        tcs = captured_asst[0]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertEqual(tcs[0]["id"], "call_0")
        self.assertEqual(tcs[0]["function"]["name"], "write_file")
        self.assertEqual(tcs[0]["function"]["arguments"], expected_args_0)
        self.assertEqual(set(tcs[0]["function"].keys()), {"name", "arguments"})
        self.assertEqual(tcs[1]["id"], "call_1")
        self.assertEqual(tcs[1]["function"]["name"], "read_file")
        self.assertEqual(tcs[1]["function"]["arguments"], expected_args_1)
        self.assertLess(elapsed_s, 5.0, f"expected fast linear tool-arg assembly, took {elapsed_s:.2f}s")


class OrjsonAndBurstFlushSseTest(unittest.TestCase):
    """Fix 4: Verify orjson serialization parity & burst flush coalescing on /v1/responses and /v1/messages."""

    def _run_responses_stream(self, use_stdlib_fallback: bool) -> list[tuple[str | None, dict]]:
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello world from responses"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))
        ctx = (
            mock.patch.object(server, "_json_dumps_bytes", side_effect=lambda o: json.dumps(o, ensure_ascii=False).encode("utf-8"))
            if use_stdlib_fallback
            else mock.patch.object(server, "_json_dumps_bytes", wraps=server._json_dumps_bytes)
        )
        with ctx as dump_spy:
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            self.addCleanup(conn.close)
            conn.request("POST", "/v1/responses", json.dumps({"input": "hi", "stream": True}), {"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            self.assertEqual(r.status, 200)
            self.assertGreater(dump_spy.call_count, 0)
        return _parse_sse_json_events(raw)

    def _run_messages_stream(self, use_stdlib_fallback: bool) -> list[tuple[str | None, dict]]:
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello world from messages"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))
        ctx = (
            mock.patch.object(server, "_json_dumps_bytes", side_effect=lambda o: json.dumps(o, ensure_ascii=False).encode("utf-8"))
            if use_stdlib_fallback
            else mock.patch.object(server, "_json_dumps_bytes", wraps=server._json_dumps_bytes)
        )
        with ctx as dump_spy:
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            self.addCleanup(conn.close)
            body = {"model": "m", "max_tokens": 32, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
            conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            self.assertEqual(r.status, 200)
            self.assertGreater(dump_spy.call_count, 0)
        return _parse_sse_json_events(raw)

    def test_responses_and_messages_orjson_and_stdlib_parity(self):
        ev_orjson = self._run_responses_stream(use_stdlib_fallback=False)
        ev_stdlib = self._run_responses_stream(use_stdlib_fallback=True)
        self.assertEqual([name for name, _ in ev_orjson], [name for name, _ in ev_stdlib])
        self.assertIn("response.completed", [name for name, _ in ev_orjson])

        m_orjson = self._run_messages_stream(use_stdlib_fallback=False)
        m_stdlib = self._run_messages_stream(use_stdlib_fallback=True)
        self.assertEqual([name for name, _ in m_orjson], [name for name, _ in m_stdlib])
        self.assertIn("message_stop", [name for name, _ in m_orjson])

    def test_burst_pending_coalesces_flushes_on_responses_and_messages(self):
        tok = ByteTokenizer()

        class BurstyMockEngine(MockEngine):
            def generate(self, ids, max_tokens, sampling=None, cancel=None, embeddings=None):
                idx = 0
                for t in super().generate(ids, max_tokens, sampling=sampling, cancel=cancel, embeddings=embeddings):
                    if cancel is not None:
                        setattr(cancel, "_strata_burst_pending", idx < 8)
                    idx += 1
                    yield t
                if cancel is not None:
                    setattr(cancel, "_strata_burst_pending", False)

        svc = Service(BurstyMockEngine(tok, "abcdefghij"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))

        resp_flushes = [0]
        orig_make_handler = server.make_handler

        def make_spy_handler(s):
            H = orig_make_handler(s)

            class SpyHandler(H):
                def setup(self):
                    super().setup()
                    orig_flush = self.wfile.flush

                    def counting_flush():
                        resp_flushes[0] += 1
                        return orig_flush()

                    self.wfile.flush = counting_flush

            return SpyHandler

        with mock.patch.object(server, "make_handler", side_effect=make_spy_handler):
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            # /v1/responses: 10 tokens yielded with _strata_burst_pending=True on 9 intermediate tokens
            resp_flushes[0] = 0
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            self.addCleanup(conn.close)
            conn.request("POST", "/v1/responses", json.dumps({"input": "hi", "stream": True}), {"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            self.assertEqual(r.status, 200)
            evs = _parse_sse_json_events(raw)
            self.assertGreaterEqual(len(evs), 10)
            self.assertIn("response.completed", [name for name, _ in evs])
            # Burst-coalesced flushes MUST be strictly fewer than the emitted SSE events!
            self.assertLess(resp_flushes[0], len(evs) - 4, f"expected burst-coalesced flushes on /v1/responses: flushes={resp_flushes[0]} events={len(evs)}")

            # /v1/messages: same burst coalescing check
            resp_flushes[0] = 0
            conn2 = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            self.addCleanup(conn2.close)
            body = {"model": "m", "max_tokens": 32, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
            conn2.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
            r2 = conn2.getresponse()
            raw2 = r2.read()
            self.assertEqual(r2.status, 200)
            evs2 = _parse_sse_json_events(raw2)
            self.assertGreaterEqual(len(evs2), 10)
            self.assertIn("message_stop", [name for name, _ in evs2])
            self.assertLess(resp_flushes[0], len(evs2) - 4, f"expected burst-coalesced flushes on /v1/messages: flushes={resp_flushes[0]} events={len(evs2)}")


class SseKeepaliveHeartbeatTest(unittest.TestCase):
    """Fix 5: Verify opt-in STRATA_SSE_KEEPALIVE_S emits `: keepalive\\n\\n` during long prefill/queue waits."""

    def test_default_zero_disables_keepalive_pump(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SSE_KEEPALIVE_S", None)
            self.assertEqual(server._sse_keepalive_s(), 0.0)
        with mock.patch.dict(os.environ, {"STRATA_SSE_KEEPALIVE_S": "0"}, clear=False):
            self.assertEqual(server._sse_keepalive_s(), 0.0)

    def test_keepalive_emits_during_slow_prefill_on_all_three_endpoints(self):
        tok = ByteTokenizer()
        eng = SlowPrefillMockEngine(tok, "done", prefill_delay_s=0.45)
        svc = Service(eng, tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))

        cases = [
            ("/v1/chat/completions", {"stream": True, "messages": [{"role": "user", "content": "hi"}]}, b"data: [DONE]"),
            ("/v1/responses", {"stream": True, "input": "hi"}, b"event: response.completed"),
            ("/v1/messages", {"model": "m", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "hi"}]}, b"event: message_stop"),
        ]
        with mock.patch.dict(
            os.environ,
            {"STRATA_SSE_KEEPALIVE_S": "0.10", "STRATA_CACHE_TELEMETRY": "1"},
            clear=False,
        ):
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            for path, payload, sentinel in cases:
                with self.subTest(endpoint=path):
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                    self.addCleanup(conn.close)
                    conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    raw = r.read()
                    ka_count = raw.count(b": keepalive\n\n")
                    self.assertGreaterEqual(ka_count, 2, f"expected >=2 `: keepalive` frames on {path}, got {ka_count}: {raw[:300]!r}")
                    self.assertIn(sentinel, raw)
                    # Every emitted JSON event line must still parse cleanly (no interleaved corruption).
                    evs = _parse_sse_json_events(raw)
                    self.assertGreater(len(evs), 0)

    def test_keepalive_emits_while_queued_waiting_for_fifo(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "queued ok"), tok, ChatTemplate(TERMINAL_ROOT / "serve/chat_template.jinja"))
        with mock.patch.dict(os.environ, {"STRATA_SSE_KEEPALIVE_S": "0.10"}, clear=False):
            httpd = serve(svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            svc.fifo.acquire()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                self.addCleanup(conn.close)
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"stream": True, "messages": [{"role": "user", "content": "wait"}]}),
                    {"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                seen = b""
                t0 = time.monotonic()
                while seen.count(b": keepalive\n\n") < 2 and time.monotonic() - t0 < 3.0:
                    seen += r.fp.readline()
                self.assertGreaterEqual(seen.count(b": keepalive\n\n"), 2, seen)
            finally:
                svc.fifo.release()
            rest = r.read()
            self.assertIn(b"data: [DONE]", rest)


class SessionRouterHashingAndLockTest(unittest.TestCase):
    """Fix 6: Verify single-hash memoization across request lifecycle & lock-free JSON serialization."""

    def test_single_hash_memoization_and_determinism_and_mutation_safety(self):
        messages = [{"role": "system", "content": "You are a helpful coding assistant. " * 200}]
        for i in range(40):
            messages.append({"role": "user", "content": f"user turn {i}: " + ("x" * 4096)})
            messages.append({"role": "assistant", "content": f"asst turn {i}: " + ("y" * 4096)})
        messages.append({"role": "user", "content": "final turn question " + ("z" * 2048)})
        tools = [{"type": "function", "function": {"name": "run", "parameters": {"type": "object"}}}]
        kw = {"add_generation_prompt": False, "enable_thinking": True}

        orig_fast_json = session_router._fast_json_bytes
        json_calls = [0]

        def counting_fast_json(obj):
            json_calls[0] += 1
            return orig_fast_json(obj)

        with mock.patch.object(session_router, "_fast_json_bytes", side_effect=counting_fast_json):
            with session_router.request_hash_scope() as memo:
                # Stage 1: resolve_session slices through last assistant (81 messages)
                h_resolve = session_router._canonical_messages_sha(messages[:-1], tools, kw)
                # Stage 2: _encode_messages_no_gen_prompt hashes the same prefix
                h_encode = session_router._canonical_messages_sha(messages[:-1], tools, kw)
                self.assertEqual(h_resolve, h_encode)
                # Stage 3: extract_base_prefix hashes leading system messages
                h_base = session_router._canonical_messages_sha(messages[:1], tools, kw)
                # Stage 4: record_turn_lineage hashes full messages + 3 assistant variants via base_hasher.copy()
                base_h = session_router._canonical_prefix_hasher(messages, tools, kw)
                variant_hashes = []
                for v_idx in range(3):
                    variant = {"role": "assistant", "content": f"reply variant {v_idx}"}
                    vh = base_h.copy()
                    vh.update(session_router._msg_digest(variant, memo))
                    variant_hashes.append(vh.hexdigest())

                # Total unique messages hashed: 82 (messages) + 3 (variants) = 85 misses (NOT 4x = 320+!).
                self.assertEqual(memo.msg_misses, len(messages) + 3)
                # Reuses: 81 (encode) + 1 (base) + 81 (prefix in record_turn_lineage) = 163 hits!
                self.assertEqual(memo.msg_hits, 81 + 1 + 81)
                self.assertEqual(memo.tk_misses, 1)
                self.assertEqual(memo.tk_hits, 3)

                # Mutation safety: mutating a message inside the same scope MUST change the digest.
                mutated = list(messages[:-1])
                mutated[10] = dict(mutated[10])
                mutated[10]["content"] = "mutated content!"
                h_mutated = session_router._canonical_messages_sha(mutated, tools, kw)
                self.assertNotEqual(h_mutated, h_resolve)

        # Cross-request determinism: fresh deep copy in a brand-new scope produces identical digests!
        messages_copy = copy.deepcopy(messages)
        tools_copy = copy.deepcopy(tools)
        kw_copy = copy.deepcopy(kw)
        with session_router.request_hash_scope():
            self.assertEqual(session_router._canonical_messages_sha(messages_copy[:-1], tools_copy, kw_copy), h_resolve)
            self.assertEqual(session_router._canonical_messages_sha(messages_copy[:1], tools_copy, kw_copy), h_base)
            # Incremental variant hash matches direct _canonical_messages_sha(messages + [variant])
            v0 = {"role": "assistant", "content": "reply variant 0"}
            self.assertEqual(
                session_router._canonical_messages_sha(messages_copy + [v0], tools_copy, kw_copy),
                variant_hashes[0],
            )

    def test_lineage_store_serializes_json_outside_global_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = session_router.ResponseLineageStore(root_dir=tmp)
            self.addCleanup(store.close)
            # Ensure SQLite connection is initialized before the concurrency check.
            store.get_alias("init_probe")

            in_json = threading.Event()
            release_json = threading.Event()
            lock_held_during_json: list[bool] = []
            orig_fast_json = session_router._fast_json_bytes

            def slow_spy_json(obj):
                lock_held_during_json.append(store._lock.locked())
                in_json.set()
                release_json.wait(timeout=5.0)
                return orig_fast_json(obj)

            big_msgs = [{"role": "user", "content": "A" * 65536}]
            batch = [("response", "resp_lock_test", "skey_1", "sid_1", 1024, 12345, big_msgs, time.time())]

            with mock.patch.object(session_router, "_fast_json_bytes", side_effect=slow_spy_json):
                writer = threading.Thread(target=store._apply_sql_batch, args=(batch,), daemon=True)
                writer.start()
                self.assertTrue(in_json.wait(timeout=3.0), "expected _fast_json_bytes to run")

                # While JSON serialization is stalled, concurrent SQLite reader MUST NOT block on self._lock!
                t0 = time.monotonic()
                miss = store.get_alias("nonexistent_alias_while_serializing")
                reader_ms = (time.monotonic() - t0) * 1000.0

                release_json.set()
                writer.join(timeout=5.0)
                self.assertFalse(writer.is_alive())

            self.assertIsNone(miss)
            self.assertEqual(lock_held_during_json, [False], "self._lock MUST NOT be held during JSON serialization")
            self.assertLess(reader_ms, 200.0, f"concurrent reader stalled {reader_ms:.1f}ms on JSON serialization")

            # Verify round-trip from SQLite (bypassing in-memory cache).
            with store._mem_lock:
                store._mem_responses.clear()
            loaded = store.get_response("resp_lock_test")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["session_key"], "skey_1")
            self.assertEqual(loaded["messages"], big_msgs)


if __name__ == "__main__":
    unittest.main()
